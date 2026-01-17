# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import APPNP
from model.layers.GCNLayers import GCNLayers
from model.layers.APNLayer import APN
import torch_geometric.utils as pyg_utils


class GAPN_Node(nn.Module):
    """
    - GCNLayers
    - APN
    - POI / IMG dual-stream
    - gate confusion
    - APPNP
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 gcn_nums=3,
                 gcn_h_dim=128,
                 g_name='GraphSAGE',
                 graph_norm=True,
                 gcn_dropout=0.2,
                 att_drop_ratio=0.5,
                 alpha=0.5,
                 beta=1e-3,
                 device='cpu',
                 poi_dim=128,
                 img_dim=512,
                 contrast_weight = 0.0,

                 use_appnp=False,
                 appnp_K=10,
                 appnp_alpha=0.1,
                 appnp_dropout=0.0,

                 save_path='best_model',
                 ppr_save_path='best_ppr_matrix.pt'
                 ):
        super().__init__()
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.use_appnp = use_appnp
        self.poi_dim = poi_dim
        self.img_dim = img_dim
        self.contrast_weight = contrast_weight
        self.save_path = save_path

        self.compute_ppr = False
        self.ppr_K = appnp_K
        self.ppr_alpha = appnp_alpha
        self.ppr_save_path = ppr_save_path

        # POI branch
        self.mgl_poi = GCNLayers(poi_dim, gcn_h_dim, gcn_h_dim, gcn_nums,
                                       drop_rate=gcn_dropout, device=device,
                                      g_name=g_name, g_norm=graph_norm, alpha=self.alpha)

        # SVI branch
        self.mgl_img = GCNLayers(img_dim, gcn_h_dim, gcn_h_dim, gcn_nums,
                                      drop_rate=gcn_dropout, device=device,
                                      g_name=g_name, g_norm=graph_norm, alpha=self.alpha)

        self.apn_poi = APN(gcn_h_dim, gcn_h_dim, 2, att_drop_ratio, temperature=1.0)
        self.apn_img = APN(gcn_h_dim, gcn_h_dim, 2, att_drop_ratio, temperature=1.0)

        self.proj_poi = nn.Linear(gcn_h_dim, gcn_h_dim)
        self.proj_img = nn.Linear(gcn_h_dim, gcn_h_dim)

        self.gate = nn.Sequential(nn.Linear(2 * gcn_h_dim, gcn_h_dim // 2),
                                  nn.ReLU(),
                                  nn.Dropout(att_drop_ratio),
                                  nn.Linear(gcn_h_dim // 2, 1))

        self.classifier = nn.Sequential(
            nn.LayerNorm(gcn_h_dim, eps=1e-6),
            nn.Linear(gcn_h_dim, gcn_h_dim),
            nn.ReLU(),
            nn.Dropout(gcn_dropout),
            nn.Linear(gcn_h_dim, out_channels),
        )


        if self.use_appnp:
            self.appnp = APPNP(K=appnp_K, alpha=appnp_alpha, dropout=appnp_dropout)

        self.reset_parameters()

    def reset_parameters(self):
        for m in [self.mgl_poi, self.mgl_img]:
            for subm in m.modules():
                if hasattr(subm, 'reset_parameters'):
                    try:
                        subm.reset_parameters()
                    except Exception:
                        pass

        self.apn_poi.reset_parameters()
        self.apn_img.reset_parameters()

        self.proj_poi.reset_parameters()
        self.proj_img.reset_parameters()

        for m in self.classifier:
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()

    def forward(self, x, edge_index, batch=None):

        if batch is None:

            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        N = x.size(0)

        x_poi = x[:, :self.poi_dim]
        x_img = x[:, self.poi_dim:]

        # POI branch： [C, N, D]
        smu_poi, _ = self.mgl_poi(x_poi, edge_index, batch, self.smus_poi)

        # image branch： [C, N, D]
        smu_img, _ = self.mgl_img(x_img, edge_index, batch, self.smus_img)

        z_poi = smu_poi.squeeze(0)  # [N, D]
        z_img = smu_img.squeeze(0)

        z_poi = self.proj_poi(z_poi)  # [N, H] → after project [N, H]
        z_img = self.proj_img(z_img)

        gate_input = torch.cat([z_poi, z_img], dim=1)
        gate_weight = torch.sigmoid(self.gate(gate_input))
        z_fused = gate_weight * z_poi + (1 - gate_weight) * z_img


        if self.use_appnp:
            z_fused = self.appnp(z_fused, edge_index)  # [N, H]

        logits = self.classifier(z_fused)  # [N, C]

        if self.compute_ppr:

            row, col = edge_index
            deg = pyg_utils.degree(row, N, dtype=torch.float)  # [N]
            edge_weight = torch.ones(row.size(0), device=self.device) / deg[row]
            ppr_adj = torch.sparse_coo_tensor(edge_index, edge_weight, (N, N)).coalesce()


            H = torch.eye(N, device=self.device)  # [N, N]
            for k in range(self.ppr_K):
                H = self.ppr_alpha * torch.eye(N, device=self.device) + \
                    (1 - self.ppr_alpha) * torch.sparse.mm(ppr_adj, H)


            torch.save(H, self.ppr_save_path)
            print(f"Best PPR matrix saved to {self.ppr_save_path} (K={self.ppr_K}, alpha={self.ppr_alpha})")
            self.compute_ppr = False
        return logits, z_poi, z_img

    def loss(self, logits, y, mask=None, class_weights=None, z_poi=None, z_img=None):
        if mask is None:
            ce = F.cross_entropy(logits, y, weight=class_weights, label_smoothing=0.1)
        else:
            ce = F.cross_entropy(logits[mask], y[mask], weight=class_weights)
        
        total_loss = ce + self.beta

        if z_poi is not None and z_img is not None:
            temp = 0.04
            neg_samples = 8192
            

            pos_sim = F.cosine_similarity(z_poi, z_img, dim=-1) / temp  # [N]

            N = z_poi.size(0)
            idx = torch.randperm(N, device=z_poi.device)[:neg_samples]


            z_poi_norm = F.normalize(z_poi, dim=-1)      # [N, D]
            z_img_norm = F.normalize(z_img, dim=-1)      # [N, D]

            neg_sim_poi = torch.mm(z_poi_norm, z_img_norm[idx].t()) / temp
            neg_sim_img = torch.mm(z_img_norm, z_poi_norm[idx].t()) / temp

            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim_poi, neg_sim_img], dim=1)
            labels = torch.zeros(N, dtype=torch.long, device=z_poi.device)
            contrast_loss = F.cross_entropy(logits, labels)
            
            total_loss += self.contrast_weight * contrast_loss

        return total_loss