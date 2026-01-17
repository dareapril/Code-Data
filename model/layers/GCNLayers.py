
import torch
import torch
import torch.nn as nn
import torch_geometric.nn as gnn

gnn_dict = {
    "GCN": gnn.GCNConv,
    "GraphSAGE": gnn.SAGEConv,
    "GAT": gnn.GATConv
}


class GCNLayers(nn.Module):
    """
    Single-channel GNN encoder with optional hierarchical fusion (SMU/EM).
    """

    def __init__(self, d_in, d_h, d_out, sz_l, drop_rate,
                 device, g_name="GCN", g_norm=False,
                 alpha=None, is_em=False):
        super().__init__()

        # ====== basic params ======
        self.is_em = is_em
        self.alpha = alpha
        self.d_out = d_out
        self.sz_l = sz_l
        self.drop_rate = drop_rate
        self.device = device

        # ====== GNN layers ======
        self.gcn_layer = nn.ModuleList(
            self.build_layer_stack(d_in, d_h, d_out, g_name, g_norm)
        )
        self.layer_norm = nn.LayerNorm(d_out, eps=1e-6)

    def reset_parameters(self):
        for f in self.gcn_layer:
            if type(f) in list(gnn_dict.values()):
                f.reset_parameters()
            if type(f) == gnn.BatchNorm:
                f.reset_parameters()

    def build_layer_stack(self, d_in, d_h, d_out, g_name, g_norm):
        layers = []
        for l in range(self.sz_l):
            if l == 0:
                layers.append(self.get_gnn(d_in, d_h, g_name))
            elif l == (self.sz_l - 1):
                layers.append(self.get_gnn(d_h, d_out, g_name))
            else:
                layers.append(self.get_gnn(d_h, d_h, g_name))

            if g_norm and g_name != "GAT":
                layers.append(nn.Dropout(self.drop_rate))
                if l == (self.sz_l - 1):
                    layers.append(gnn.BatchNorm(d_out))
                else:
                    layers.append(gnn.BatchNorm(d_h))
                layers.append(nn.ReLU())
        return layers

    def get_gnn(self, d_in, d_out, g_name):
        if g_name == "GCN":
            return gnn.GCNConv(d_in, d_out, normalize=True)
        elif g_name == "GAT":
            heads = 4
            return gnn.GATConv(d_in, d_out // heads, heads=heads, dropout=0.5)
        else:
            return gnn_dict[g_name](d_in, d_out)

    def forward(self, x, edge, batch, smu_layer=None):
        h = x
        all_hs = []

        for f in self.gcn_layer:
            if type(f) in list(gnn_dict.values()):
                h = f(h, edge)
                all_hs.append(h)
            elif type(f) == gnn.GraphSizeNorm:
                h = f(h, batch)
            else:
                h = f(h)

        # ====== optional hierarchical fusion ======
        if smu_layer is not None:
            if self.is_em:
                h_smu = x
            else:
                h_smu = all_hs[0]
                all_hs = all_hs[1:]

            for ch in all_hs:
                h_smu = smu_layer(h_smu, ch)

            h = self.alpha * h_smu + (1.0 - self.alpha) * h

        return self.layer_norm(h), batch


if __name__ == '__main__':
    model = GCNLayers(
        d_in=10,
        d_h=32,
        d_out=2,
        sz_l=3,
        drop_rate=0.5,
        device="cuda:0"
    )
    print(model)
