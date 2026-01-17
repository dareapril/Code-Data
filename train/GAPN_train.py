# -*- coding: utf-8 -*-
import argparse
import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import precision_recall_fscore_support, cohen_kappa_score
import matplotlib.pyplot as plt
import pandas as pd

import os
import re
import json
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from model.GAPN_model import GAPN_Node
import torch
torch.cuda.empty_cache()
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def split_masks(num_nodes, train_ratio=0.6, val_ratio=0.2, seed=42):
    set_seed(seed)
    idx = torch.randperm(num_nodes)
    n_train = int(train_ratio * num_nodes)
    n_val = int(val_ratio * num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[idx[:n_train]] = True
    val_mask[idx[n_train:n_train+n_val]] = True
    test_mask[idx[n_train+n_val:]] = True
    return train_mask, val_mask, test_mask

def train_one_epoch(model, data, optimizer, train_mask, class_weights):
    model.train()
    optimizer.zero_grad()
    # logits = model(data)
    logits, z_poi, z_img = model(data.x, data.edge_index, getattr(data, 'batch', None))
    loss = model.loss(logits, data.y, train_mask, class_weights, z_poi, z_img)
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        pred = logits.argmax(dim=-1)
        train_acc = (pred[train_mask] == data.y[train_mask]).float().mean().item()
    return loss.item(), train_acc

@torch.no_grad()
def eval_model(model, data, mask=None, return_prediction=False):
    model.eval()
    # logits = model(data)
    logits, _, _ = model(data.x, data.edge_index, getattr(data, 'batch', None))
    # pred_prob = torch.softmax(logits, dim=-1)
    pred = logits.argmax(dim=-1)
    if mask is None:
        acc = (pred == data.y).float().mean().item()
        f1 = f1_score(data.y.cpu(), pred.cpu(), average='macro')
    else:
        acc = (pred[mask] == data.y[mask]).float().mean().item()
        f1 = f1_score(data.y[mask].cpu(), pred[mask].cpu(), average='macro')

    if return_prediction:
        return acc, f1, pred
    else:
        return acc, f1


def get_next_version_dir(save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    subdirs = [d for d in os.listdir(save_dir) if os.path.isdir(os.path.join(save_dir, d))]


    version_dirs = []
    for subdir in subdirs:
        match = re.match(r'version_(\d+)', subdir)
        if match:
            version_dirs.append((int(match.group(1)), subdir))

    if not version_dirs:

        version_0_path = os.path.join(save_dir, 'version_0')
        os.makedirs(version_0_path, exist_ok=True)
        return version_0_path


    max_version = max(version_dirs, key=lambda x: x[0])
    next_version_num = max_version[0] + 1
    next_version_name = f'version_{next_version_num}'
    next_version_path = os.path.join(save_dir, next_version_name)

    os.makedirs(next_version_path, exist_ok=True)

    return next_version_path

os.getcwd()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_pt', type=str, default='data_processing/processed/street_nodes_data_word2vec_knn_clip.pt', help='Path to saved PyG Data (x, edge_index, y).')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=0.003)
    parser.add_argument('--lr_scheduler', action='store_true', default=True)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--drop_gcn', type=float, default=0.2)
    parser.add_argument('--alpha', type=float, default=0.6)
    parser.add_argument('--beta', type=float, default=0)
    parser.add_argument('--g_name', type=str, default='GraphSAGE', choices=['GraphSAGE','GCN','GAT'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.1)

    parser.add_argument('--use_appnp', action='store_true', help='Enable APPNP diffusion head.')
    parser.add_argument('--appnp_K', type=int, default=5)
    parser.add_argument('--appnp_alpha', type=float, default=0.1)
    parser.add_argument('--appnp_dropout', type=float, default=0.0)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--save_dir', type=str, default='/mnt/MVANA-main/out/shinan/test_k')
    parser.add_argument('--save_path', type=str, default='/mnt/MVANA-main/out/shinan/models_GS/best_model_3.pth',
                        help='Path to save the best model state dict.')
    parser.add_argument('--ppr_save_path', type=str, default='/mnt/MVANA-main/out/shinan/PPR_Matrix/best_ppr_matrix_3.pt',
                        help='Path to save the best PPR matrix.')


    args = parser.parse_args()
    set_seed(args.seed)

    print(args)

    save_dir_base = get_next_version_dir(args.save_dir)
    args.ppr_save_path = os.path.join(save_dir_base, 'best_ppr_matrix.pt')
    args.save_path = os.path.join(save_dir_base, "best_model.pth")

    # data = torch.load(args.graph_pt, weights_only=False, map_location=torch.device('cpu'))
    data = torch.load(args.graph_pt, weights_only=False)
    if not hasattr(data, 'y') or data.y is None:
        raise ValueError('Data must have y labels for node classification.')
    poi_dim = 128
    img_dim = 512
    num_nodes = data.num_nodes
    # in_dim = data.num_features
    in_dim = poi_dim + img_dim
    num_classes = int(data.y.max().item()) + 1

    if not hasattr(data, 'train_mask'):
        train_mask, val_mask, test_mask = split_masks(num_nodes, args.train_ratio, args.val_ratio, seed=args.seed)
        data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask

    device = torch.device(args.device)
    data = data.to(device)

    labels_np = data.y.cpu().numpy()
    class_sample_count = np.bincount(labels_np)
    class_weights = 1. / torch.tensor(class_sample_count, dtype=torch.float)
    class_weights = class_weights.to(device)

    model = GAPN_Node(in_channels=in_dim, out_channels=num_classes,
                       gcn_nums=args.layers, gcn_h_dim=args.hidden,
                       g_name=args.g_name, graph_norm=True, gcn_dropout=args.drop_gcn,
                       alpha=args.alpha, beta=args.beta,contrast_weight=0.1,
                       device=device,poi_dim=poi_dim,img_dim=img_dim,
                       use_appnp=args.use_appnp, appnp_K=args.appnp_K,
                       appnp_alpha=args.appnp_alpha, appnp_dropout=args.appnp_dropout, save_path=args.save_path,
                       ppr_save_path=args.ppr_save_path
                       )
    model = model.to(device)
    args.patience = 50
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20,
                                                           ) if args.lr_scheduler else None
    print(optimizer.param_groups[0]['lr'])
    best_val = 0.0

    best_state = None

    bad = 0
    train_losses, train_accs, val_accs, test_accs = [], [], [], []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        loss, train_acc = train_one_epoch(model, data, optimizer, data.train_mask, class_weights)
        val_acc, val_f1 = eval_model(model, data, data.val_mask)
        test_acc, test_f1 = eval_model(model, data, data.test_mask)
        scheduler.step(val_acc) if scheduler else None

        train_losses.append(loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        test_accs.append(test_acc)

        model.eval()
        with torch.no_grad():
            logits, _, _ = model(data.x, data.edge_index, getattr(data, 'batch', None))
            val_loss = torch.nn.functional.cross_entropy(
                logits[data.val_mask], data.y[data.val_mask], weight=class_weights
            ).item()
            val_losses.append(val_loss)   
            pred_val = logits.argmax(dim=-1)[data.val_mask]
            val_acc = (pred_val == data.y[data.val_mask]).float().mean().item()
            val_f1 = f1_score(data.y[data.val_mask].cpu(), pred_val.cpu(), average='macro')
            train_acc, train_f1 = eval_model(model, data, data.train_mask)

            test_acc, test_f1 = eval_model(model, data, data.test_mask)
        model.train()
        update_model = False
        if val_acc > best_val:
            update_model = True
            best_val_loss = val_loss
            best_val = val_acc
        elif abs(val_acc - best_val) < 1e-4 and val_loss < best_val_loss:
            update_model = True
            best_val_loss = val_loss

        if update_model:
            best_state = {k: v.clone().detach().cpu() for k, v in model.state_dict().items()}
            bad = 0


            model.compute_ppr = True
            model.eval()
            with torch.no_grad():
                _ = model(data.x, data.edge_index, getattr(data, 'batch', None))
            model.train()

            print(f"Epoch {epoch:04d} → New best! val_acc={val_acc:.4f}, val_loss={val_loss:.4f}")
        else:
            bad += 1
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:04d} | loss {loss:.4f} | train_acc {train_acc:.3f} | "
                  f"val_acc {val_acc:.3f} (best {best_val:.3f}) | test_acc {test_acc:.3f}")

        # if bad >= patience:
        if bad >= args.patience:
            print("Early stopping.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.compute_ppr = True
    model.eval()
    with torch.no_grad():
        _ = model(data.x, data.edge_index, getattr(data, 'batch', None))

    best_model_ckpt_path = os.path.join(save_dir_base, 'best_model.pth')
    torch.save(best_state, best_model_ckpt_path)
    print(f"Best model saved to {best_model_ckpt_path}")

    best_model_path = os.path.join(save_dir_base, 'best_model.pkl')
    torch.save(model, best_model_path)
    print(f"Best model (pkl) saved to {best_model_path}")
 
    merged_acc, merged_f1, merged_pred = eval_model(model, data, return_prediction=True)
    try:
        merged_cm = confusion_matrix(data.y.detach().cpu(), merged_pred.detach().cpu())
    except:
        merged_cm = None
        print("[Final] unable to calc confusion matrix")

    print(f"[Final] merged_acc {merged_acc:.3f} | merged_f1 {merged_f1:.3f}")

    y_true_merged = data.y.detach().cpu().numpy()
    y_pred_merged = merged_pred.detach().cpu().numpy()

    # Precision and Recall (macro average)
    precision_merged, recall_merged, _, _ = precision_recall_fscore_support(y_true_merged, y_pred_merged,
                                                                            average='macro')

    # Cohen's Kappa
    kappa_merged = cohen_kappa_score(y_true_merged, y_pred_merged)

    overall_acc = 0.7 * train_acc + 0.2 * val_acc + 0.1* test_acc
    overall_f1 = 0.7 * train_f1 + 0.2 * val_f1 + 0.1* test_f1

    print(f"[Final] val_acc {val_acc:.3f} | val_f1 {val_f1:.3f} | test_acc {test_acc:.3f} | test_f1 {test_f1:.3f}, ")
    print(f"[Final] overall_acc {overall_acc:.3f} | overall_f1 {overall_f1:.3f}")
    print(
        f"[Final] merged_precision {precision_merged:.3f} | merged_recall {recall_merged:.3f} | merged_kappa {kappa_merged:.3f}")
    try:
        result_df = pd.DataFrame({
            "y_true": data.y.detach().cpu().numpy(),
            "y_pred": merged_pred.detach().cpu().numpy()
        })
        result_df.to_csv(os.path.join(save_dir_base, 'result.csv'), index=False)
    except:
        print(f"Failed to save result")

    metrics_ = {
        "train_acc": train_acc,
        "train_f1": train_f1,
        "valid_acc": val_acc,
        "valid_f1": val_f1,
        "test_acc": test_acc,
        "test_f1": test_f1,
        "overall_acc": overall_acc,
        "overall_f1": overall_f1,
        "merged_acc": merged_acc,
        "merged_f1": merged_f1,
        "merged_cm": merged_cm.tolist(),
        "merged_precision": precision_merged,
        "merged_recall": recall_merged,
        "merged_kappa": kappa_merged,
        "best_val_loss": best_val_loss
        
    }
        # ================== save Validation Loss curve==================
    curve_path = os.path.join(save_dir_base, "val_loss_curve.csv")
    pd.DataFrame({
        "epoch": list(range(1, len(val_losses) + 1)),
        "val_loss": val_losses,
        "layers": args.layers
    }).to_csv(curve_path, index=False)
    print(f"Validation loss curve saved: {curve_path}")
    # ========================================================================
    with open(os.path.join(save_dir_base, "metrics.json"), mode='w') as f:
        json.dump(metrics_, f, indent=4)


    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss Curve')
    plt.savefig(os.path.join(save_dir_base, 'train_loss.png'), dpi=300)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(train_accs, label='Train Acc')
    plt.plot(val_accs, label='Val Acc')
    plt.plot(test_accs, label='Test Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Accuracy Curves')
    plt.savefig(os.path.join(save_dir_base, 'accuracy.png'), dpi=300)
    plt.show()

    classes = [f'Class {i}' for i in range(num_classes)]

    if merged_cm is not None:

        merged_cm_norm = merged_cm.astype('float') / merged_cm.sum(axis=1)[:, np.newaxis]

        merged_cm_norm = np.nan_to_num(merged_cm_norm, nan=0.0)
    else:
        merged_cm_norm = None

    if merged_cm_norm is not None:
        plt.figure(figsize=(10, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=merged_cm_norm, display_labels=classes)
        disp.plot(cmap='Blues', values_format='.2f')
        plt.title('Normalized Confusion Matrix')
        plt.savefig(os.path.join(save_dir_base, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.show()
        print("[Final] Normalized confusion matrix visualized and saved.")
    else:
        print("[Final] No confusion matrix to visualize.")

if __name__ == '__main__':
    main()
