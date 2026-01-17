# -*- coding: utf-8 -*-
import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from model.GAPN_model import GAPN_Node
from train.GAPN_train import split_masks, eval_model


def set_seed(seed=42):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def full_eval_model(model, data):

    model.eval()
    logits, _, _ = model(data.x, data.edge_index, getattr(data, 'batch', None))
    pred = logits.argmax(dim=-1)
    acc = (pred == data.y).float().mean().item()
    f1 = f1_score(data.y.cpu(), pred.cpu(), average='macro')
    return acc, f1, pred


def main():
    parser = argparse.ArgumentParser(description='Full graph evaluation using the best trained model.')
    parser.add_argument('--graph_pt', type=str, default='data_processing/processed/street_nodes_data_word2vec_knn_clip.pt', help='Path to saved PyG Data (x, edge_index, y).')
    parser.add_argument('--model_path', type=str, default='/mnt/MVANA-main/out/shinan/models_GSS/version_0/best_model.pkl', help='Path to the best saved model state dict.')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--pred_save_path', type=str, default='/mnt/MVANA-main/out/shinan/full_predictions_2.pt', help='Path to save predictions (optional).')

    args = parser.parse_args()
    set_seed(args.seed)

    data = torch.load(args.graph_pt, weights_only=False)
    if not hasattr(data, 'y') or data.y is None:
        raise ValueError('Data must have y labels for evaluation.')
    poi_dim = 128
    img_dim = 512
    num_nodes = data.num_nodes
    in_dim = poi_dim + img_dim
    num_classes = int(data.y.max().item()) + 1

    if not hasattr(data, 'train_mask'):
        train_mask, val_mask, test_mask = split_masks(num_nodes, args.train_ratio, args.val_ratio, seed=args.seed)
        data.train_mask, data.val_mask, data.test_mask = train_mask, val_mask, test_mask

    device = torch.device(args.device)
    data = data.to(device)

    model = torch.load(args.model_path, weights_only=False)
    model.eval()

    print(f"Loaded best model from {args.model_path}")


    train_acc, train_f1, train_pred = eval_model(model, data, data.train_mask, return_prediction=True)
    val_acc, val_f1, val_pred = eval_model(model, data, data.val_mask, return_prediction=True)
    test_acc, test_f1, test_pred = eval_model(model, data, data.test_mask, return_prediction=True)
    print(f"[Full Graph Evaluation] Train Acc: {train_acc:.3f} | Train F1: {train_f1:.3f}")
    print(f"[Full Graph Evaluation] Valid Acc: {val_acc:.3f} | Valid F1: {val_acc:.3f}")
    print(f"[Full Graph Evaluation] Test Acc: {test_acc:.3f} | Test F1: {test_f1:.3f}")

    merged_acc, merged_f1, merged_pred = eval_model(model, data, return_prediction=True)
    try:
        merged_cm = confusion_matrix(data.y.detach().cpu(), merged_pred.detach().cpu())
    except:
        merged_cm = None
        print("[Final] unable to calc confusion matrix")

    print(f"[Final] merged_acc {merged_acc:.3f} | merged_f1 {merged_f1:.3f}")


    full_acc, full_f1, pred = full_eval_model(model, data)


    print(f"[Full Graph Evaluation] Overall Acc: {full_acc:.3f} | Overall F1: {full_f1:.3f}")
    print(f"Number of nodes: {num_nodes}, Predicted classes shape: {pred.shape}")

    if args.pred_save_path:
        torch.save({
            'predictions': pred.cpu(),
            'true_labels': data.y.cpu(),
            'acc': full_acc,
            'f1': full_f1
        }, args.pred_save_path)
        print(f"Predictions and metrics saved to {args.pred_save_path}")


    classes = [f'Class {i}' for i in range(num_classes)]

    if merged_cm is not None:
        plt.figure(figsize=(10, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=merged_cm, display_labels=classes)
        disp.plot(cmap='Blues', values_format='d')
        plt.title('Confusion Matrix')
        plt.show()
        print("[Final] Confusion matrix visualized and saved.")
    else:
        print("[Final] No confusion matrix to visualize.")

if __name__ == '__main__':
    main()