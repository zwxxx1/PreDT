from tqdm import tqdm
from metrics import print_metrics,compute_metrics
import torch
from utils import move_to_device

def evaluate(model, loader, device, desc="Eval"):
    """统一评估函数"""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, unit="batch"):
            batch = move_to_device(batch, device)
            preds = model(batch)
            labels = batch["label"]
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    metrics = compute_metrics(all_labels, all_preds)
    print_metrics(desc, metrics)
    return metrics, all_preds, all_labels