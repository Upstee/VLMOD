import torch
import numpy as np
from typing import Tuple, Dict


def calculate_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> Dict:
    predictions = predictions.cpu().numpy().flatten()
    targets = targets.cpu().numpy().flatten()
    
    tp = np.sum((predictions == 1) & (targets == 1))
    fp = np.sum((predictions == 1) & (targets == 0))
    fn = np.sum((predictions == 0) & (targets == 1))
    tn = np.sum((predictions == 0) & (targets == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1)
    }


def calculate_metrics_from_scores(
    scores: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5
) -> Dict:
    predictions = (scores >= threshold).long()
    return calculate_metrics(predictions, targets)

