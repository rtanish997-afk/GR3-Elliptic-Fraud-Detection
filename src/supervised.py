"""Shared binary supervision; unknown nodes remain graph context."""
import numpy as np

def known_mask(y, mask):
    y, mask = np.asarray(y), np.asarray(mask, dtype=bool)
    if y.ndim != 1 or mask.shape != y.shape or not np.isin(y, (-1, 0, 1)).all(): raise ValueError("Invalid labels or mask")
    return mask & (y >= 0)

def binary_loss(logits, y, mask):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    y = torch.as_tensor(y, device=logits.device)
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if logits.ndim != 1 or y.shape != logits.shape or mask.shape != y.shape: raise ValueError("Misaligned loss inputs")
    if not torch.isin(y, torch.tensor([-1, 0, 1], device=y.device)).all(): raise ValueError("Invalid labels")
    keep = mask & (y >= 0)
    if not keep.any(): raise ValueError("No labeled examples")
    return binary_cross_entropy_with_logits(logits[keep], y[keep].to(logits.dtype))

def binary_metrics(y, scores, mask, threshold=0.5):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y, scores = np.asarray(y), np.asarray(scores)
    keep = known_mask(y, mask)
    if scores.shape != y.shape or not 0 <= threshold <= 1 or not keep.any(): raise ValueError("Invalid metric inputs")
    y, scores = y[keep], scores[keep]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)): raise ValueError("Invalid probabilities")
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(y, scores >= threshold, average="binary", zero_division=0)
    auc = float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else float("nan")
    ap = float(average_precision_score(y, scores)) if np.any(y == 1) else float("nan")
    return {"n": int(y.size), "precision": float(precision), "recall": float(recall), "f1": float(f1), "roc_auc": auc, "average_precision": ap}