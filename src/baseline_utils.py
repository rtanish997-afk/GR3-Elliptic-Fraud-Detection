# Shared data and scoring contracts for Elliptic baselines.
from pathlib import Path
import numpy as np
from src.fit_transforms import apply

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 2026)

def load_data(path=ROOT / "data/processed/elliptic_preprocessed.npz"):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    z.close()
    y, t, ids, x = d["y"], d["time_step"], d["tx_id"], d["x_graph"]
    n = len(y)
    if y.ndim != 1 or t.shape != (n,) or ids.shape != (n,): raise ValueError("Misaligned node arrays")
    if x.ndim != 2 or x.shape[0] != n: raise ValueError("Invalid feature dimensions")
    if len(np.unique(ids)) != n or not np.isin(y, (-1, 0, 1)).all(): raise ValueError("Invalid IDs or labels")
    if not np.isin(t, np.arange(1, 50)).all(): raise ValueError("Invalid periods")
    e = d["edge_index"]
    if e.ndim != 2 or e.shape[0] != 2 or np.any((e < 0) | (e >= n)): raise ValueError("Invalid edges")
    if np.any(t[e[0]] > t[e[1]]): raise ValueError("Future-to-past edge")
    known = y >= 0
    expected = {}
    expected["train_mask"] = known & (t <= 28)
    expected["validation_mask"] = known & (t >= 29) & (t <= 34)
    expected["final_train_mask"] = known & (t <= 34)
    expected["test_mask"] = known & (t >= 35)
    for key, mask in expected.items():
        if not np.array_equal(d[key], mask): raise ValueError("Unexpected split: " + key)
    return d

def features(d, stage):
    if stage not in ("dev", "final"): raise ValueError("Invalid transform stage")
    z = np.load(ROOT / "data/processed" / ("transforms_" + stage + ".npz"), allow_pickle=False)
    p = {k: z[k] for k in z.files}
    z.close()
    if int(p["cutoff"]) != (28 if stage == "dev" else 34): raise ValueError("Wrong transform cutoff")
    x = apply(d["x_graph"], p)
    if x.ndim != 2 or x.shape[0] != len(d["y"]) or not np.isfinite(x).all(): raise ValueError("Invalid transformed features")
    return x
