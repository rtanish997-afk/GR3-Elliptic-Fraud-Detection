"""Prepare the original Elliptic CSVs for chronological experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}
LOCAL = [f"local_{i:02d}" for i in range(1, 94)]
AGG = [f"published_agg_{i:02d}" for i in range(1, 73)]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_data(raw):
    paths = {key: raw / name for key, name in FILES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing dataset files: " + ", ".join(missing))

    # The original file has no header: transaction ID, time step, then 165 features.
    features = pd.read_csv(paths["features"], header=None)
    if features.shape[1] != 167:
        raise ValueError(f"Expected 167 columns including transaction ID; got {features.shape[1]}")
    features.columns = ["txId", "time_step", *LOCAL, *AGG]
    classes = pd.read_csv(paths["classes"], dtype={"class": str})
    edges = pd.read_csv(paths["edges"])
    if not {"txId", "class"}.issubset(classes.columns):
        raise ValueError("Class CSV must contain txId and class")
    if not {"txId1", "txId2"}.issubset(edges.columns):
        raise ValueError("Edge CSV must contain txId1 and txId2")
    if features.txId.duplicated().any() or classes.txId.duplicated().any():
        raise ValueError("Duplicate transaction IDs in features or classes")
    nodes = features.merge(classes[["txId", "class"]], on="txId", how="left", validate="one_to_one")
    if nodes["class"].isna().any() or not nodes["class"].isin(["1", "2", "unknown"]).all():
        raise ValueError("Missing or unexpected class values; expected 1, 2, or unknown")
    nodes = nodes.sort_values(["time_step", "txId"]).reset_index(drop=True)
    if not nodes.time_step.isin(range(1, 50)).all():
        raise ValueError("Expected time steps in the range 1 to 49")
    return nodes, edges, paths


def prepare(raw, out):
    nodes, edges, paths = load_data(raw)
    times = nodes.time_step.to_numpy(dtype=np.int16)
    labels = nodes["class"].map({"1": 1, "2": 0, "unknown": -1}).to_numpy(dtype=np.int8)
    local = nodes[LOCAL].to_numpy(dtype=np.float32)
    if not np.isfinite(local).all():
        raise ValueError("Non-finite local feature values found; inspect dataset before training")

    # Map transaction IDs onto the same row indices as the feature matrix.
    index = pd.Series(nodes.index, index=nodes.txId)
    src = edges.txId1.map(index)
    dst = edges.txId2.map(index)
    if src.isna().any() or dst.isna().any():
        raise ValueError("At least one edge references a transaction missing from the feature file")
    src, dst = src.to_numpy(dtype=np.int64), dst.to_numpy(dtype=np.int64)
    # An incoming edge can only contribute to a transaction if its source is
    # from the same or an earlier time step. No label is used in aggregation.
    allowed = times[src] <= times[dst]
    dropped_edges = int((~allowed).sum())
    src, dst = src[allowed], dst[allowed]

    # Incoming local-feature means and degree. This is a snapshot-level
    # protocol: there is no finer transaction timestamp in the released data.
    degree = np.bincount(dst, minlength=len(nodes))
    sums = np.column_stack([
        np.bincount(dst, weights=local[src, j], minlength=len(nodes))
        for j in range(local.shape[1])
    ]).astype(np.float32)
    mean = sums / np.maximum(degree[:, None], 1).astype(np.float32)
    graph_features = np.column_stack([local, mean, np.log1p(degree).astype(np.float32)])
    # The 72 published aggregate features are intentionally not used.
    # Time step is metadata, not a model input.
    known = labels >= 0
    masks = {
        "train_mask": known & (times <= 28),
        "validation_mask": known & (times >= 29) & (times <= 34),
        "final_train_mask": known & (times <= 34),
        "test_mask": known & (times >= 35),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "elliptic_preprocessed.npz", tx_id=nodes.txId.to_numpy(dtype=np.int64),
                        time_step=times, y=labels, x_local=local,
                        x_graph=graph_features, edge_index=np.stack([src, dst]), **masks)
    counts = pd.DataFrame({"time_step": times, "licit": labels == 0,
                           "illicit": labels == 1, "unknown": labels == -1})
    counts = counts.groupby("time_step").sum().reindex(range(1, 50), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(out / "counts_by_time.csv")
    summary = {
        "nodes": len(nodes), "raw_edges": len(edges), "retained_edges": len(src),
        "excluded_future_source_edges": dropped_edges,
        "local_feature_count": local.shape[1], "graph_feature_count": graph_features.shape[1],
        "class_counts": {"licit": int((labels == 0).sum()), "illicit": int((labels == 1).sum()),
                         "unknown": int((labels == -1).sum())},
        "labelled_split_sizes": {key: int(mask.sum()) for key, mask in masks.items()},
        "input_sha256": {key: sha256(path) for key, path in paths.items()},
        "protocol": "Snapshot-level incoming aggregation; source time <= target time; no published aggregates or labels in features.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Preprocessed output: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    try:
        prepare(args.raw_dir, args.out_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"Preprocessing error: {exc}\n")
