"""Audit raw and processed Elliptic data without changing either."""
from pathlib import Path
import numpy as np
import pandas as pd
raw = Path("data/raw")
f = pd.read_csv(raw / "elliptic_txs_features.csv", header=None)
c = pd.read_csv(raw / "elliptic_txs_classes.csv", dtype={"class": str})
e = pd.read_csv(raw / "elliptic_txs_edgelist.csv")
z = np.load("data/processed/elliptic_preprocessed.npz", allow_pickle=False)
ids, y, graph = z["tx_id"], z["y"], z["x_graph"]
oe = pd.DataFrame(z["edge_index"].T, columns=["source", "target"])
rows = []
add = lambda metric, before, after, handling: rows.append((metric, int(before), int(after), handling))
add("nodes", len(f), len(ids), "Features merged with classes; sorted by time and ID")
add("edges", len(e), len(oe), "Future-source edges excluded; repeated edges retained")
add("feature_missing_to_graph_nonfinite", f.isna().sum().sum(), (~np.isfinite(graph)).sum(), "Raw all columns; output derived graph. Nonfinite local values abort; aggregates omitted")
add("class_missing_to_invalid_labels", c["class"].isna().sum(), (~np.isin(y, [-1, 0, 1])).sum(), "Missing or invalid classes abort; unknown maps to -1")
add("edge_missing_cells", e.isna().sum().sum(), oe.isna().sum().sum(), "Missing endpoints abort")
add("duplicate_feature_ids", f[0].duplicated().sum(), pd.Series(ids).duplicated().sum(), "Duplicate feature IDs abort")
add("duplicate_class_ids", c.txId.duplicated().sum(), pd.Series(ids).duplicated().sum(), "Duplicate class IDs abort")
add("unmatched_endpoints", (~e.txId1.isin(f[0])).sum() + (~e.txId2.isin(f[0])).sum(), (oe.lt(0) | oe.ge(len(ids))).sum().sum(), "Unmatched endpoints abort")
add("repeated_edges", e.duplicated().sum(), oe.duplicated().sum(), "Retained as parallel edges unless future-source")
add("licit", c["class"].eq("2").sum(), (y == 0).sum(), "Raw 2 maps to 0")
add("illicit", c["class"].eq("1").sum(), (y == 1).sum(), "Raw 1 maps to 1")
add("unknown", c["class"].eq("unknown").sum(), (y == -1).sum(), "Retained for context, not supervised")
out = Path("results/data_audit.csv").open("x", newline="", encoding="utf-8")
pd.DataFrame(rows, columns=["metric", "before", "after", "handling"]).to_csv(out, index=False)
out.close()
z.close()
print("Wrote results/data_audit.csv")
