"""Plot label counts and known-label proportions over time."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parents[1]
output = root / "reports/elliptic_label_counts.png"
if output.exists(): raise FileExistsError(output)
counts = pd.read_csv(root / "data/processed/counts_by_time.csv")
known = (counts["licit"] + counts["illicit"]).replace(0, np.nan)
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for c in ("licit", "illicit", "unknown"): axes[0].plot(counts["time_step"], counts[c], label=c)
axes[0].set_title("Elliptic label counts over time")
axes[0].set_ylabel("Node count")
axes[0].legend()
for c in ("licit", "illicit"): axes[1].plot(counts["time_step"], counts[c] / known, label=c)
axes[1].set_ylabel("Proportion among known labels")
axes[1].set_xlabel("Time step")
axes[1].legend()
fig.tight_layout()
with output.open("xb") as stream: fig.savefig(stream, format="png", dpi=150)
plt.close(fig)
print("Saved", output)
