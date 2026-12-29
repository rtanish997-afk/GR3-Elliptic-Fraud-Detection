"""Fit temporal transformations and plot Elliptic label distributions."""
from pathlib import Path
import numpy as np
import pandas as pd

def fit(x, time_step, cutoff):
    train = np.where(np.isfinite(x[time_step <= cutoff]), x[time_step <= cutoff], np.nan)
    if len(train) == 0: raise ValueError("Empty training history")
    impute = np.nanmedian(train, axis=0)
    impute = np.where(np.isfinite(impute), impute, 0.0)
    train = np.where(np.isfinite(train), train, impute)
    mean = train.mean(axis=0, dtype=np.float64)
    std = train.std(axis=0, dtype=np.float64)
    selected = np.flatnonzero(std > 1e-8)
    if not len(selected): raise ValueError("No nonconstant training features")
    scale = np.where(std > 1e-8, std, 1.0)
    return dict(impute=impute, mean=mean, scale=scale, selected=selected, cutoff=np.array(cutoff))
def apply(x, fitted):
    clean = np.where(np.isfinite(x), x, fitted["impute"])
    return ((clean - fitted["mean"]) / fitted["scale"])[:, fitted["selected"]].astype(np.float32)
def save_fit(outdir, name, cutoff, x, time_step):
    params = fit(x, time_step, cutoff)
    path = outdir / ("transforms_" + name + ".npz")
    stream = path.open("xb")
    np.savez_compressed(stream, **params)
    stream.close()
    return len(params["selected"])
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[1]
    outdir = root / "data/processed"
    z = np.load(outdir / "elliptic_preprocessed.npz")
    x, time_step = z["x_graph"], z["time_step"]
    dev = save_fit(outdir, "dev", 28, x, time_step)
    final = save_fit(outdir, "final", 34, x, time_step)
    z.close()
    counts = pd.read_csv(outdir / "counts_by_time.csv")
    known = (counts["licit"] + counts["illicit"]).replace(0, np.nan)
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    figure_path = reports / "elliptic_label_counts.png"
    if figure_path.exists(): raise FileExistsError(figure_path)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(counts["time_step"], counts["licit"], label="licit")
    axes[0].plot(counts["time_step"], counts["illicit"], label="illicit")
    axes[0].plot(counts["time_step"], counts["unknown"], label="unknown")
    axes[0].set_ylabel("Node count")
    axes[0].legend()
    axes[1].plot(counts["time_step"], counts["illicit"] / known, label="illicit")
    axes[1].plot(counts["time_step"], counts["licit"] / known, label="licit")
    axes[1].set_ylabel("Proportion among known labels")
    axes[1].set_xlabel("Time step")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)
    print("Saved transforms; selected features:", dev, final, "and", figure_path)
    return
if __name__ == "__main__": main()
