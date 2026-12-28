"""Paired ReLU vs GELU comparison from the saved training histories.

Every GELU run has a ReLU twin with the same dataset, batch size, seed and
batch-norm setting, so the two activations are compared within pairs.

    python compare.py            # table + plots/paired_comparison.png
"""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent
SEEDS, BATCH_NORM = (1, 2, 3), (True, False)
TASKS = {  # name: (history file, test metric)
    "Beverage price (MLP)": ("brevage", "mse_mean"),
    "Exam scores (MLP)": ("student", "mse_mean"),
    "MNIST (CNN)": ("mnist", "cross_entropy"),
    "Food inflation (LSTM)": ("food_price", "mse_mean"),
}


def load_runs(name):
    """Runs keyed by (activation, batch size, seed, batch norm).

    Some histories do not store the seed or the batch-norm flag. They were
    written in grid order (activation, batch size, seed, batch norm), so the
    missing fields are read from the position and stored ones are checked.
    """
    runs = json.loads((ROOT / "results" / f"{name}_histories.json").read_text())
    batches = list(dict.fromkeys(r["training_parameters"]["batch_size"] for r in runs))
    grid = list(itertools.product(("relu", "gelu"), batches, SEEDS, BATCH_NORM))
    if len(grid) != len(runs):
        raise ValueError(f"{name}: {len(runs)} runs, expected {len(grid)}")
    for key, r in zip(grid, runs):
        stored = (r["activation_function"], r["training_parameters"]["batch_size"],
                  r.get("random_state", key[2]), r.get("use_batch_norm", key[3]))
        if stored != key:
            raise ValueError(f"{name}: run order does not match the grid at {key}")
    return dict(zip(grid, runs))


def paired_values(runs, value):
    pairs = sorted(k[1:] for k in runs if k[0] == "relu")
    relu = np.array([value(runs[("relu", *p)]) for p in pairs])
    gelu = np.array([value(runs[("gelu", *p)]) for p in pairs])
    return relu, gelu


def log_ratio_summary(relu, gelu, n_boot=10_000, seed=0):
    """Geometric mean of GELU / ReLU with a bootstrap interval over pairs."""
    d = np.log(gelu / relu)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    low, high = np.exp(np.quantile(boot, [0.025, 0.975]))
    return {"ratio": np.exp(d.mean()), "low": low, "high": high,
            "gelu_wins": int((d < 0).sum()), "n": len(d), "p": wilcoxon(d).pvalue}


def main():
    rows = {}
    for task, (name, metric) in TASKS.items():
        runs = load_runs(name)
        for what, value in {
            "test loss": lambda r: r["final_test_loss"][metric],
            "best validation loss": lambda r: min(r["val_loss"]),
        }.items():
            rows[task, what] = log_ratio_summary(*paired_values(runs, value))
        up = lambda r: r["val_loss"][-1] / min(r["val_loss"])
        relu, gelu = paired_values(runs, up)
        rows[task, "final / best validation loss"] = log_ratio_summary(relu, gelu)

    print(f"{'task':24}{'metric':32}{'GELU/ReLU':>10}  {'95% interval':16}{'GELU lower':>11}{'p':>8}")
    for (task, what), s in rows.items():
        print(f"{task:24}{what:32}{s['ratio']:10.3f}  [{s['low']:.3f}, {s['high']:.3f}]"
              f"{s['gelu_wins']:>7}/{s['n']}{s['p']:9.3f}")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, task in enumerate(TASKS):
        runs = load_runs(TASKS[task][0])
        relu, gelu = paired_values(runs, lambda r: r["final_test_loss"][TASKS[task][1]])
        s = rows[task, "test loss"]
        ax.plot(gelu / relu, np.full(len(relu), i), "o", color="#9aa5b1", ms=5, alpha=.7)
        ax.errorbar(s["ratio"], i, xerr=[[s["ratio"] - s["low"]], [s["high"] - s["ratio"]]],
                    fmt="D", color="#1f4e79", capsize=4, ms=6)
    ax.axvline(1, color="black", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(range(len(TASKS)), TASKS)
    ax.invert_yaxis()
    ax.set_xlabel("Test loss, GELU / ReLU (left of 1: GELU better)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / "paired_comparison.png", dpi=160)


if __name__ == "__main__":
    main()
