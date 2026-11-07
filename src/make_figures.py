"""Generates the paper's charts from results/decision_matrix.json."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paths import DECISION_MATRIX, FIGURES_DIR, ensure_dirs


def load():
    with open(DECISION_MATRIX) as fh:
        return json.load(fh)


def plot_confusion_matrices(payload, path):
    models = payload["models"]
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.8))
    for ax, (name, rec) in zip(np.atleast_1d(axes), models.items()):
        cm = np.array(rec["confusion"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                # Flip the label colour on dark cells so it stays readable.
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        fontsize=13,
                        color="white" if cm[i, j] > cm.max() * 0.6 else "black")
        ax.set_xticks([0, 1], ["human", "ai"])
        ax.set_yticks([0, 1], ["human", "ai"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{name}\nacc {rec['metrics']['accuracy']:.4f}", fontsize=10)
    fig.suptitle("Confusion matrices (validation split)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_criteria(payload, path):
    """Every criterion side by side, for the ranked candidates only (ablations
    are excluded from the ranking, so they are excluded here too). Error bars
    are the spreads fuzzy TOPSIS builds its triangles from."""
    names = [n for n, rec in payload["models"].items() if not rec.get("ablation")]
    criteria = payload["criteria"]
    fig, axes = plt.subplots(1, len(criteria), figsize=(3.4 * len(criteria), 4))
    cost_spreads = []

    for ax, crit in zip(axes, criteria):
        recs = [payload["models"][n] for n in names]
        values = np.array([r["crisp"][crit] for r in recs])
        is_cost = payload["directions"][criteria.index(crit)] == "cost"
        colours = ["#c44" if n == "DistilBERT" else "#888" for n in names]
        spreads = [r["intervals"].get(crit) for r in recs]
        if all(sp is not None for sp in spreads):
            yerr = np.array([[v - sp[0] for v, sp in zip(values, spreads)],
                             [sp[2] - v for v, sp in zip(values, spreads)]]).clip(min=0)
        else:
            yerr = None
        ax.bar(range(len(names)), values, yerr=yerr, capsize=4, color=colours)
        if is_cost:
            ax.set_yscale("log")
            cost_spreads.append(values.max() / values.min())
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        arrow = "lower is better" if is_cost else "higher is better"
        ax.set_title(f"{crit}\n{arrow}", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Decision criteria on the validation split. Cost criteria are "
                 f"log-scaled (they span up to {max(cost_spreads):.0f}x across models)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_quality_intervals(payload, path):
    """Sensitivity and false-accusation rate with 95% bootstrap intervals on
    the test split."""
    names = list(payload["models"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ("sensitivity", "false_accusation_rate")):
        tfns = [payload["models"][n]["test"]["intervals"][metric] for n in names]
        points = [t[1] for t in tfns]
        ax.errorbar(range(len(names)), points,
                    yerr=[[p - t[0] for p, t in zip(points, tfns)],
                          [t[2] - p for p, t in zip(points, tfns)]],
                    fmt="o", capsize=6, markersize=8, linewidth=2)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(alpha=0.3)
    fig.suptitle("Test-split sensitivity and false-accusation rate, 95% bootstrap intervals")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ensure_dirs()
    payload = load()

    for fn, name in (
        (plot_confusion_matrices, "confusion_matrices.png"),
        (plot_criteria, "criteria_comparison.png"),
        (plot_quality_intervals, "quality_intervals.png"),
    ):
        path = FIGURES_DIR / name
        fn(payload, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
