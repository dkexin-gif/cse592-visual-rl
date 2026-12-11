"""Learning curves over 3 training seeds: success on each model's own training level
(L1, L2, L3) at every saved checkpoint, 100 deterministic episodes each.

Inputs (paths relative to the repo folder):
  results/learning_curves/learning_curves.csv          CNN, from plot_learning_curves.py
  results/learning_curves/resnet_raw/seed{s}_l{L}.csv  ResNet, from eval_resnet_curves.sbatch (optional)
Output: results/learning_curves/learning_curves_3seeds.png

A run whose success never reaches 5% is drawn dashed and left out of the mean.
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
if ROOT.name == "results":
    ROOT = ROOT.parent
CURVES = ROOT / "results" / "learning_curves"
STAGE_END = 4_997_120
COLORS = {"CNN": "#1f5fa8", "ResNet-18 (frozen)": "#d08a16"}
FAILED_MAX = 0.05


def cumulative_step(checkpoint):
    offset = STAGE_END if "_continued" in checkpoint else 0
    match = re.search(r"ckpt_step(\d+)\.pt$", checkpoint)
    return offset + (int(match.group(1)) if match else STAGE_END)


def load():
    curves = defaultdict(dict)                     # (encoder, level, seed) -> {step: success}
    with (CURVES / "learning_curves.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = ("CNN", int(row["level"][1:]), int(row["seed"]))
            curves[key][int(row["cumulative_steps"])] = float(row["success_at_end"])
    for path in sorted((CURVES / "resnet_raw").glob("seed*_l*.csv")):
        seed, level = map(int, re.match(r"seed(\d+)_l(\d+)", path.stem).groups())
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["condition"] == f"l{level}":
                    curves[("ResNet-18 (frozen)", level, seed)][cumulative_step(row["checkpoint"])] = \
                        float(row["success_at_end"])
    return curves


def plot(curves, out, base=28, small=24):
    encoders = [e for e in COLORS if any(k[0] == e for k in curves)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    failed = []
    for ax, level in zip(axes, (1, 2, 3)):
        ax.axvline(5, color="0.6", ls=":", lw=2, zorder=0)
        for enc in encoders:
            runs = {s: c for (e, l, s), c in curves.items() if e == enc and l == level}
            good = []
            for seed, c in sorted(runs.items()):
                steps = np.array(sorted(c)); y = np.array([c[s] for s in steps]) * 100
                bad = y.max() < FAILED_MAX * 100
                ax.plot(steps / 1e6, y, color=COLORS[enc], lw=1.5, alpha=0.6 if bad else 0.3,
                        ls="--" if bad else "-", zorder=1)
                if bad:
                    failed.append(f"{enc} L{level} seed {seed}")
                else:
                    good.append((steps, y))
            if good:
                steps = good[0][0]
                mean = np.mean([y for _, y in good], axis=0)
                ax.plot(steps / 1e6, mean, color=COLORS[enc], lw=4, marker="o", ms=8, zorder=3,
                        label=f"{enc}: mean over seeds")
        ax.set_title(f"L{level}", fontsize=base, loc="center")
        ax.set_xlim(0, 10.3); ax.set_ylim(-3, 103)
        ax.set_xticks([1, 5, 10]); ax.tick_params(labelsize=small)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Success on training\nlevel (%)", fontsize=base)
    fig.supxlabel("Training steps (millions)", fontsize=base, y=-0.1)
    axes[0].text(5.2, 99, "resume", fontsize=small, color="0.45", va="top")
    from matplotlib.lines import Line2D
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color="0.5", lw=1.5, alpha=0.6), Line2D([], [], color="0.5", lw=1.5, ls="--")]
    labels += ["single seed", "failed run (not in mean)"]
    fig.legend(handles, labels, fontsize=small, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.97), ncol=2, handlelength=1.5)
    fig.savefig(out, dpi=400, bbox_inches="tight", facecolor="white")
    return fig, failed


if __name__ == "__main__":
    fig, failed = plot(load(), CURVES / "learning_curves_3seeds.png")
    print("saved", CURVES / "learning_curves_3seeds.png", "| failed runs (dashed, not in mean):", failed or "none")
