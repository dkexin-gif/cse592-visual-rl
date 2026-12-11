"""Poster figures for Results 1-3 with all training levels L0-L3 (10M final checkpoints).

Run from the repo root:  python make_all_figures.py
Outputs go to results/figures/: result1_diversity.png, result2_factors.png, result3_learning_curves.png

Inputs (all relative to the repo root; a missing input is skipped with a message):
  results/figures/suite_results.csv                    L1-L3 suite results at 10M (both encoders)
  results/ood_suites/l0/raw/seed{s}_{suite}.csv        CNN L0 suites (5M and 10M; the 10M rows are used)
  results/ood_suites/l0_resnet/raw/seed{s}_{suite}.csv ResNet L0 suites (eval_l0_resnet.sbatch)
  results/learning_curves/learning_curves.csv          CNN curves, L0-L3
  results/learning_curves/resnet_raw/seed{s}_l{L}.csv  ResNet curves, L1-L3 (eval_resnet_curves.sbatch)
  results/learning_curves/raw_<encoder>/seed{s}_l{L}.csv  any other curve (eval_curves.sbatch, e.g. ResNet L0)

Every run is shown at its final (10M) checkpoint. A run whose learning curve never reaches 5%
success never learned the task; it is drawn dashed in Result 3 and left out of all means.
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT = RES / "figures"
BASE, SMALL = 20, 17                     # font sizes (pt): axis labels/titles, ticks/annotations
COL = {"CNN": "#1f5fa8", "ResNet": "#d08a16"}
LABEL = {"CNN": "CNN (from scratch)", "ResNet": "ResNet-18 (frozen, ImageNet)"}
ENC = {"nature_cnn": "CNN", "resnet18_frozen_spatial": "ResNet"}
SINGLE = ["unseen_color", "diverse_unseen_texture", "diverse_extreme_light", "diverse_distractors"]
COMBINED = ["comp_color_texture", "comp_color_light", "comp_texture_light", "comp_color_light_texture", "comp_all"]
R2_LEVELS = (1, 2, 3)                    # Result 2 pools the policies trained with diversity
STAGE_END = 4_997_120
FAILED_MAX = 0.05


# ----------------------------------------------------------------------------- data
def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def learning_curves():
    """(encoder, level, seed) -> {cumulative step: success in [0, 1]}"""
    curves = defaultdict(dict)
    path = RES / "learning_curves" / "learning_curves.csv"
    if path.is_file():
        for r in read_csv(path):
            curves[("CNN", int(r["level"][1:]), int(r["seed"]))][int(r["cumulative_steps"])] = float(r["success_at_end"])
    sources = [(p, "ResNet") for p in (RES / "learning_curves" / "resnet_raw").glob("seed*_l*.csv")]
    sources += [(p, ENC[p.parent.name[4:]]) for p in (RES / "learning_curves").glob("raw_*/seed*_l*.csv")
                if p.parent.name[4:] in ENC]
    for path, enc in sources:
        seed, level = map(int, re.match(r"seed(\d+)_l(\d+)", path.stem).groups())
        for r in read_csv(path):
            if r["condition"] == f"l{level}":
                m = re.search(r"ckpt_step(\d+)\.pt$", r["checkpoint"])
                step = (STAGE_END if "_continued" in r["checkpoint"] else 0) + (int(m.group(1)) if m else STAGE_END)
                curves[(enc, level, seed)][step] = float(r["success_at_end"])
    return curves


def suite_results(curves):
    """List of dicts: encoder, level, seed and one success value (%) per condition, at 10M."""
    never_learned = {k for k, c in curves.items() if c and max(c.values()) < FAILED_MAX}
    rows = []
    path = OUT / "suite_results.csv"
    if path.is_file():
        for r in read_csv(path):
            rows.append({k: (v if k == "encoder" else float(v)) for k, v in r.items() if k != "failed_run" and v != ""})
    else:
        print("missing", path.relative_to(ROOT))
    for enc, folder in (("CNN", "l0"), ("ResNet", "l0_resnet")):
        files = sorted((RES / "ood_suites" / folder / "raw").glob("seed*_*.csv"))
        files = [p for p in files if not p.name.endswith(".episodes.csv")]
        if not files:
            print(f"no {enc} L0 suite results yet (results/ood_suites/{folder}/raw)")
        runs = defaultdict(dict)
        for p in files:
            seed = int(re.match(r"seed(\d+)_", p.name).group(1))
            for r in read_csv(p):
                if "_continued" in r["checkpoint"]:             # 10M final checkpoint
                    runs[seed][r["condition"]] = 100 * float(r["success_at_end"])
        for seed, conds in runs.items():
            rows.append(dict(encoder=enc, level=0.0, seed=float(seed), **conds))
    for r in rows:
        r["level"], r["seed"] = int(r["level"]), int(r["seed"])
    kept = [r for r in rows if (r["encoder"], r["level"], r["seed"]) not in never_learned]
    dropped = sorted({(r["encoder"], r["level"], r["seed"]) for r in rows} - {(r["encoder"], r["level"], r["seed"]) for r in kept})
    if dropped:
        print("left out (never learned):", dropped)
    return kept


# ----------------------------------------------------------------------------- figures
def tidy(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    getattr(ax, f"{grid_axis}axis").grid(True, color="0.9", lw=1.2)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=SMALL)


def result1(rows):
    levels = sorted({r["level"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    rng = np.random.default_rng(0)
    for ax, (title, conds) in zip(axes, (("Single shifts", SINGLE), ("Combined shifts", COMBINED))):
        tidy(ax)
        for enc in ("CNN", "ResNet"):
            dx = -0.09 if enc == "CNN" else 0.09
            xs, means, sds = [], [], []
            for L in levels:
                vals = [np.mean([r[c] for c in conds]) for r in rows
                        if r["encoder"] == enc and r["level"] == L and all(c in r for c in conds)]
                if not vals:
                    continue
                ax.scatter(L + dx + rng.uniform(-0.03, 0.03, len(vals)), vals, s=90, color=COL[enc],
                           alpha=0.35, edgecolor="none", zorder=2)
                xs.append(L + dx); means.append(np.mean(vals))
                sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
            if not xs:
                continue
            xs, m, s = map(np.array, (xs, means, sds))
            ax.fill_between(xs, m - s, m + s, color=COL[enc], alpha=0.12, lw=0, zorder=1)
            ax.plot(xs, m, color=COL[enc], lw=4, marker="o", ms=14, mec="white", mew=2.5, zorder=3)
            if ax is axes[-1]:
                ax.text(xs[-1] + 0.12, m[-1], enc, color=COL[enc], fontsize=SMALL + 1, va="center", fontweight="bold")
        ax.set_title(title, fontsize=BASE, color="0.25")
        ax.set_xticks(levels); ax.set_xticklabels([f"L{L}" for L in levels])
        ax.set_xlim(levels[0] - 0.35, levels[-1] + 0.35)
    axes[0].set_ylim(0, 85)
    axes[0].set_ylabel("OOD success (%)", fontsize=BASE)
    fig.supxlabel("Training diversity level", fontsize=BASE, y=-0.06)
    return fig


def result2(rows):
    rows = [r for r in rows if r["level"] in R2_LEVELS]
    cats = [("No shift (L1 colors)", "l1_color_reference"), ("Unseen colors", "unseen_color"),
            ("Extreme lighting", "diverse_extreme_light"), ("Unseen textures", "diverse_unseen_texture"),
            ("Distractors", "diverse_distractors"), ("All shifts at once", "comp_all")]
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    tidy(ax, "x"); ax.spines["left"].set_visible(False)
    rng = np.random.default_rng(1)
    for i, (name, key) in enumerate(cats):
        y = len(cats) - 1 - i
        if i == 0:
            ax.axhspan(y - 0.45, y + 0.45, color="0.95", zorder=0)
        means = {}
        for enc, dy in (("CNN", 0.16), ("ResNet", -0.16)):
            vals = np.array([r[key] for r in rows if r["encoder"] == enc and key in r])
            ax.scatter(vals, y + dy + rng.uniform(-0.07, 0.07, len(vals)), s=80, color=COL[enc],
                       alpha=0.3, edgecolor="none", zorder=2)
            means[enc] = vals.mean()
        ax.plot([means["CNN"], means["ResNet"]], [y + 0.16, y - 0.16], color="0.6", lw=2.5, zorder=3)
        for enc, dy in (("CNN", 0.16), ("ResNet", -0.16)):
            ax.scatter(means[enc], y + dy, s=420, color=COL[enc], edgecolor="white", lw=2.5, zorder=4, marker="D")
        d = means["ResNet"] - means["CNN"]
        winner = "ResNet" if d > 0 else "CNN"
        txt, c = ("tie", "0.45") if abs(d) < 3 else (f"{winner} +{abs(d):.0f}", COL[winner])
        ax.text(103, y, txt, color=c, fontsize=SMALL, fontweight="bold", va="center", ha="left")
    ax.set_yticks(range(len(cats))); ax.set_yticklabels([c[0] for c in cats][::-1], fontsize=SMALL + 1)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-2, 100); ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlabel("Success rate (%)", fontsize=BASE)
    handles = [Line2D([], [], marker="D", ls="", ms=16, color=COL[e], mec="white", mew=2) for e in COL]
    handles.append(Line2D([], [], marker="o", ls="", ms=9, color="0.55", alpha=0.5))
    ax.legend(handles, [LABEL[e] for e in COL] + ["single run"], fontsize=SMALL, frameon=False,
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, columnspacing=1.2, handletextpad=0.3)
    return fig


def result3(curves):
    levels = sorted({k[1] for k in curves})
    fig, axes = plt.subplots(1, len(levels), figsize=(3.4 * len(levels) + 1.4, 4.6), sharey=True,
                             gridspec_kw=dict(wspace=0.12))
    axes = np.atleast_1d(axes)
    for ax, level in zip(axes, levels):
        tidy(ax)
        ax.axvline(5, color="0.6", ls=":", lw=2, zorder=0)
        for enc in ("CNN", "ResNet"):
            runs = {s: c for (e, l, s), c in curves.items() if e == enc and l == level and c}
            good = []
            for seed, c in sorted(runs.items()):
                x = np.array(sorted(c)); y = np.array([c[s] for s in x]) * 100
                bad = y.max() < FAILED_MAX * 100
                ax.plot(x / 1e6, y, color=COL[enc], lw=1.5, alpha=0.6 if bad else 0.3, ls="--" if bad else "-", zorder=1)
                if not bad:
                    good.append(dict(zip(x, y)))
            if good:
                steps = sorted(set.intersection(*(set(g) for g in good)))
                ax.plot(np.array(steps) / 1e6, [np.mean([g[s] for g in good]) for s in steps], color=COL[enc],
                        lw=4, marker="o", ms=8, zorder=3)
        ax.set_title(f"L{level}", fontsize=BASE, color="0.25")
        ax.set_xlim(0, 10.3); ax.set_ylim(-3, 103); ax.set_xticks([1, 5, 10])
    axes[0].set_ylabel("Success on training\nlevel (%)", fontsize=BASE)
    axes[0].text(5.3, 100, "resume", fontsize=SMALL - 2, color="0.45", va="top")
    fig.supxlabel("Training steps (millions)", fontsize=BASE, y=-0.08)
    handles = [Line2D([], [], color=COL[e], lw=4, marker="o", ms=8) for e in COL]
    handles += [Line2D([], [], color="0.5", lw=1.5, alpha=0.6), Line2D([], [], color="0.5", lw=1.5, ls="--")]
    fig.legend(handles, [f"{LABEL[e]}: mean of seeds" for e in COL] + ["single seed", "never learned (not in mean)"],
               fontsize=SMALL, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves = learning_curves()
    rows = suite_results(curves)
    for make, data, name in ((result1, rows, "result1_diversity.png"), (result2, rows, "result2_factors.png"),
                             (result3, curves, "result3_learning_curves.png")):
        fig = make(data)
        fig.savefig(OUT / name, dpi=400, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print("saved", (OUT / name).relative_to(ROOT))
