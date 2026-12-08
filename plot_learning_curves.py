"""Combine deterministic CNN checkpoint evaluations and plot the learning curves."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from results.nested_cnn_seed1_seed2.make_report import STAGE_END, checkpoint_paths, load_results


OUTPUT = Path(__file__).resolve().parent / "results" / "learning_curves"
SEEDS = (1, 2, 3)
LEVELS = (0, 1, 2, 3)
COLUMNS = ("seed", "level", "cumulative_steps", "checkpoint", "eval_seed_base", "episodes",
           "success_count", "success_at_end", "success_once", "mean_return")


def collect_results():
    data = load_results()
    raw_groups = [(seed, 0) for seed in SEEDS] + [(3, level) for level in LEVELS if level]
    for seed, level in raw_groups:
        path = OUTPUT / "raw" / f"seed{seed}_l{level}.csv"
        if not path.is_file():
            continue
        expected = {checkpoint for _, _, checkpoint in checkpoint_paths(level, seed)}
        found = set()
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                checkpoint, condition = row["checkpoint"], row["condition"]
                if (checkpoint not in expected or checkpoint in found or condition != f"l{level}"
                        or (row["encoder"], row["dr_design"], row["episodes"], row["eval_seed_base"])
                        != ("nature_cnn", "nested", "100", "1000000")):
                    raise ValueError(f"Unexpected checkpoint or evaluation settings in {path}")
                if (int(row["success_count"]) != round(100 * float(row["success_at_end"]))
                        or not 0 <= float(row["success_at_end"]) <= float(row["success_once"]) <= 1):
                    raise ValueError(f"Invalid success metrics in {path}")
                found.add(checkpoint)
                data[checkpoint, condition] = row
        if found != expected:
            raise ValueError(f"Missing checkpoints in {path}: {sorted(expected - found)}")

    rows, missing = [], []
    for seed in SEEDS:
        for level in LEVELS:
            condition = f"l{level}"
            for step, _, checkpoint in checkpoint_paths(level, seed):
                row = data.get((checkpoint, condition))
                if row is None:
                    missing.append((seed, condition, step))
                    continue
                rows.append(dict(seed=seed, level=condition.upper(), cumulative_steps=step,
                                 **{column: row[column] for column in COLUMNS[3:]}))
    return rows, missing


def save_results(rows):
    with NamedTemporaryFile(mode="w", newline="", dir=OUTPUT, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            writer = csv.DictWriter(tmp, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            tmp.close()
            path.replace(OUTPUT / "learning_curves.csv")
        finally:
            path.unlink(missing_ok=True)


def plot_results(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import pandas as pd
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
    levels = [f"L{level}" for level in LEVELS]
    palette = dict(zip(levels[1:], sns.color_palette("colorblind", 3)))
    palette["L0"] = "#984EA3"
    data = pd.DataFrame(rows)
    data["steps_millions"] = data["cumulative_steps"] / 1_000_000
    data["success_percent"] = data["success_at_end"].astype(float) * 100
    for seed in SEEDS:
        subset = data[data["seed"] == seed]
        if not (subset["level"] == "L0").any():
            continue
        fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
        ax.axvline(STAGE_END / 1_000_000, color="0.45", linestyle="--", linewidth=1, zorder=1)
        ax.text(0.51, 0.98, "Resume training", transform=ax.transAxes,
                va="top", fontsize=9, color="0.35")
        sns.lineplot(data=subset, x="steps_millions", y="success_percent", hue="level",
                     style="level", hue_order=levels, style_order=levels, palette=palette,
                     markers=["^", "o", "s", "D"], dashes=False, estimator=None,
                     linewidth=2, markersize=5, ax=ax)
        ax.set(title=f"CNN learning curves · Seed {seed}", xlabel="Cumulative training steps (millions)",
               ylabel="Deterministic success at end", xlim=(0, 10.3), ylim=(-3, 103),
               xticks=range(0, 11), yticks=range(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.legend(title="Level", loc="upper left", frameon=True)
        sns.despine(ax=ax)
        try:
            fig.savefig(OUTPUT / f"seed{seed}.png", dpi=220)
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    rows, missing = collect_results()
    if args.require_complete and missing:
        raise SystemExit(f"Missing {len(missing)} checkpoint evaluations")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_results(rows)
    if rows:
        plot_results(rows)
    print(f"Validated {len(rows)}/{len(rows) + len(missing)} checkpoint evaluations.")


if __name__ == "__main__":
    main()
