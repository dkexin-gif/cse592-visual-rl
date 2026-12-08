"""Summarize the three OOD suites for fixed-scene CNNs at 5M and 10M."""

import argparse
import csv
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from eval_ood import write_csv
from ood_protocol import CANONICAL, COMPOSITIONAL, DIVERSE, EPISODES, L1_REFERENCE, SEED_BASE
from report_ood_suites import mean, rate, table
from results.nested_cnn_seed1_seed2.make_report import STAGE_END, checkpoint_paths


OUTPUT = Path(__file__).resolve().parent / "results" / "ood_suites" / "l0"
SEEDS = (1, 2, 3)
EVAL_GROUPS = (("canonical", CANONICAL), ("diverse", (L1_REFERENCE, *DIVERSE[1:])),
               ("compositional", COMPOSITIONAL))


def collect():
    results = {}
    for seed, (suite, conditions) in product(SEEDS, EVAL_GROUPS):
        path = OUTPUT / "raw" / f"seed{seed}_{suite}.csv"
        if not path.is_file():
            continue
        checkpoints = {checkpoint: steps for steps, label, checkpoint in checkpoint_paths(0, seed) if label}
        expected = set(product(checkpoints, conditions))
        by_checkpoint = {}
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                key = row["checkpoint"], row["condition"]
                count = int(row["success_count"])
                if (key not in expected or key in by_checkpoint
                        or (row["encoder"], row["dr_design"], int(row["episodes"]), int(row["eval_seed_base"]))
                        != ("nature_cnn", "nested", EPISODES, SEED_BASE)
                        or not 0 <= count / EPISODES == float(row["success_at_end"]) <= float(row["success_once"]) <= 1):
                    raise ValueError(f"Unexpected checkpoint or evaluation settings in {path}")
                by_checkpoint[key] = row
        if by_checkpoint.keys() != expected:
            raise ValueError(f"Missing checkpoints in {path}")

        seen = {key: set() for key in expected}
        successes = dict.fromkeys(expected, 0)
        with path.with_suffix(".episodes.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                key, eval_seed = (row["checkpoint"], row["condition"]), int(row["seed"])
                success = int(row["success_at_end"])
                if (key not in seen or eval_seed in seen[key]
                        or not SEED_BASE <= eval_seed < SEED_BASE + EPISODES or success not in (0, 1)):
                    raise ValueError(f"Unexpected episode in {path}")
                seen[key].add(eval_seed)
                successes[key] += success
        for (checkpoint, condition), row in by_checkpoint.items():
            steps = checkpoints[checkpoint]
            key = checkpoint, condition
            if len(seen[key]) != EPISODES or successes[key] != int(row["success_count"]):
                raise ValueError(f"Summary and episode records disagree in {path}")
            results[seed, steps, condition] = dict(seed=seed, cumulative_steps=steps, **row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    results = collect()
    total = len(SEEDS) * 2 * sum(len(conditions) for _, conditions in EVAL_GROUPS)
    if args.require_complete and len(results) != total:
        raise SystemExit(f"Incomplete L0 OOD evaluations: {len(results)}/{total}")
    if results:
        write_csv(OUTPUT / "l0_ood.csv", [results[key] for key in sorted(results)])

    counts = {key: int(row["success_count"]) for key, row in results.items()}
    lines = ["# L0 CNN 的三套 OOD 评估", "",
             "每个条件使用相同的 100 个评估 seed（1,000,000–1,000,099），按回合结束时的成功率统计。"
             "未见颜色在 Canonical 和 Diverse 两套中共用。套件均值对条件等权。", "",
             "对 L0 模型来说，Diverse 条件的 L1 配色本身也引入了外观变化。", "",
             f"已核对 **{len(results)}/{total}** 个 checkpoint 与场景组合。", ""]
    for title, conditions, labels in (
        ("Canonical OOD", CANONICAL, ("未见颜色", "未见纹理", "极端光照", "干扰物")),
        ("Diverse OOD", DIVERSE, ("未见颜色", "未见纹理", "极端光照", "干扰物")),
        ("Compositional OOD", COMPOSITIONAL, ("颜色 + 纹理", "颜色 + 光照", "纹理 + 光照", "颜色 + 光照 + 纹理", "All OOD")),
    ):
        rows = []
        for seed, steps in product(SEEDS, (STAGE_END, 2 * STAGE_END)):
            values = [counts.get((seed, steps, condition)) for condition in conditions]
            rows.append((str(seed), f"{steps:,}", *(rate(count) for count in values), mean(values)))
        lines.extend(table(title, ("训练 seed", "累计步数", *labels, "均值"), rows))
    lines.extend(table("L1 配色对照", ("训练 seed", "累计步数", "成功率"), [
        (str(seed), f"{steps:,}", rate(counts.get((seed, steps, L1_REFERENCE))))
        for seed, steps in product(SEEDS, (STAGE_END, 2 * STAGE_END))
    ]))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=OUTPUT, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write("\n".join(lines).rstrip() + "\n")
            out.close()
            temporary.replace(OUTPUT / "report.md")
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Validated {len(results)}/{total} L0 OOD evaluations.")


if __name__ == "__main__":
    main()
