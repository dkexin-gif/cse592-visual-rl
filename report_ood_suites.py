"""Combine existing Canonical and new OOD evaluations of the final checkpoints."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean as average, stdev
from tempfile import NamedTemporaryFile

from ood_protocol import CANONICAL, COMPOSITIONAL, DIVERSE, EPISODES, L1_REFERENCE, NEW_SCENES, SEED_BASE


RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = RESULTS / "ood_suites"
MODELS = tuple((encoder, seed, level) for encoder, seed in (
    ("nature_cnn", 1), ("nature_cnn", 2), ("nature_cnn", 3),
    ("resnet18_frozen_spatial", 1), ("resnet18_frozen_spatial", 2), ("resnet18_frozen_spatial", 3)
) for level in range(1, 4))
RUN = re.compile(r"ppo_rgb_(.+)_fixed_lr3e-4_ent0\.0_n16_seed([123])_5000000_l([123])_nested_no_partial_reset_continued")
CONDITIONS = ("l0", *CANONICAL, *NEW_SCENES)


def model_key(row):
    checkpoint = Path(row["checkpoint"])
    match = RUN.fullmatch(checkpoint.parent.name)
    if checkpoint.name != "final_ckpt.pt" or not match:
        return None
    encoder, seed, level = match.groups()
    if encoder != row["encoder"]:
        raise ValueError(f"Encoder does not match checkpoint {checkpoint}")
    return encoder, int(seed), int(level)


def load_results():
    reference = [OUTPUT / "canonical_reference.csv"]
    reference.extend(sorted((RESULTS / "nested_cnn_seed1_seed2").glob("finals_*.csv")))
    reference.extend(sorted(RESULTS.glob("resnet_nested_l[123]_10m.csv")))
    summaries = [p for p in sorted(OUTPUT.glob("*.csv"))
                 if p.name != "canonical_reference.csv" and not p.name.endswith(".episodes.csv")]
    counts, episodes = {}, {}
    for path in (*reference, *summaries):
        with path.open() as source:
            for row in csv.DictReader(source):
                model = model_key(row)
                condition = row["condition"]
                if model not in MODELS or condition not in CONDITIONS:
                    continue
                if (row["dr_design"], int(row["episodes"]), int(row["eval_seed_base"])) != ("nested", EPISODES, SEED_BASE):
                    raise ValueError(f"Unexpected evaluation protocol in {path}")
                count = int(row["success_count"])
                if not 0 <= count <= EPISODES or float(row["success_at_end"]) != count / EPISODES:
                    raise ValueError(f"Invalid success count in {path}")
                key = model, condition
                if key in counts and counts[key] != count:
                    raise ValueError(f"Conflicting results for {key} in {path}")
                counts[key] = count
    for path in summaries:
        with path.with_suffix(".episodes.csv").open() as source:
            for row in csv.DictReader(source):
                model = model_key(row)
                condition = row["condition"]
                seed = int(row["seed"])
                success = int(row["success_at_end"])
                if (model not in MODELS or condition not in CONDITIONS or row["dr_design"] != "nested"
                        or not SEED_BASE <= seed < SEED_BASE + EPISODES or success not in (0, 1)):
                    raise ValueError(f"Invalid episode in {path}")
                by_seed = episodes.setdefault((model, condition), {})
                if seed in by_seed:
                    raise ValueError(f"Duplicate episode in {path} for {model}, {condition}, seed {seed}")
                by_seed[seed] = (json.loads(row["appearance"]), row["initial_state"], success)
    for key, by_seed in episodes.items():
        if len(by_seed) != EPISODES or counts.get(key) != sum(item[2] for item in by_seed.values()):
            raise ValueError(f"Per-episode records do not match the summary for {key}")
    return counts, episodes


def paired_drop(episodes, model, reference, shifted):
    before = episodes.get((model, reference))
    after = episodes.get((model, shifted))
    if before is None or after is None:
        return "—"
    for seed, (appearance, state, _) in before.items():
        other, other_state, _ = after[seed]
        if reference == L1_REFERENCE:
            field = dict(diverse_unseen_texture="patterns", diverse_extreme_light="light",
                         diverse_distractors="distractors")[shifted]
        else:
            field = "distractors"
        if state != other_state or appearance != {**other, field: appearance[field]}:
            raise ValueError(f"Unmatched scenes for {model}, {reference}, {shifted}, seed {seed}")
    drop = sum(before[seed][2] - after[seed][2] for seed in before) * 100 / EPISODES
    return f"{drop:+.0f} pp"


def table(title, headers, rows):
    return [f"## {title}", "", "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def model_columns(model):
    encoder, seed, level = model
    return ("CNN" if encoder == "nature_cnn" else "ResNet-18 spatial", f"L{level}", str(seed))


def rate(count):
    return "—" if count is None else f"{100 * count / EPISODES:.0f}%"


def mean(counts):
    if any(count is None for count in counts):
        return "—"
    return f"{100 * sum(counts) / (len(counts) * EPISODES):.2f}%"


def cnn_seed_statistics(counts, level, conditions, encoder="nature_cnn"):
    per_seed = [[counts.get(((encoder, seed, level), c)) for c in conditions] for seed in (1, 2, 3)]
    if any(count is None for values in per_seed for count in values):
        return "—"
    scores = [100 * average(values) / EPISODES for values in per_seed]
    return f"{average(scores):.2f}% ± {stdev(scores):.2f} pp"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    counts, episodes = load_results()
    expected = {(model, condition) for model in MODELS
                for condition in (CONDITIONS if model[1] == 3 else NEW_SCENES)}
    completed = len(expected.intersection(episodes))
    if args.require_complete and (completed != len(expected) or any(
            (model, condition) not in counts for model in MODELS for condition in ("l0", *CANONICAL))):
        raise SystemExit(f"Incomplete evaluation: {completed}/{len(expected)} new model–condition pairs")

    header = ("Encoder", "Level", "Seed")
    shifts = ("未见颜色", "未见纹理", "极端光照", "干扰物", "均值")
    lines = ["# 10M 最终模型的三套 OOD 评估", "",
             "每个条件用相同的 100 个评估 seed（1,000,000–1,000,099）。成功率按回合结束时统计，"
             "各套件均值对条件等权。CNN 与 ResNet 的配对比较使用共同的训练 seed 1。", "",
             f"新增评估已核对 **{completed}/{len(expected)}** 个模型与场景组合。— 表示待测。", ""]
    for title, control, conditions in (("Canonical OOD", "l0", CANONICAL), ("Diverse OOD", L1_REFERENCE, DIVERSE),
                                       ("Compositional OOD", None, COMPOSITIONAL)):
        if control == "l0":
            labels = ("L0", *shifts)
        elif control == L1_REFERENCE:
            labels = ("L1 配色对照", *shifts)
        else:
            labels = ("颜色 + 纹理", "颜色 + 光照", "纹理 + 光照", "颜色 + 光照 + 纹理", "All OOD", "均值")
        rows = []
        for model in MODELS:
            values = [counts.get((model, condition)) for condition in conditions]
            baseline = [rate(counts.get((model, control)))] if control else []
            rows.append([*model_columns(model), *baseline, *(rate(value) for value in values), mean(values)])
        lines += table(title, (*header, *labels), rows)
    for encoder, name in (("nature_cnn", "CNN"), ("resnet18_frozen_spatial", "ResNet-18 spatial")):
        lines += table(f"{name} 三个训练 seed 的均值与样本标准差",
                       ("Level", "L0", "Canonical OOD", "Diverse OOD", "Compositional OOD"), [
            [f"L{level}", *(cnn_seed_statistics(counts, level, conditions, encoder)
                            for conditions in (("l0",), CANONICAL, DIVERSE, COMPOSITIONAL))]
            for level in range(1, 4)
        ])
    lines += ["配对下降以百分点表示，正值表示加入扰动后成功率下降。", ""]
    lines += table("配对成功率变化", (*header, "未见纹理", "极端光照", "干扰物", "三因素 → All OOD"), [
        [*model_columns(model), *(paired_drop(episodes, model, L1_REFERENCE, c) for c in DIVERSE[1:]),
         paired_drop(episodes, model, "comp_color_light_texture", "comp_all")]
        for model in MODELS
    ])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=OUTPUT, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write("\n".join(lines) + "\n")
            out.close()
            temporary.replace(OUTPUT / "report.md")
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Validated {completed}/{len(expected)} new model–condition pairs.")


if __name__ == "__main__":
    main()
