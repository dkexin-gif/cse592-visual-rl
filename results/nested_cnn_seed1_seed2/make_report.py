"""Summarize matched nested CNN evaluations, including verified prior L3 results."""

import argparse
import csv
from pathlib import Path


OUTPUT = Path(__file__).resolve().parent
OOD = ("unseen_color", "unseen_texture", "extreme_light", "distractors")
OOD_LABELS = ("未见颜色", "未见纹理", "极端光照", "干扰物")
FINAL_HEADERS = ("训练级别", "训练 seed", "L0 结束成功", *OOD_LABELS, "OOD 均值")
STAGE_END = 4_997_120
SAVED_STEPS = (1_024_000, 2_048_000, 3_072_000, 4_096_000)


def checkpoint_paths(level, seed):
    level_tag = f"_l{level}" if level else ""
    stem = f"ppo_rgb_nature_cnn_fixed_lr3e-4_ent0.0_n16_seed{seed}_5000000{level_tag}_nested_no_partial_reset"
    for offset, name, final_label in (
        (0, stem, "（首训最终）"), (STAGE_END, stem + "_continued", "（续训最终）")
    ):
        directory = Path("runs") / name
        for step in SAVED_STEPS:
            yield offset + step, "", str(directory / f"ckpt_step{step}.pt")
        yield offset + STAGE_END, final_label, str(directory / "final_ckpt.pt")


def load_results():
    prior = (
        "compare_nested_l3_seed2_l3.csv",
        "eval_nested_l3_seed2_10m_l3.csv",
        "compare_nested_l3_seed2_ood.csv",
    )
    paths = [OUTPUT.parent / name for name in prior]
    paths += sorted(OUTPUT.glob("*.csv"))
    data = {}
    for path in paths:
        with path.open() as source:
            for row in csv.DictReader(source):
                key = row["checkpoint"], row["condition"]
                assert row["encoder"] == "nature_cnn" and row["dr_design"] == "nested", path
                assert row["episodes"] == "100" and row["eval_seed_base"] == "1000000", path
                assert int(row["success_count"]) == round(100 * float(row["success_at_end"])), path
                assert 0 <= float(row["success_at_end"]) <= float(row["success_once"]) <= 1, path
                if key in data and data[key] != row:
                    raise ValueError(f"conflicting results for {key} in {path}")
                data[key] = row
    return data


def markdown_table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def metric(row, key, scale=100, digits=0, suffix="%"):
    if row is None:
        return "—"
    return f"{scale * float(row[key]):.{digits}f}{suffix}"


def ood_cells(rows):
    values = [metric(row, "success_at_end") for row in rows]
    average = "—"
    if all(row is not None for row in rows):
        average = f"{sum(int(row['success_count']) for row in rows) / len(OOD):.2f}%"
    return values + [average]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    data = load_results()
    final_rows = []
    sections = []
    missing = []
    expected = set()
    for level in range(1, 4):
        for seed in (1, 2):
            condition = f"l{level}"
            group_rows = []
            for step, label, checkpoint in checkpoint_paths(level, seed):
                keys = [(checkpoint, c) for c in (condition, "l0", *OOD)]
                expected.update(keys)
                missing.extend(key for key in keys if key not in data)
                own, l0, *shifted = [data.get(key) for key in keys]
                l0_success = metric(l0, "success_at_end")
                ood = ood_cells(shifted)
                group_rows.append([
                    f"{step:,}{label}",
                    metric(own, "success_at_end"),
                    metric(own, "success_once"),
                    metric(own, "mean_return", scale=1, digits=2, suffix=""),
                    l0_success,
                    *ood,
                ])
                if step == 2 * STAGE_END:
                    final_rows.append([f"L{level}", str(seed), l0_success, *ood])
            sections.extend(["", f"## L{level} · seed {seed}", ""])
            sections.extend(markdown_table(
                ("累计步数", f"L{level} 结束成功", f"L{level} 曾成功", f"L{level} 平均回报",
                 "L0 结束成功", *OOD_LABELS, "OOD 均值"),
                group_rows,
            ))
    if missing and args.require_complete:
        raise SystemExit(f"{len(missing)} checkpoint–condition evaluations are still missing")

    lines = [
        "# Nested CNN 确定性评估",
        "",
        "每组评估对应的 L1、L2 或 L3 场景、固定 L0 场景及四种 OOD 场景。每个 checkpoint 在每个场景使用"
        "相同的 100 个评估 seed（1,000,000–1,000,099）。L0 和 OOD 各列为结束时成功率，OOD 均值对四类等权。",
        "累计步数包含首训的 4,997,120 步。表中包括按百万步保存的 checkpoint 和两阶段最终 checkpoint。",
        f"已核对 {len(expected) - len(missing)}/{len(expected)} 个 checkpoint 与场景组合。"
        + ("「—」表示评估尚未写出。" if missing else ""),
    ]
    if (OUTPUT / "parallel_validated").is_file():
        lines.append(
            "保存点评估并行运行 5 个仿真环境，每局仍以单条观测执行策略。"
            "L3 seed 2 续训最终 checkpoint 的五种场景与原评估成功计数一致，平均回报差小于 0.01。"
        )
    lines.extend([
        "",
        "## 续训最终 checkpoint 的 L0 和 OOD 成功率",
        "",
        *markdown_table(FINAL_HEADERS, final_rows),
        *sections,
    ])
    report = OUTPUT / "report.md"
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(report)
    print("\n".join(markdown_table(FINAL_HEADERS, final_rows)))
    print(f"Verified {len(expected) - len(missing)}/{len(expected)} checkpoint–condition evaluations.")


if __name__ == "__main__":
    main()
