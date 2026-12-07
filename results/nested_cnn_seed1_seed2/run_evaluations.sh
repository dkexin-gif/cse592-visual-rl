#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

output=results/nested_cnn_seed1_seed2
conditions=(unseen_color unseen_texture extreme_light distractors)
num_envs=1

evaluate() {
    local label=$1 condition=$2
    shift 2
    local csv="$output/${label}_${condition}.csv"
    if [[ -s $csv ]]; then
        return
    fi
    bash ood.sbatch eval_ood.py "$@" --dr-design nested --conditions "$condition" \
        --episodes 100 --num-envs "$num_envs" --eval-seed-base 1000000 --output "$csv" \
        > "$output/${label}_${condition}.log" 2>&1
}

run_path() {
    printf 'runs/ppo_rgb_nature_cnn_fixed_lr3e-4_ent0.0_n16_seed%s_5000000_l%s_nested_no_partial_reset' "$2" "$1"
}

case "$1" in
    finals)
        checkpoints=()
        for level in 1 2 3; do
            for seed in 1 2; do
                if [[ $level == 3 && $seed == 2 ]]; then
                    continue
                fi
                checkpoints+=("$(run_path "$level" "$seed")_continued/final_ckpt.pt")
            done
        done
        condition=${conditions[${SLURM_ARRAY_TASK_ID:?}]}
        evaluate finals "$condition" "${checkpoints[@]}"
        ;;
    sweep)
        if [[ -s $output/parallel_validated ]]; then
            num_envs=5
        fi
        index=${SLURM_ARRAY_TASK_ID:?}
        level=$((index / 2 + 1))
        seed=$((index % 2 + 1))
        initial=$(run_path "$level" "$seed")
        continued=${initial}_continued
        checkpoints=()
        for steps in 1024000 2048000 3072000 4096000; do
            checkpoints+=("$initial/ckpt_step$steps.pt")
        done
        if [[ $level != 3 || $seed != 2 ]]; then
            checkpoints+=("$initial/final_ckpt.pt")
            for steps in 1024000 2048000 3072000 4096000; do
                checkpoints+=("$continued/ckpt_step$steps.pt")
            done
        fi
        local_checkpoints=("${checkpoints[@]}")
        if [[ $level != 3 || $seed != 2 ]]; then
            local_checkpoints+=("$continued/final_ckpt.pt")
        fi
        evaluate "l${level}_seed${seed}" "l$level" "${local_checkpoints[@]}"
        for condition in "${conditions[@]}"; do
            evaluate "l${level}_seed${seed}" "$condition" "${checkpoints[@]}"
        done
        ;;
    l0_finals)
        checkpoints=()
        for level in 1 2 3; do
            for seed in 1 2; do
                checkpoints+=("$(run_path "$level" "$seed")_continued/final_ckpt.pt")
            done
        done
        evaluate finals l0 "${checkpoints[@]}"
        flock logs/nested_cnn_report.lock python "$output/make_report.py"
        ;;
    l0_sweep)
        index=${SLURM_ARRAY_TASK_ID:?}
        level=$((index / 2 + 1))
        seed=$((index % 2 + 1))
        initial=$(run_path "$level" "$seed")
        continued=${initial}_continued
        checkpoints=("$initial/final_ckpt.pt")
        for steps in 1024000 2048000 3072000 4096000; do
            checkpoints+=("$initial/ckpt_step$steps.pt" "$continued/ckpt_step$steps.pt")
        done
        evaluate "l${level}_seed${seed}" l0 "${checkpoints[@]}"
        flock logs/nested_cnn_report.lock python "$output/make_report.py"
        ;;
    validate)
        validation=$output/validation
        mkdir -p "$validation"
        checkpoint="$(run_path 3 2)_continued/final_ckpt.pt"
        bash ood.sbatch eval_ood.py "$checkpoint" --dr-design nested --conditions l3 "${conditions[@]}" \
            --episodes 100 --num-envs 5 --output "$validation/parallel.csv"
        python - "$validation/parallel.csv" "$output/parallel_validated" <<'PY'
import csv
from pathlib import Path
import sys

reference = {}
for path in (Path("results/eval_nested_l3_seed2_10m_l3.csv"), Path("results/compare_nested_l3_seed2_ood.csv")):
    with path.open() as source:
        for row in csv.DictReader(source):
            reference[row["checkpoint"], row["condition"]] = row
with Path(sys.argv[1]).open() as source:
    parallel = list(csv.DictReader(source))
if len(parallel) != 5:
    raise SystemExit("Expected five validation conditions")
for row in parallel:
    original = reference[row["checkpoint"], row["condition"]]
    for key in ("success_at_end", "success_once"):
        if float(row[key]) != float(original[key]):
            raise SystemExit(f"{row['condition']} {key} differs from the previous evaluation")
    if abs(float(row["mean_return"]) - float(original["mean_return"])) > 0.01:
        raise SystemExit(f"{row['condition']} mean return differs from the previous evaluation")
Path(sys.argv[2]).write_text("Five workers matched serial success counts and mean return within 0.01.\n")
PY
        ;;
    *) printf 'Expected finals, sweep, l0_finals, l0_sweep, or validate.\n' >&2; exit 2 ;;
esac
