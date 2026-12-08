#!/bin/bash
#SBATCH --job-name=cnn-l0-ood
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:22:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
seed=${1:?Pass the training seed}
case "$seed" in 1|2|3) ;; *) exit 2 ;; esac

config=$(python - "${SLURM_ARRAY_TASK_ID:?}" <<'PY'
import sys
from ood_protocol import EPISODES, SEED_BASE
from report_l0_ood import EVAL_GROUPS

index = int(sys.argv[1])
if not 0 <= index < len(EVAL_GROUPS):
    raise SystemExit(f"Invalid suite index {index}")
name, conditions = EVAL_GROUPS[index]
print(name, EPISODES, SEED_BASE, *conditions)
PY
)
read -r -a options <<< "$config"
suite=${options[0]}
episodes=${options[1]}
seed_base=${options[2]}
conditions=("${options[@]:3}")
stem="runs/ppo_rgb_nature_cnn_fixed_lr3e-4_ent0.0_n16_seed${seed}_5000000_nested_no_partial_reset"
base="results/ood_suites/l0/raw/seed${seed}_${suite}"
if [[ ! -s "$base.csv" || ! -s "$base.episodes.csv" ]]; then
    bash ood.sbatch eval_ood.py "$stem/final_ckpt.pt" "${stem}_continued/final_ckpt.pt" \
        --encoder nature_cnn --dr-design nested --num-envs 1 --episodes "$episodes" \
        --eval-seed-base "$seed_base" --conditions "${conditions[@]}" \
        --output "$base.csv" --episode-output "$base.episodes.csv"
fi
flock logs/l0_ood_report.lock python report_l0_ood.py
