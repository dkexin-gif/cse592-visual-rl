#!/bin/bash
# OOD suites for the fixed-scene (L0) ResNet runs at 5M and 10M: the same three suite groups,
# episodes and evaluation seeds as Yuchen's results/ood_suites/l0/eval_finals.sbatch for the CNN.
# Array index = suite (0 canonical, 1 diverse, 2 compositional); argument = training seed.
#   sbatch --account=cse592f26_class eval_l0_resnet.sbatch 1
#   sbatch --account=si650f26_class  eval_l0_resnet.sbatch 2
#   sbatch --account=si568w26_class  eval_l0_resnet.sbatch 3
#SBATCH --job-name=resnet-l0-ood
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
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

name, conditions = EVAL_GROUPS[int(sys.argv[1])]
print(name, EPISODES, SEED_BASE, *conditions)
PY
)
read -r -a options <<< "$config"
suite=${options[0]}; episodes=${options[1]}; seed_base=${options[2]}
conditions=("${options[@]:3}")

stem="runs/ppo_rgb_resnet18_frozen_spatial_fixed_lr3e-4_ent0.0_n16_seed${seed}_5000000_nested_no_partial_reset"
for c in "$stem/final_ckpt.pt" "${stem}_continued/final_ckpt.pt"; do
    [[ -f $c ]] || { echo "missing checkpoint: $c" >&2; exit 1; }
done
mkdir -p results/ood_suites/l0_resnet/raw logs
base="results/ood_suites/l0_resnet/raw/seed${seed}_${suite}"
if [[ ! -s "$base.csv" || ! -s "$base.episodes.csv" ]]; then
    bash ood.sbatch eval_ood.py "$stem/final_ckpt.pt" "${stem}_continued/final_ckpt.pt" \
        --encoder resnet18_frozen_spatial --dr-design nested --num-envs 1 --episodes "$episodes" \
        --eval-seed-base "$seed_base" --conditions "${conditions[@]}" \
        --output "$base.csv" --episode-output "$base.episodes.csv"
fi
