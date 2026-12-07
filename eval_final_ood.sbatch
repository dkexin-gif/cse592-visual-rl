#!/bin/bash
#SBATCH --job-name=eval-final-ood
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:08:00
#SBATCH --array=0-8%1
#SBATCH --output=logs/%x-%A_%a.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

case "${1:-}" in
    cnn1) encoder=nature_cnn; seed=1 ;;
    cnn2) encoder=nature_cnn; seed=2 ;;
    cnn3) encoder=nature_cnn; seed=3 ;;
    resnet1) encoder=resnet18_frozen_spatial; seed=1 ;;
    resnet2) encoder=resnet18_frozen_spatial; seed=2 ;;
    resnet3) encoder=resnet18_frozen_spatial; seed=3 ;;
    *) printf 'Usage: sbatch --account=ACCOUNT eval_final_ood.sbatch {cnn1|cnn2|cnn3|resnet1|resnet2|resnet3}\n' >&2; exit 2 ;;
esac
group=$1
config=$(python -c '
import sys
from ood_protocol import CANONICAL, EPISODES, NEW_SCENES, SEED_BASE

group, index = sys.argv[1:]
conditions = tuple(NEW_SCENES)
if group in ("cnn3", "resnet2", "resnet3"):
    conditions = ("l0", *CANONICAL, *conditions)
if not index.isdecimal() or int(index) >= len(conditions):
    raise SystemExit(f"Expected a Slurm array index from 0 through {len(conditions) - 1}")
print(conditions[int(index)], SEED_BASE, EPISODES)
' "$group" "${SLURM_ARRAY_TASK_ID:-}")
read -r condition seed_base episodes <<< "$config"
output=results/ood_suites
checkpoints=()
for level in 1 2 3; do
    checkpoints+=("runs/ppo_rgb_${encoder}_fixed_lr3e-4_ent0.0_n16_seed${seed}_5000000_l${level}_nested_no_partial_reset_continued/final_ckpt.pt")
done

summary="$output/${group}_${condition}.csv"
episodes_csv="$output/${group}_${condition}.episodes.csv"
if [[ ! -s $summary || ! -s $episodes_csv ]]; then
    bash ood.sbatch eval_ood.py "${checkpoints[@]}" --encoder "$encoder" --dr-design nested \
        --conditions "$condition" --num-envs 1 --episodes "$episodes" --eval-seed-base "$seed_base" \
        --output "$summary" --episode-output "$episodes_csv"
fi
flock logs/final_ood_report.lock python report_ood_suites.py
