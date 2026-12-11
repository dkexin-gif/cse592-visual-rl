#!/bin/bash
# Learning curve for ONE run: evaluate its 10 saved checkpoints (5 before and 5 after the 5M
# resume) on the run's own training level, 100 deterministic episodes each, same settings as
# the existing CNN/ResNet curves.
#
#   sbatch --account=ACCOUNT eval_curves.sbatch ENCODER SEED LEVEL
#   e.g. sbatch --account=cse592f26_class eval_curves.sbatch resnet18_frozen_spatial 1 0
#        sbatch --account=cse592f26_class eval_curves.sbatch nature_cnn 1 0
#SBATCH --job-name=learning-curve
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
encoder=${1:?encoder}; seed=${2:?seed}; level=${3:?level}
if [[ $level == 0 ]]; then tag="_nested_no_partial_reset"; else tag="_l${level}_nested_no_partial_reset"; fi
stem=runs/ppo_rgb_${encoder}_fixed_lr3e-4_ent0.0_n16_seed${seed}_5000000${tag}
output=results/learning_curves/raw_${encoder}/seed${seed}_l${level}.csv
mkdir -p "$(dirname "$output")" logs

checkpoints=()
for dir in "$stem" "${stem}_continued"; do
    for step in 1024000 2048000 3072000 4096000; do
        checkpoints+=("$dir/ckpt_step${step}.pt")
    done
    checkpoints+=("$dir/final_ckpt.pt")
done
for c in "${checkpoints[@]}"; do
    [[ -f $c ]] || { echo "missing checkpoint: $c" >&2; exit 1; }
done

if [[ ! -s $output ]]; then
    bash ood.sbatch eval_ood.py "${checkpoints[@]}" --encoder "$encoder" \
        --dr-design nested --num-envs 1 --episodes 100 --eval-seed-base 1000000 \
        --conditions "l${level}" --output "$output"
fi
flock logs/learning_curves.lock python plot_learning_curves_3seeds.py
