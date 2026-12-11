#!/bin/bash
# Learning curves for the ResNet runs: evaluate all 10 saved checkpoints of each run
# (5 before and 5 after the 5M resume) on the run's own training level, 100 episodes each,
# with the same settings as the CNN curves.
#
# Array index -> (seed, level): 0-2 = seed 1 L1-L3, 3-5 = seed 2, 6-8 = seed 3.
#   sbatch --account=cse592f26_class --array=0-8%1 eval_resnet_curves.sbatch
# or split across accounts, e.g. --array=0-2%1 / 3-5%1 / 6-8%1.
#SBATCH --job-name=resnet-learning-curve
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --array=0-8%1
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
index=${SLURM_ARRAY_TASK_ID:?}
seed=$(( index / 3 + 1 ))
level=$(( index % 3 + 1 ))
output=results/learning_curves/resnet_raw/seed${seed}_l${level}.csv
mkdir -p results/learning_curves/resnet_raw logs

stem=runs/ppo_rgb_resnet18_frozen_spatial_fixed_lr3e-4_ent0.0_n16_seed${seed}_5000000_l${level}_nested_no_partial_reset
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
    bash ood.sbatch eval_ood.py "${checkpoints[@]}" --encoder resnet18_frozen_spatial \
        --dr-design nested --num-envs 1 --episodes 100 --eval-seed-base 1000000 \
        --conditions "l${level}" --output "$output"
fi
flock logs/resnet_learning_curves.lock python plot_learning_curves_3seeds.py
