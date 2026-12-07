#!/bin/bash
#SBATCH --job-name=cnn-learning-curve
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --array=1-3%1
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
level=${SLURM_ARRAY_TASK_ID:?}
output=results/learning_curves/raw/seed3_l${level}.csv

mapfile -t checkpoints < <(python - "$level" <<'PY'
import sys
from results.nested_cnn_seed1_seed2.make_report import checkpoint_paths

for _, _, checkpoint in checkpoint_paths(int(sys.argv[1]), 3):
    print(checkpoint)
PY
)
test "${#checkpoints[@]}" -eq 10
if [[ ! -s "$output" ]]; then
    bash ood.sbatch eval_ood.py "${checkpoints[@]}" --encoder nature_cnn \
        --dr-design nested --num-envs 1 --episodes 100 --eval-seed-base 1000000 \
        --conditions "l$level" --output "$output"
fi
flock logs/cnn_learning_curves.lock python plot_learning_curves.py
