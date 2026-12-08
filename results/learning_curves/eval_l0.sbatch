#!/bin/bash
#SBATCH --job-name=cnn-l0-learning-curve
#SBATCH --partition=spgpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
seed=${1:?Pass the training seed}
case "$seed" in 1|2|3) ;; *) exit 2 ;; esac
output=results/learning_curves/raw/seed${seed}_l0.csv

mapfile -t checkpoints < <(python - "$seed" <<'PY'
import sys
from results.nested_cnn_seed1_seed2.make_report import checkpoint_paths

for _, _, checkpoint in checkpoint_paths(0, int(sys.argv[1])):
    print(checkpoint)
PY
)
test "${#checkpoints[@]}" -eq 10
if [[ ! -s "$output" ]]; then
    bash ood.sbatch eval_ood.py "${checkpoints[@]}" --encoder nature_cnn \
        --dr-design nested --num-envs 1 --episodes 100 --eval-seed-base 1000000 \
        --conditions l0 --output "$output"
fi
flock logs/cnn_learning_curves.lock python plot_learning_curves.py
