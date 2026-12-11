#!/bin/bash
#SBATCH --job-name=l0-replay
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/l0-replay-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
conda activate "$PWD/../../maniskill/maniskill"
export SAPIEN_DISABLE_RAY_TRACING=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -u replay_rgb.py "$@"
