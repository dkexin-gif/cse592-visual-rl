#!/bin/bash
#SBATCH --job-name=visual-ood
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

case "${1:-}" in
    check_randomization.py|eval_ood.py) ;;
    *) echo "Usage: sbatch ood.sbatch {check_randomization.py|eval_ood.py} [args...]" >&2; exit 2 ;;
esac

if [ -d "${MANISKILL_ENV:-$PWD/../../maniskill/maniskill}" ]; then
    source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
    conda activate "${MANISKILL_ENV:-$PWD/../../maniskill/maniskill}"
else
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate maniskill
fi
export SAPIEN_DISABLE_RAY_TRACING=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -u "$@"
