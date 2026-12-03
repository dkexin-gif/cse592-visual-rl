#!/bin/bash
#SBATCH --job-name=ms_bench
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate maniskill
cd $HOME/cse592

export SAPIEN_DISABLE_RAY_TRACING=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json

# One CPU thread per process: with N workers each spawning many torch/BLAS threads,
# 8 cores get oversubscribed and throughput collapses.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python bench_cpu_render.py --workers 1 2 4 8 --steps 200
