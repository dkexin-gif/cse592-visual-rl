#!/bin/bash
#SBATCH --job-name=ms_diag
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate maniskill
cd $HOME/cse592

# The GPU is in Exclusive_Process mode; SAPIEN's own warning says to disable ray tracing then.
export SAPIEN_DISABLE_RAY_TRACING=1
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json

echo "--- Vulkan ICD files on this node ---"
ls -l /usr/share/vulkan/icd.d /etc/vulkan/icd.d /usr/local/share/vulkan/icd.d 2>&1
echo "--- NVIDIA graphics libraries visible to the loader ---"
ldconfig -p | grep -E "libGLX_nvidia|libEGL_nvidia|libnvidia-glcore|libvulkan" || echo "(none found)"
echo "VK_ICD_FILENAMES=$VK_ICD_FILENAMES"

python diag_render.py
