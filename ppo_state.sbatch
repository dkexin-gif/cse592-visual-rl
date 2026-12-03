#!/bin/bash
#SBATCH --job-name=ppo_state
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate maniskill
cd $HOME/cse592

export SAPIEN_DISABLE_RAY_TRACING=1   # needed in Exclusive_Process mode (see diag results)
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.x86_64.json

SEED=${SEED:-1}

# State-based PPO on PickCube (GPU physics, rendering disabled).
# Settings follow ManiSkill's examples.sh for PickCube.
python ppo_state.py --env_id="PickCube-v1" \
  --num_envs=1024 --update_epochs=8 --num_minibatches=32 \
  --total_timesteps=10_000_000 \
  --no-capture-video \
  --seed=$SEED \
  --exp-name="ppo_state_PickCube_seed${SEED}"
