#!/bin/bash
#SBATCH --job-name=eval_state
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate maniskill
cd $HOME/cse592
export SAPIEN_DISABLE_RAY_TRACING=1

# Evaluate the final checkpoint of each seed on 100 episodes
# (100 parallel eval envs x 50 steps = exactly one 50-step episode per env).
for SEED in 1 2 3; do
  echo "===== seed $SEED ====="
  python ppo_state.py --env_id=PickCube-v1 --evaluate \
    --checkpoint=runs/ppo_state_PickCube_seed${SEED}/final_ckpt.pt \
    --num_eval_envs=100 --no-capture-video --seed=$SEED \
    --exp-name=eval_state_seed${SEED} 2>&1 | grep -E "Evaluated|eval_success|eval_return"
done
