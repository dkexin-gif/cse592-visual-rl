#!/bin/bash
#SBATCH --job-name=ppo_rgb
#SBATCH --account=cse592f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out

# Visual PPO, CPU physics + GPU rendering, one env per worker process.
# Override at submit time, e.g.:
#   STEPS=500000 sbatch ppo_rgb.sbatch                                  (pilot, default)
#   STEPS=5000000 SEED=1 sbatch --time=06:00:00 ppo_rgb.sbatch          (full run)
#   ENCODER=resnet18_frozen STEPS=500000 sbatch ppo_rgb.sbatch
#   CKPT=runs/<run>/final_ckpt.pt ... sbatch ppo_rgb.sbatch             (continue from weights)
#   ENT=0.005 STEPS=5000000 SEED=4 sbatch --time=06:00:00 ppo_rgb.sbatch   (entropy bonus)
#   NENVS=16 STEPS=5000000 SEED=4 sbatch --cpus-per-task=18 --mem=80G --time=06:00:00 ppo_rgb.sbatch

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate maniskill
cd $HOME/cse592

export SAPIEN_DISABLE_RAY_TRACING=1                  # Exclusive_Process GPUs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per process

ENCODER=${ENCODER:-nature_cnn}
SEED=${SEED:-1}
STEPS=${STEPS:-500000}
LR=${LR:-3e-4}
ENT=${ENT:-0.0}         # entropy bonus coefficient (exploration)
NENVS=${NENVS:-8}       # training worker processes; batch = NENVS * 256
CKPT=${CKPT:-}          # optional: continue training from these weights (optimizer restarts)
EXTRA=""
TAG=""
if [ -n "$CKPT" ]; then EXTRA="--checkpoint=$CKPT"; TAG="_continued"; fi

python ppo_rgb_cpu.py $EXTRA \
  --encoder=$ENCODER --seed=$SEED --total-timesteps=$STEPS --learning-rate=$LR --ent-coef=$ENT \
  --num-envs=$NENVS --num-steps=256 --num-minibatches=8 --update-epochs=4 \
  --num-eval-envs=8 --eval-freq=25 --num-eval-episodes=16 --num-final-eval-episodes=100 \
  --exp-name=ppo_rgb_${ENCODER}_fixed_lr${LR}_ent${ENT}_n${NENVS}_seed${SEED}_${STEPS}${TAG}
