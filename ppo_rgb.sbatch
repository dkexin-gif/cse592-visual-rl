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
#   DR_LEVEL=1 STEPS=5000000 SEED=1 sbatch --time=06:00:00 ppo_rgb.sbatch  (random colors)
#   DR_LEVEL=1 NENVS=16 PARTIAL_RESET=false STEPS=5000000 sbatch --cpus-per-task=18 --mem=32G --time=04:00:00 ppo_rgb.sbatch
#   ENCODER=resnet18_frozen STEPS=500000 sbatch ppo_rgb.sbatch
#   CKPT=runs/<run>/final_ckpt.pt ... sbatch ppo_rgb.sbatch             (continue from weights)
#   ENT=0.005 STEPS=5000000 SEED=4 sbatch --time=06:00:00 ppo_rgb.sbatch   (entropy bonus)
#   NENVS=16 STEPS=5000000 SEED=4 sbatch --cpus-per-task=18 --mem=80G --time=06:00:00 ppo_rgb.sbatch

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
env_prefix=${MANISKILL_ENV:-$PWD/../../maniskill/maniskill}
if [ -d "$env_prefix" ]; then
    source /sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh
    conda activate "$env_prefix"
else
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate maniskill
fi

export SAPIEN_DISABLE_RAY_TRACING=1                  # Exclusive_Process GPUs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one thread per process

ENCODER=${ENCODER:-nature_cnn}
SEED=${SEED:-1}
STEPS=${STEPS:-500000}
LR=${LR:-3e-4}
ENT=${ENT:-0.0}         # entropy bonus coefficient (exploration)
NENVS=${NENVS:-8}       # training worker processes; batch = NENVS * 256
DR_LEVEL=${DR_LEVEL:-0} # 0 fixed, 1 colors, 2 + textures, 3 + lighting
DR_DESIGN=${DR_DESIGN:-legacy} # nested preserves lower-level appearances
PARTIAL_RESET=${PARTIAL_RESET:-true} # false lets training episodes continue after success
CKPT=${CKPT:-}          # optional: continue training from these weights (optimizer restarts)
EXTRA=()
TAG=""
if [ "$DR_LEVEL" != 0 ]; then TAG="_l${DR_LEVEL}"; fi
if [ "$DR_DESIGN" != legacy ]; then TAG="${TAG}_${DR_DESIGN}"; fi
case "$PARTIAL_RESET" in
    true) ;;
    false)
        EXTRA+=(--no-partial-reset)
        TAG="${TAG}_no_partial_reset"
        ;;
    *) printf 'PARTIAL_RESET must be true or false.\n' >&2; exit 2 ;;
esac
if [ -n "$CKPT" ]; then
    EXTRA+=("--checkpoint=$CKPT")
    TAG="${TAG}_continued"
fi

printf 'Training: L%s, seed %s, %s environments, partial_reset=%s\n' "$DR_LEVEL" "$SEED" "$NENVS" "$PARTIAL_RESET"
exec python -u ppo_rgb_cpu.py "${EXTRA[@]}" \
  --encoder="$ENCODER" --seed="$SEED" --total-timesteps="$STEPS" --learning-rate="$LR" --ent-coef="$ENT" \
  --num-envs="$NENVS" --dr-level="$DR_LEVEL" --dr-design="$DR_DESIGN" \
  --num-steps=256 --num-minibatches=8 --update-epochs=4 \
  --num-eval-envs=8 --eval-freq=25 --num-eval-episodes=16 --num-final-eval-episodes=100 \
  --exp-name="ppo_rgb_${ENCODER}_fixed_lr${LR}_ent${ENT}_n${NENVS}_seed${SEED}_${STEPS}${TAG}"
