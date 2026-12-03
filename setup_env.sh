#!/bin/bash
# One-time environment setup on Great Lakes (run on the LOGIN node).
# Usage:  bash setup_env.sh
set -e

PROJ=${PROJ:-$HOME/cse592}          # project folder (code + logs)
CONDA_DIR=$HOME/miniforge3           # conda lives in home (scratch gets purged)
ENV_NAME=maniskill

mkdir -p "$PROJ" && cd "$PROJ"

# 1. Miniforge (a lightweight conda) -- skip if already installed
if [ ! -d "$CONDA_DIR" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O mf.sh
  bash mf.sh -b -p "$CONDA_DIR"
  rm mf.sh
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

# 2. Python env
conda env list | grep -q "^$ENV_NAME " || conda create -y -n $ENV_NAME python=3.11
conda activate $ENV_NAME

# 3. Packages (same versions as teammate: ManiSkill 3.0.1, SAPIEN 3.0.3)
pip install --upgrade pip
pip install torch                                  # default Linux wheel ships with CUDA
pip install "mani_skill==3.0.1" tensorboard tyro

# 4. ManiSkill source, only for the example PPO scripts (pinned to the installed version)
if [ ! -d ManiSkill ]; then
  git clone --depth 1 --branch v3.0.1 https://github.com/haosulab/ManiSkill.git
fi

# 5. A copy of state-based ppo.py with rendering fully disabled,
#    so it never touches the GPU renderer that segfaults with GPU physics.
cp ManiSkill/examples/baselines/ppo/ppo.py ppo_state.py
sed -i 's/env_kwargs = dict(obs_mode="state", render_mode="rgb_array", sim_backend="physx_cuda")/env_kwargs = dict(obs_mode="state", render_mode="rgb_array", sim_backend="physx_cuda", render_backend="none")/' ppo_state.py
grep -q 'render_backend="none"' ppo_state.py && echo "[ok] ppo_state.py patched"

python -c "import mani_skill, sapien, torch; print('mani_skill', mani_skill.__version__, '| sapien', sapien.__version__, '| torch', torch.__version__)"
echo "Setup done. Project folder: $PROJ"
