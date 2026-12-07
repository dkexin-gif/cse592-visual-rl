# Visual Pretraining and Training Diversity for Robust RL (CSE 592)

Yuchen Liu, Kexin Dang

How does visual pretraining change the amount of training-time visual diversity needed for robust
RL-based manipulation? We train PPO on ManiSkill 3 `PickCube-v1` from 128×128 RGB + proprioception and compare:

- **Encoders:** NatureCNN trained from scratch vs. frozen ImageNet ResNet-18
- **Training randomization levels (cumulative):** L0 fixed scene → L1 random colors → L2 + random textures → L3 + random lighting
  (applied to both the cube and the table)
- **Metric:** success rate (`success_at_end`) on held-out OOD visual conditions, 100 episodes × 3 seeds

## Setup on Great Lakes

The setup below uses `~/cse592` for the repo and `~/miniforge3` for Conda.

```bash
git clone <this repo> ~/cse592
cd ~/cse592
bash setup_env.sh                 # miniforge + "maniskill" env + ManiSkill v3.0.1 source + ppo_state.py
mkdir -p logs
conda activate maniskill && pip install torchvision   # only needed for --encoder=resnet18_frozen
```

Slurm account `cse592f26_class`, partition `spgpu` (A40).

### Why the code looks the way it does (important)

The A40s run in **Exclusive_Process** compute mode, so SAPIEN cannot do GPU physics + GPU rendering.
We use **CPU physics + GPU (Vulkan) rendering, one env per worker process**:

- `SAPIEN_DISABLE_RAY_TRACING=1` is required, otherwise no Vulkan device can be created.
- The GPU is selected by PCI id (`pci:0000:xx:00.0`), read from `nvidia-smi`; ManiSkill 3.0.1's parser
  is patched at runtime (`patch_pci_parser`).
- `OMP_NUM_THREADS=1` (etc.) is required, otherwise worker processes fight over cores and throughput collapses.
- Throughput: ~550–620 env-steps/s with 8 workers → ~2.3 h per 5M-step run.

All of this is already handled in the sbatch files.

## Files

| File | Purpose |
|---|---|
| `setup_env.sh` | one-time environment setup |
| `diag_render.py`, `diag.sbatch` | checks which physics/render combinations work on a node |
| `bench_cpu_render.py`, `bench.sbatch` | multi-process CPU-physics/GPU-render throughput benchmark |
| `ppo_state.py`, `ppo_state.sbatch`, `eval_state.sbatch` | state-based PPO reference (GPU physics, no rendering) |
| `ppo_rgb_cpu.py`, `ppo_rgb.sbatch` | **visual PPO** (main training script) |
| `randomization.py` | PickCube visual randomization and held-out conditions |
| `check_randomization.py`, `eval_ood.py`, `ood.sbatch` | verify sample frames and evaluate checkpoints |

## Running visual PPO

Submit from the repository root. `ppo_rgb.sbatch` uses the Conda environment from
the setup above, the workspace environment at `../../maniskill/maniskill` if present,
or an explicit prefix set with `MANISKILL_ENV`.

```bash
# options are environment variables; see the header of ppo_rgb.sbatch
STEPS=5000000 SEED=1 sbatch --time=06:00:00 ppo_rgb.sbatch
DR_LEVEL=1 STEPS=5000000 SEED=1 sbatch --time=06:00:00 ppo_rgb.sbatch
DR_LEVEL=1 NENVS=16 PARTIAL_RESET=false STEPS=5000000 SEED=1 \
  sbatch --cpus-per-task=18 --mem=32G --time=04:00:00 ppo_rgb.sbatch
ENCODER=resnet18_frozen STEPS=5000000 SEED=1 sbatch --time=06:00:00 ppo_rgb.sbatch
ENT=0.005 STEPS=5000000 SEED=4 sbatch --time=06:00:00 ppo_rgb.sbatch                      # entropy bonus
NENVS=16 STEPS=5000000 SEED=4 sbatch --cpus-per-task=18 --mem=80G --time=06:00:00 ppo_rgb.sbatch
```

Set `DR_LEVEL` to `0` for the fixed scene, `1` for colors, `2` for colors and textures,
or `3` for colors, textures, and lighting. The default is `0`. When calling
`ppo_rgb_cpu.py` directly, pass `--dr-level=0`, `--dr-level=1`, `--dr-level=2`, or
`--dr-level=3`. The training workers resample appearance on each episode reset.
Run names for randomized training include `_l1`, `_l2`, or `_l3`.
Set `PARTIAL_RESET=false` to keep training episodes running to the time limit after
success. This passes `--no-partial-reset` and adds `_no_partial_reset` to the run name.

Set `DR_DESIGN=nested` for the nested appearance design, or pass `--dr-design=nested`
to Python. This adds `_nested` to the job's run name. `DR_DESIGN=legacy` is the
default used by the original experiments and their continuations.

In the nested design, L1 independently samples four cube colors and four tabletop
appearances. The cube hues are 0°, 90°, 180°, and 270°, with the original red
material at 0°. The tabletop options are original wood, light beige gray, neutral
gray, and dark blue gray. L2 keeps the L1 materials on 25% of resets and samples
training textures on the other resets. At L3, 25% of resets use the original
lighting, and the rest sample a light multiplier from 0.75 to 1.25.

```bash
DR_DESIGN=nested DR_LEVEL=1 NENVS=16 PARTIAL_RESET=false STEPS=5000000 SEED=1 \
  sbatch --cpus-per-task=18 --mem=32G --time=04:00:00 ppo_rgb.sbatch
```

Each run writes to `runs/<exp_name>/` (TensorBoard events, `latest_ckpt.pt`, a checkpoint every 1M steps,
`final_ckpt.pt`) and prints `FINAL EVAL (100 episodes)` at the end of `logs/ppo_rgb_<jobid>.out`.
Periodic and final evaluations use the fixed L0 scene. Final evaluation uses the same 100 seeds
(`eval_seed_base + i`), so all methods see identical initial states.

## Checking visual randomization and evaluating OOD

Create `logs/` in the repository, then submit the jobs from that directory on Great Lakes.

```bash
sbatch ood.sbatch check_randomization.py --output results/randomization_samples.png
sbatch ood.sbatch eval_ood.py "runs/<exp_name>/final_ckpt.pt" --output results/ood.csv
```

For the nested design, pass `--dr-design nested` to both commands. The checker
also renders a grid of all 16 L1 combinations. The held-out cube hues are 45°,
135°, 225°, and 315° and the held-out tabletop colors are taupe and slate gray.
Use `--conditions unseen_cube_color unseen_table_color` to test each surface
separately from the L0 reference. The default OOD suite includes the joint
`unseen_color` condition.

`eval_ood.py` accepts multiple checkpoints with the same encoder and writes one row per
checkpoint and condition. It runs 100 deterministic episodes per condition with the same
reset seeds for L0 and the four OOD conditions. Each OOD condition changes one visual
factor relative to L0. Use `--encoder resnet18_frozen` for ResNet checkpoints.

### Canonical, Diverse, and Compositional OOD

The final-checkpoint benchmark reuses the four Canonical OOD results. Diverse OOD
adds three shifts on the same 16 L1 cube/table color pairs and reuses Canonical
`unseen_color`. The matched `l1_color_reference` condition uses those colors
with original textures and light and no distractors. Compositional OOD evaluates
`comp_color_texture`, `comp_color_light`, `comp_texture_light`,
`comp_color_light_texture`, and `comp_all`. For a given seed, the last two
conditions share the initial task state and all appearance choices except distractors.

Submit from the repository root. The arrays evaluate only the three L1–L3
10M `final_ckpt.pt` files for the selected encoder and training seed. Set
`RESNET_ACCOUNT` to the Slurm account available in the checkout that holds the
ResNet weights.

```bash
mkdir -p logs
sbatch --account=si650f26_class eval_final_ood.sbatch cnn1
sbatch --account=si650f26_class eval_final_ood.sbatch cnn2
sbatch --account=si650f26_class --array=0-13%1 eval_final_ood.sbatch cnn3
sbatch --account="$RESNET_ACCOUNT" eval_final_ood.sbatch resnet1
```

Each array task writes two CSVs in `results/ood_suites/`, one summary and one
`.episodes.csv` file with the scene and outcome for each seed. Copy both sets of
ResNet CSVs into the same directory as the CNN results. The report is refreshed
as CSVs arrive. Run `python report_ood_suites.py --require-complete` after all
jobs finish to check coverage and regenerate the combined report.
The CNN seed 3 array also evaluates L0 and the four Canonical conditions, so it
uses 14 array tasks.

For a rendered smoke check, run:

```bash
sbatch --account=si650f26_class ood.sbatch check_randomization.py \
  --dr-design nested --ood-suites --output results/ood_suites/scenes.png
```

## Results so far

| Method | Steps | Success, 100 ep per seed | Return |
|---|---|---|---|
| State PPO (privileged state) | 10M | 99.3 ± 0.6% (99 / 99 / 100) | 39.7 |
| Visual PPO, NatureCNN, L0 fixed scene | 5M | 57.3 ± 49.9% (91 / 0 / 81) | 30.3 |

Seed 2 of the visual baseline gets stuck grasping and holding the cube (return ≈ 20) and never transports it;
training it to 10M steps did not help. Next: test an entropy bonus and 16 envs to make learning reliable.

## Work split

To avoid editing the same files, each person owns separate files and the two parts meet at one interface.

**Kexin — training & experiments**: owns `ppo_rgb_cpu.py`, `ppo_rgb.sbatch`, `ppo_state*`
1. Stabilize the L0 baseline (entropy bonus / 16 envs), choose final hyperparameters and step budget
2. Launch and track the experiment grid with `--dr-level`
3. Collect results into `results/*.csv`

**Yuchen — environment, randomization & evaluation**: owns `randomization.py`, `eval_ood.py`, `results/`, figures
1. `randomization.py`: the 4 training levels + the held-out OOD conditions
2. Save sample images for each level / OOD condition and check them visually
3. `eval_ood.py`: evaluate a checkpoint on every OOD condition (100 episodes each) → CSV
4. Run OOD evaluation on the existing L0 checkpoints first (baseline generalization gap); make the final plots

### Interface (agree on this before coding)

```python
# randomization.py
def make_env(env_id: str, env_kwargs: dict, level: int = 0, ood: str | None = None,
             *, design: str = "legacy") -> gym.Env:
    """Return a single (num_envs=1, CPU sim) ManiSkill env.
    level: 0..3 training randomization level (cumulative).
    ood:   None, or one of "unseen_color", "unseen_texture", "extreme_light", "distractors".
    design: "legacy" or "nested".
    Randomization is resampled at every reset. OOD values must never overlap the training ranges."""
```

`ppo_rgb_cpu.py` passes the requested level to `make_env(...)` in each training worker.

## Git workflow

- Work on your own branch (`kexin/...`, `yuchen/...`), open a pull request into `main`.
- Never commit `runs/`, `logs/` or checkpoints (see `.gitignore`). Share results as small CSVs in `results/`.
