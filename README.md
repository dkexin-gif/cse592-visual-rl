# Visual Pretraining and Training Diversity for Robust RL-based Robotic Manipulation

**Kexin Dang and Yuchen Liu** · University of Michigan · CSE 592, Fall 2026

This project investigates whether visual pretraining reduces the need for training-time visual diversity in reinforcement learning. We train PPO policies on ManiSkill3 `PickCube-v1` using 128 × 128 RGB observations and robot proprioception, comparing a NatureCNN trained from scratch with a frozen ImageNet-pretrained ResNet-18 with a trainable spatial readout.

## 1. Code navigation

| Component | Implementation | Report section |
| --- | --- | --- |
| Visual PPO, rollout collection, GAE and clipped policy optimization | [`ppo_rgb_cpu.py`](ppo_rgb_cpu.py) | §4.1–4.2 |
| Visual encoders and actor–critic | `NatureCNN`, `FrozenResNet18Spatial`, `FeatureNet`, `Agent` in [`ppo_rgb_cpu.py`](ppo_rgb_cpu.py) | §4.1 |
| Nested training randomization and held-out visual shifts | [`randomization.py`](randomization.py): `make_env`, `_RandomizedPickCube` | §3.2–3.3 |
| Evaluation suites and matched scene sampling | [`ood_protocol.py`](ood_protocol.py): `DIVERSE`, `COMPOSITIONAL`, `NEW_SCENES`, `l1_color_pair` | §3.4 |
| Deterministic checkpoint evaluation and success metrics | [`eval_ood.py`](eval_ood.py): `evaluate_episode`, `main` | §3.1, §4.3 |
| Privileged-state PPO reference | [`ppo_state.py`](ppo_state.py), [`ppo_state.sbatch`](ppo_state.sbatch), [`eval_state.sbatch`](eval_state.sbatch) | §4.3 |
| OOD result aggregation and matched success-rate drops | [`report_ood_suites.py`](report_ood_suites.py), [`report_l0_ood.py`](report_l0_ood.py) | §5.1–5.2 |
| Checkpoint learning curves | [`plot_learning_curves.py`](plot_learning_curves.py), [`results/learning_curves/`](results/learning_curves/) | §5.3 |
| Visual verification of randomization | [`check_randomization.py`](check_randomization.py) | Figure 1 |

## 2. Experimental design

The main experiment compares two encoders across four training levels and three seeds (1–3), for 24 training runs:

- `nature_cnn`: randomly initialized, trained end to end with PPO.
- `resnet18_frozen_spatial`: frozen ImageNet ResNet-18 through stage 3, followed by a trainable 1 × 1 convolution and linear projection. The globally pooled `resnet18_frozen` option is a preliminary variant, not the final reported model.

Both final encoders produce 256-dimensional image features, concatenated with a 256-dimensional robot-state embedding and passed to separate actor and critic networks.

| Level | Nested training randomization |
| --- | --- |
| L0 | Fixed default scene |
| L1 | Cube and tabletop colors: four choices each, giving 16 combinations |
| L2 | L1 + procedural checker and stripe textures |
| L3 | L2 + lighting intensity randomization |

The final experiments use `--dr-design nested`, which retains lower-level appearances with nonzero probability. Appearance is resampled at episode reset. The exact palettes, textures and lighting ranges are defined in `randomization.py`.

Training uses 16 environments, 256 rollout steps per environment, 8 minibatches, 4 optimization epochs, learning rate 3e-4, discount 0.8, GAE lambda 0.9, PPO clipping 0.2 and no entropy bonus. Each run uses approximately 10M environment steps, split into two 5M-step stages. The second stage loads the first stage's network weights and initializes a new optimizer. Checkpoints are saved approximately every 1M steps.

## 3. Evaluation protocol and metrics

All main robustness comparisons use deterministic mean actions at the final 10M-step checkpoint. Each condition is evaluated over 100 episodes using the same reset seeds (starting at 1,000,000).

| Suite | Conditions |
| --- | --- |
| Canonical (initial diagnostic) | `unseen_color`, `unseen_texture`, `extreme_light`, `distractors` on the default scene |
| Single-shift (Diverse OOD) | `unseen_color`, `diverse_unseen_texture`, `diverse_extreme_light`, `diverse_distractors` |
| Matched reference | `l1_color_reference` (L1 colors, no additional shift) |
| Combined-shift (Compositional OOD) | `comp_color_texture`, `comp_color_light`, `comp_texture_light`, `comp_color_light_texture`, `comp_all` |

The diverse suite reuses the canonical unseen-color condition and applies the other three shifts to matched L1 color pairs. The combined suite tests multiple simultaneous visual shifts. Distractors are render-only objects and do not change collision dynamics.

- **Success rate:** `success_at_end`, the fraction of episodes successful at the final step, rather than success at any point during the episode.
- **Robustness:** mean success rate across the four single shifts or five combined shifts; matched-reference success minus shifted success is expressed in percentage points.
- **Sample efficiency:** deterministic success on the policy's own training level at successive checkpoints, measured against environment steps rather than wall-clock time.

Following the report, the NatureCNN L1 seed 3 run that never learned is excluded from robustness averages and reported separately as a training failure. All other runs are retained.

## 4. Running the experiments

The Slurm scripts target the University of Michigan Great Lakes cluster. Visual PPO uses CPU physics and GPU Vulkan rendering, with one environment per worker process. Adjust the Slurm account, environment prefix and resource limits for your installation.

```bash
bash setup_env.sh
mkdir -p logs
# Activate the maniskill environment and install torchvision if needed.
conda activate maniskill
pip install torchvision
```

Example first-stage training (repeat for levels 0–3, seeds 1–3 and both final encoders):

```bash
ENCODER=nature_cnn DR_DESIGN=nested DR_LEVEL=1 SEED=1 \
NENVS=16 PARTIAL_RESET=false STEPS=5000000 \
sbatch --cpus-per-task=18 --mem=80G --time=06:00:00 ppo_rgb.sbatch
```

For ResNet, use `ENCODER=resnet18_frozen_spatial`. To continue for the second 5M steps, submit the same configuration with `CKPT` set to the first stage's `final_ckpt.pt`. Run outputs are written under `runs/`.

Example deterministic evaluation (replace the checkpoint path and encoder as needed):

```bash
sbatch ood.sbatch eval_ood.py runs/<run>/final_ckpt.pt \
  --encoder nature_cnn --dr-design nested --episodes 100 \
  --conditions l1_color_reference unseen_color diverse_unseen_texture \
    diverse_extreme_light diverse_distractors \
  --output results/example.csv --episode-output results/example.episodes.csv
```

Use `eval_final_ood.sbatch` for the supported final-checkpoint evaluation arrays. Other seeds and conditions can be evaluated directly with `eval_ood.py`. The repository includes CSV results; model checkpoints and training logs are not tracked in Git.

## 5. Results and supporting files

- [`results/ood_suites/`](results/ood_suites/): final OOD summaries and episode-level results, including matched-reference and combined-shift conditions.
- [`results/l0_ood.csv`](results/l0_ood.csv): fixed-scene baseline OOD results.
- [`results/learning_curves/`](results/learning_curves/): checkpoint evaluation data and learning-curve outputs.
- [`results/`](results/): additional encoder-specific and preliminary experiment CSVs.

The aggregation scripts can be run from the repository root:

```bash
python report_ood_suites.py
python report_l0_ood.py
python plot_learning_curves.py
```

These scripts summarize their respective input subsets; the report presents the final cross-seed comparisons. See the final report for the complete numerical results, interpretation and limitations.

The main finding is that visual pretraining and training diversity are complementary: diversity improves robustness for both encoders, while the frozen pretrained encoder learns faster and is more robust to color and lighting shifts but less robust to texture shifts and distractors in this task.
