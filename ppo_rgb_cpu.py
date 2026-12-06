"""
Visual PPO for ManiSkill PickCube on Great Lakes:
CPU physics + GPU (Vulkan) rendering, one env per worker process.

Why this file exists: on Great Lakes the A40s run in Exclusive_Process mode, so
SAPIEN cannot combine GPU physics with GPU rendering. Instead, each worker
process runs one CPU-simulated env and renders it on the GPU through Vulkan
(selected by PCI id). The main process runs PPO on the GPU with torch.

The PPO algorithm, network sizes and hyperparameter names follow ManiSkill's
examples/baselines/ppo/ppo_rgb.py (v3.0.1). Differences:
  * environments: ProcVecEnv (multiprocess CPU sim) instead of ManiSkillVectorEnv (GPU sim)
  * encoder is selectable: --encoder nature_cnn (from scratch) | resnet18_frozen (ImageNet)
  * evaluation uses a fixed list of seeds, so every method is tested on the same
    initial configurations; a 100-episode evaluation runs at the end of training

Required env vars (set in the sbatch file):
  SAPIEN_DISABLE_RAY_TRACING=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1
"""
import multiprocessing as mp
import os
import random
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter


@dataclass
class Args:
    exp_name: Optional[str] = None
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    save_model: bool = True
    ckpt_keep_every: int = 1_000_000
    """keep a permanent checkpoint every this many env steps (0 = only latest + final)"""
    evaluate: bool = False
    """only run the final evaluation with --checkpoint"""
    checkpoint: Optional[str] = None

    # environment
    env_id: str = "PickCube-v1"
    control_mode: Optional[str] = "pd_joint_delta_pos"
    include_state: bool = True
    """append proprioception (agent state) to the image; keep True for the proposal setup"""
    dr_level: Literal[0, 1, 2, 3] = 0
    """training visual randomization: 0 fixed, 1 colors, 2 + textures, 3 + lighting"""
    dr_design: Literal["legacy", "nested"] = "legacy"
    """nested uses a wider color palette and samples the lower-level appearances"""
    render_device: str = "auto"
    """'auto' = PCI id of this job's GPU from nvidia-smi"""

    # encoder
    encoder: str = "nature_cnn"
    """nature_cnn (trained from scratch) | resnet18_frozen (ImageNet-pretrained, frozen)"""

    # PPO (names follow ppo_rgb.py; defaults retuned for a handful of CPU envs)
    total_timesteps: int = 10_000_000
    learning_rate: float = 3e-4
    num_envs: int = 8
    """number of training worker processes (one env each)"""
    num_steps: int = 256
    """steps per env per rollout -> batch_size = num_envs * num_steps"""
    partial_reset: bool = True
    anneal_lr: bool = False
    gamma: float = 0.8
    gae_lambda: float = 0.9
    num_minibatches: int = 8
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = False
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.2
    reward_scale: float = 1.0

    # evaluation
    num_eval_envs: int = 8
    """number of evaluation worker processes"""
    eval_freq: int = 50
    """evaluate every this many iterations"""
    num_eval_episodes: int = 16
    """episodes per evaluation during training"""
    num_final_eval_episodes: int = 100
    """episodes for the final evaluation (proposal metric)"""
    eval_seed_base: int = 1_000_000
    """evaluation episode i always uses seed eval_seed_base + i"""

    # filled at runtime
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


# =============================================================== rendering setup
def gpu_pci_device():
    """nvidia-smi '00000000:1E:00.0' -> SAPIEN 'pci:0000:1e:00.0' (this job's GPU)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0]
    dom, bus, devfn = out.split(":")
    return f"pci:{dom[-4:]}:{bus}:{devfn}".lower()


def patch_pci_parser():
    """ManiSkill 3.0.1 splits 'pci:0000:1e:00.0' on every ':'; keep pci strings whole."""
    import mani_skill.envs.utils.system.backend as B
    orig = B.parse_backend_device_id

    def patched(backend):
        if isinstance(backend, str) and backend.startswith("pci:"):
            return backend, None
        return orig(backend)

    B.parse_backend_device_id = patched


# =============================================================== worker process
def _to_np(obs):
    """Flattened ManiSkill obs (batch dim 1, torch) -> dict of numpy arrays without batch dim."""
    return {k: v[0].cpu().numpy() for k, v in obs.items()}


def worker_main(conn, env_id, env_kwargs, include_state, dr_level=0, dr_design="legacy", ood=None):
    torch.set_num_threads(1)
    patch_pci_parser()
    import mani_skill.envs  # noqa: F401  (registers envs)
    from mani_skill.utils import gym_utils
    from mani_skill.utils.wrappers.flatten import (FlattenActionSpaceWrapper,
                                                   FlattenRGBDObservationWrapper)
    from randomization import make_env

    env = make_env(env_id, env_kwargs, level=dr_level, design=dr_design, ood=ood)
    max_steps = gym_utils.find_max_episode_steps_value(env)
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=include_state)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    act_space = env.unwrapped.single_action_space

    obs, _ = env.reset()
    o = _to_np(obs)
    conn.send(("ready", {k: (v.shape, v.dtype) for k, v in o.items()}, act_space, max_steps))

    ep_ret, ep_len, ep_succ_once = 0.0, 0, False
    while True:
        msg = conn.recv()
        cmd = msg[0]
        if cmd == "reset":
            seed = msg[1]
            obs, _ = env.reset(seed=seed) if seed is not None else env.reset()
            ep_ret, ep_len, ep_succ_once = 0.0, 0, False
            conn.send(_to_np(obs))
        elif cmd == "step":
            action, ignore_terminations = msg[1], msg[2]
            obs, rew, term, trunc, info = env.step(action)
            rew = float(rew.reshape(-1)[0])
            succ = bool(info["success"].reshape(-1)[0]) if "success" in info else False
            term = bool(term.reshape(-1)[0]) and not ignore_terminations
            ep_ret += rew
            ep_len += 1
            ep_succ_once = ep_succ_once or succ
            trunc = bool(trunc.reshape(-1)[0]) or ep_len >= max_steps
            done = term or trunc
            final_obs, metrics = None, None
            o = _to_np(obs)
            if done:
                final_obs = o
                metrics = dict(return_=ep_ret, episode_len=ep_len, reward=ep_ret / ep_len,
                               success_once=float(ep_succ_once), success_at_end=float(succ))
                obs, _ = env.reset()
                o = _to_np(obs)
                ep_ret, ep_len, ep_succ_once = 0.0, 0, False
            conn.send((o, rew, term, trunc, final_obs, metrics))
        elif cmd == "close":
            env.close()
            conn.close()
            break


# =============================================================== vector env
class ProcVecEnv:
    """N worker processes, each with one CPU-sim env. Mimics the parts of
    ManiSkillVectorEnv that the PPO loop uses. All returned tensors live on `device`."""

    def __init__(self, n, env_id, env_kwargs, include_state, device, ignore_terminations, dr_level=0,
                 dr_design="legacy", ood=None):
        self.n, self.device, self.ignore_terminations = n, device, ignore_terminations
        ctx = mp.get_context("spawn")  # never fork a process holding a CUDA context
        self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker_main,
                            args=(b, env_id, env_kwargs, include_state, dr_level, dr_design, ood), daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        infos = [c.recv() for c in self.conns]
        _, obs_spec, act_space, self.max_episode_steps = infos[0]
        spaces = {}
        for k, (shape, dtype) in obs_spec.items():
            if dtype == np.uint8:
                spaces[k] = gym.spaces.Box(0, 255, shape, np.uint8)
            else:
                spaces[k] = gym.spaces.Box(-np.inf, np.inf, shape, np.float32)
        self.single_observation_space = gym.spaces.Dict(spaces)
        self.single_action_space = gym.spaces.Box(act_space.low, act_space.high,
                                                  act_space.shape, np.float32)

    def _stack(self, list_of_dicts):
        return {k: torch.from_numpy(np.stack([d[k] for d in list_of_dicts])).to(self.device)
                for k in list_of_dicts[0]}

    def reset(self, seeds=None):
        """seeds: None (continue each env's RNG) or a list of n ints."""
        for i, c in enumerate(self.conns):
            c.send(("reset", None if seeds is None else int(seeds[i])))
        return self._stack([c.recv() for c in self.conns]), {}

    def step(self, actions):
        acts = actions.detach().cpu().numpy().astype(np.float32)
        for c, a in zip(self.conns, acts):
            c.send(("step", a, self.ignore_terminations))
        res = [c.recv() for c in self.conns]
        obs = self._stack([r[0] for r in res])
        rew = torch.tensor([r[1] for r in res], device=self.device, dtype=torch.float32)
        term = torch.tensor([r[2] for r in res], device=self.device)
        trunc = torch.tensor([r[3] for r in res], device=self.device)
        infos = {}
        done_mask = [r[4] is not None for r in res]
        if any(done_mask):
            # placeholders for envs that are not done, so shapes match ManiSkillVectorEnv
            final = [r[4] if r[4] is not None else {k: np.zeros_like(v) for k, v in res[0][0].items()}
                     for r in res]
            infos["final_observation"] = self._stack(final)
            infos["_final_info"] = torch.tensor(done_mask, device=self.device)
            keys = next(r[5] for r in res if r[5] is not None).keys()
            infos["final_info"] = {"episode": {
                k.rstrip("_"): torch.tensor([r[5][k] if r[5] else 0.0 for r in res], device=self.device)
                for k in keys}}
        return obs, rew, term, trunc, infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close",))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=30)


# =============================================================== networks
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):
    """Same image encoder as ManiSkill's ppo_rgb.py, trained from scratch."""

    def __init__(self, image_shape, feature_size=256):
        super().__init__()
        h, w, c = image_shape
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 32, 8, 4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
            nn.Flatten())
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, c, h, w)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n_flat, feature_size), nn.ReLU())
        self.out_features = feature_size

    def forward(self, rgb_uint8):
        x = rgb_uint8.float().permute(0, 3, 1, 2) / 255.0
        return self.fc(self.cnn(x))


class FrozenResNet18(nn.Module):
    """ImageNet-pretrained ResNet-18, frozen; only a linear projection on top is trained."""

    def __init__(self, image_shape, feature_size=256):
        super().__init__()
        import torchvision
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()  # 512-d global-average-pooled features
        for p in net.parameters():
            p.requires_grad_(False)
        self.backbone = net.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.fc = nn.Sequential(nn.Linear(512, feature_size), nn.ReLU())
        self.out_features = feature_size

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # keep BatchNorm statistics frozen
        return self

    def forward(self, rgb_uint8):
        x = rgb_uint8.float().permute(0, 3, 1, 2) / 255.0
        x = (x - self.mean) / self.std
        with torch.no_grad():
            z = self.backbone(x)
        return self.fc(z)


class FrozenResNet18Spatial(nn.Module):
    """ImageNet ResNet-18 up to layer3, frozen, without global pooling; trainable 1x1 conv + linear readout."""

    def __init__(self, image_shape, feature_size=256, reduced_channels=32):
        super().__init__()
        import torchvision
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        backbone = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.backbone = backbone.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        h, w, _ = image_shape
        with torch.no_grad():
            c, fh, fw = self.backbone(torch.zeros(1, 3, h, w)).shape[1:]
        self.reduce = nn.Sequential(nn.Conv2d(c, reduced_channels, 1), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(reduced_channels * fh * fw, feature_size), nn.ReLU())
        self.out_features = feature_size

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, rgb_uint8):
        x = rgb_uint8.float().permute(0, 3, 1, 2) / 255.0
        x = (x - self.mean) / self.std
        with torch.no_grad():
            z = self.backbone(x)
        return self.fc(self.reduce(z))


class FeatureNet(nn.Module):
    """Image encoder + (optional) state projection, concatenated."""

    def __init__(self, obs_space, encoder):
        super().__init__()
        img_shape = obs_space["rgb"].shape
        if encoder == "nature_cnn":
            self.image_encoder = NatureCNN(img_shape)
        elif encoder == "resnet18_frozen":
            self.image_encoder = FrozenResNet18(img_shape)
        elif encoder == "resnet18_frozen_spatial":
            self.image_encoder = FrozenResNet18Spatial(img_shape)
        else:
            raise ValueError(f"unknown encoder {encoder}")
        self.out_features = self.image_encoder.out_features
        self.state_fc = None
        if "state" in obs_space.spaces:
            self.state_fc = nn.Linear(obs_space["state"].shape[-1], 256)
            self.out_features += 256

    def forward(self, obs):
        feats = [self.image_encoder(obs["rgb"])]
        if self.state_fc is not None:
            feats.append(self.state_fc(obs["state"]))
        return torch.cat(feats, dim=1)


class Agent(nn.Module):
    def __init__(self, obs_space, act_space, encoder):
        super().__init__()
        self.feature_net = FeatureNet(obs_space, encoder)
        latent, act_dim = self.feature_net.out_features, int(np.prod(act_space.shape))
        self.critic = nn.Sequential(layer_init(nn.Linear(latent, 512)), nn.ReLU(inplace=True),
                                    layer_init(nn.Linear(512, 1)))
        self.actor_mean = nn.Sequential(layer_init(nn.Linear(latent, 512)), nn.ReLU(inplace=True),
                                        layer_init(nn.Linear(512, act_dim), std=0.01 * np.sqrt(2)))
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * -0.5)

    def get_value(self, x):
        return self.critic(self.feature_net(x))

    def get_action(self, x, deterministic=False):
        x = self.feature_net(x)
        mean = self.actor_mean(x)
        if deterministic:
            return mean
        return Normal(mean, torch.exp(self.actor_logstd.expand_as(mean))).sample()

    def get_action_and_value(self, x, action=None):
        x = self.feature_net(x)
        mean = self.actor_mean(x)
        probs = Normal(mean, torch.exp(self.actor_logstd.expand_as(mean)))
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


class DictArray:
    """Rollout storage for dict observations (same idea as ppo_rgb.py)."""

    def __init__(self, buffer_shape, space=None, device=None, data=None):
        self.buffer_shape = buffer_shape
        if data is not None:
            self.data = data
        else:
            self.data = {}
            for k, v in space.spaces.items():
                dtype = torch.uint8 if v.dtype == np.uint8 else torch.float32
                self.data[k] = torch.zeros(buffer_shape + v.shape, dtype=dtype, device=device)

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.data.items()}

    def __setitem__(self, idx, value):
        for k, v in value.items():
            self.data[k][idx] = v

    def reshape(self, shape):
        t = len(self.buffer_shape)
        new = {k: v.reshape(shape + v.shape[t:]) for k, v in self.data.items()}
        return DictArray(shape, data=new)


# =============================================================== evaluation
@torch.no_grad()
def evaluate(agent, eval_envs, num_episodes, seed_base, single_env_actions=False):
    """Deterministic policy on episodes seeded seed_base + 0 .. num_episodes-1.
    Episodes always run the full horizon; success_at_end is the proposal's success metric."""
    agent.eval()
    metrics = defaultdict(list)
    n = eval_envs.n
    for start in range(0, num_episodes, n):
        seeds = [seed_base + start + j for j in range(n)]
        obs, _ = eval_envs.reset(seeds=seeds)
        for _ in range(eval_envs.max_episode_steps):
            if single_env_actions:
                actions = torch.cat([
                    agent.get_action({key: value[i:i + 1] for key, value in obs.items()}, deterministic=True)
                    for i in range(n)
                ])
            else:
                actions = agent.get_action(obs, deterministic=True)
            obs, _, _, _, infos = eval_envs.step(actions)
            if "final_info" in infos:
                mask = infos["_final_info"]
                for k, v in infos["final_info"]["episode"].items():
                    metrics[k].append(v[mask])
    out = {k: torch.cat(v)[:num_episodes].float() for k, v in metrics.items()}
    return {k: v.mean().item() for k, v in out.items()}, len(out["success_at_end"])


# =============================================================== main
def main():
    args = tyro.cli(Args)
    if args.dr_level and args.env_id != "PickCube-v1":
        raise ValueError("visual randomization supports only PickCube-v1")
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    args.num_iterations = args.total_timesteps // args.batch_size
    dr_tag = f"__l{args.dr_level}" if args.dr_level else ""
    if args.dr_design != "legacy":
        dr_tag += f"__{args.dr_design}"
    run_name = args.exp_name or f"{args.env_id}__{args.encoder}{dr_tag}__seed{args.seed}__{int(time.time())}"
    os.makedirs(f"runs/{run_name}", exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    render = gpu_pci_device() if args.render_device == "auto" else args.render_device
    env_kwargs = dict(obs_mode="rgb", sim_backend="cpu", render_backend=render)
    if args.control_mode is not None:
        env_kwargs["control_mode"] = args.control_mode
    print(f"render device: {render} | encoder: {args.encoder} | device: {device}")
    print(f"visual randomization: training L{args.dr_level}, evaluation L0")
    print(f"randomization design: {args.dr_design}")

    eval_envs = ProcVecEnv(args.num_eval_envs, args.env_id, env_kwargs, args.include_state,
                           device, ignore_terminations=True)
    agent = None
    if args.evaluate:
        agent = Agent(eval_envs.single_observation_space, eval_envs.single_action_space,
                      args.encoder).to(device)
        agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
        m, n_ep = evaluate(agent, eval_envs, args.num_final_eval_episodes, args.eval_seed_base)
        print(f"FINAL EVAL ({n_ep} episodes): " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
        eval_envs.close()
        return

    envs = ProcVecEnv(args.num_envs, args.env_id, env_kwargs, args.include_state, device,
                      ignore_terminations=not args.partial_reset, dr_level=args.dr_level,
                      dr_design=args.dr_design)
    agent = Agent(envs.single_observation_space, envs.single_action_space, args.encoder).to(device)
    if args.checkpoint:
        agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
    optimizer = optim.Adam([p for p in agent.parameters() if p.requires_grad],
                           lr=args.learning_rate, eps=1e-5)
    n_train = sum(p.numel() for p in agent.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in agent.parameters())
    print(f"parameters: {n_train:,} trainable / {n_all:,} total")

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                    "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    obs = DictArray((args.num_steps, args.num_envs), envs.single_observation_space, device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    print("####")
    print(f"num_iterations={args.num_iterations} num_envs={args.num_envs} batch_size={args.batch_size} "
          f"minibatch_size={args.minibatch_size} update_epochs={args.update_epochs}")
    print("####")

    global_step = 0
    last_kept = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seeds=[args.seed * 10_000 + i for i in range(args.num_envs)])
    next_done = torch.zeros(args.num_envs, device=device)

    for iteration in range(1, args.num_iterations + 1):
        if iteration % args.eval_freq == 1:
            stime = time.perf_counter()
            m, n_ep = evaluate(agent, eval_envs, args.num_eval_episodes, args.eval_seed_base)
            print(f"Epoch {iteration} step={global_step} | eval ({n_ep} ep, {time.perf_counter() - stime:.0f}s): "
                  + " ".join(f"{k}={v:.3f}" for k, v in m.items()), flush=True)
            for k, v in m.items():
                writer.add_scalar(f"eval/{k}", v, global_step)
            if args.save_model:
                # overwrite one rolling checkpoint; keep a permanent copy only every ckpt_keep_every steps
                torch.save(agent.state_dict(), f"runs/{run_name}/latest_ckpt.pt")
                if args.ckpt_keep_every > 0 and global_step // args.ckpt_keep_every > last_kept:
                    last_kept = global_step // args.ckpt_keep_every
                    torch.save(agent.state_dict(), f"runs/{run_name}/ckpt_step{global_step}.pt")

        if args.anneal_lr:
            optimizer.param_groups[0]["lr"] = (1.0 - (iteration - 1.0) / args.num_iterations) * args.learning_rate

        # ---------------- rollout
        agent.eval()
        final_values = torch.zeros((args.num_steps, args.num_envs), device=device)
        t_roll = time.perf_counter()
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(action)
            next_done = torch.logical_or(terminations, truncations).float()
            rewards[step] = reward * args.reward_scale

            if "final_info" in infos:
                mask = infos["_final_info"]
                for k, v in infos["final_info"]["episode"].items():
                    writer.add_scalar(f"train/{k}", v[mask].float().mean().item(), global_step)
                fo = {k: v[mask] for k, v in infos["final_observation"].items()}
                with torch.no_grad():
                    final_values[step, torch.arange(args.num_envs, device=device)[mask]] = \
                        agent.get_value(fo).view(-1)
        t_roll = time.perf_counter() - t_roll

        # ---------------- GAE (same as ppo_rgb.py, non finite-horizon branch)
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    next_not_done, nextvalues = 1.0 - next_done, next_value
                else:
                    next_not_done, nextvalues = 1.0 - dones[t + 1], values[t + 1]
                real_next_values = next_not_done * nextvalues + final_values[t]
                delta = rewards[t] + args.gamma * real_next_values - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * next_not_done * lastgaelam
            returns = advantages + values

        b_obs = obs.reshape((-1,))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # ---------------- PPO update
        agent.train()
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        t_upd = time.perf_counter()
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb = b_inds[start:start + args.minibatch_size]
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb], b_actions[mb])
                logratio = newlogprob - b_logprobs[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())
                if args.target_kl is not None and approx_kl > args.target_kl:
                    break
                mb_adv = b_advantages[mb]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)).mean()
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max((newvalue - b_returns[mb]) ** 2, (v_clipped - b_returns[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()
                loss = pg_loss - args.ent_coef * entropy.mean() + args.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
            if args.target_kl is not None and approx_kl > args.target_kl:
                break
        t_upd = time.perf_counter() - t_upd

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        sps = int(global_step / (time.time() - start_time))
        for tag, val in [("losses/value_loss", v_loss.item()), ("losses/policy_loss", pg_loss.item()),
                         ("losses/approx_kl", approx_kl.item()), ("losses/old_approx_kl", old_approx_kl.item()),
                         ("losses/clipfrac", float(np.mean(clipfracs)) if clipfracs else 0.0),
                         ("losses/explained_variance", explained_var), ("charts/SPS", sps),
                         ("time/rollout_time", t_roll), ("time/update_time", t_upd)]:
            writer.add_scalar(tag, val, global_step)
        if iteration % 10 == 0 or iteration == 1:
            print(f"Epoch {iteration} step={global_step} SPS={sps} rollout={t_roll:.1f}s update={t_upd:.1f}s "
                  f"v_loss={v_loss.item():.4f} kl={approx_kl.item():.4f}", flush=True)

    if args.save_model:
        torch.save(agent.state_dict(), f"runs/{run_name}/final_ckpt.pt")
        print(f"model saved to runs/{run_name}/final_ckpt.pt")

    m, n_ep = evaluate(agent, eval_envs, args.num_final_eval_episodes, args.eval_seed_base)
    print(f"FINAL EVAL ({n_ep} episodes): " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
    for k, v in m.items():
        writer.add_scalar(f"final_eval/{k}", v, global_step)

    envs.close()
    eval_envs.close()
    writer.close()


if __name__ == "__main__":
    main()
