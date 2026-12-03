"""
Benchmark CPU physics + GPU (Vulkan, via PCI id) rendering with N parallel worker processes.

Each worker owns one PickCube env (ManiSkill CPU sim only supports num_envs=1).
The main process plays the role of the PPO learner: it holds a CUDA context
(torch), runs a small CNN on every batch of RGB observations, and sends actions
back. This checks two things at once:
  1. throughput (env-steps/s) as the number of workers grows
  2. whether Vulkan rendering in workers coexists with torch CUDA in the main
     process on an Exclusive_Process GPU

Usage:  python bench_cpu_render.py --workers 1 4 8 16 --steps 200
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import time

import numpy as np


def gpu_pci_device():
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


def extract(obs, obs_mode):
    if obs_mode == "rgb":
        return obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy()  # (128,128,3) uint8
    return obs[0].cpu().numpy()


def worker(conn, render, obs_mode, seed):
    patch_pci_parser()
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    env = gym.make("PickCube-v1", num_envs=1, obs_mode=obs_mode,
                   sim_backend="cpu", render_backend=render)
    obs, _ = env.reset(seed=seed)
    conn.send(("ready", env.unwrapped.single_action_space.shape, extract(obs, obs_mode).shape))
    while True:
        msg = conn.recv()
        if msg is None:
            break
        obs, rew, term, trunc, info = env.step(msg[None])
        if bool(term.any() or trunc.any()):
            obs, _ = env.reset()
        conn.send(extract(obs, obs_mode))
    env.close()


def run(n_workers, steps, render, obs_mode, use_cuda):
    import torch
    device = "cuda" if use_cuda else "cpu"
    ctx = mp.get_context("spawn")  # never fork a process that holds a CUDA context
    pipes, procs = [], []
    for i in range(n_workers):
        a, b = ctx.Pipe()
        p = ctx.Process(target=worker, args=(b, render, obs_mode, i), daemon=True)
        p.start()
        pipes.append(a)
        procs.append(p)

    infos = [c.recv() for c in pipes]
    act_shape, obs_shape = infos[0][1], infos[0][2]
    act_dim = int(np.prod(act_shape))

    # stand-in for the PPO policy: a small CNN on GPU
    if obs_mode == "rgb":
        net = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 8, 4), torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 4, 2), torch.nn.ReLU(),
            torch.nn.Flatten(), torch.nn.LazyLinear(act_dim)).to(device)
    else:
        net = torch.nn.Sequential(torch.nn.LazyLinear(256), torch.nn.ReLU(),
                                  torch.nn.Linear(256, act_dim)).to(device)

    obs_batch = None
    t0 = time.time()
    for step in range(steps):
        if obs_batch is None:
            actions = np.random.uniform(-1, 1, (n_workers, act_dim)).astype(np.float32)
        else:
            x = torch.as_tensor(np.stack(obs_batch), device=device)
            if obs_mode == "rgb":
                x = x.permute(0, 3, 1, 2).float() / 255.0
            with torch.no_grad():
                actions = torch.tanh(net(x)).cpu().numpy()
        for c, a in zip(pipes, actions):
            c.send(a)
        obs_batch = [c.recv() for c in pipes]
        if step == 9:  # skip warm-up
            t_warm = time.time()
    dt = time.time() - t_warm
    sps = (steps - 10) * n_workers / dt

    for c in pipes:
        c.send(None)
    for p in procs:
        p.join(timeout=30)
    return sps, obs_shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--obs", default="rgb", choices=["rgb", "state"])
    ap.add_argument("--render", default="auto", help="'auto' = PCI id of the job's GPU, or e.g. 'none'")
    ap.add_argument("--no-cuda", action="store_true", help="run the stand-in policy on CPU")
    args = ap.parse_args()

    render = gpu_pci_device() if args.render == "auto" else args.render
    print(f"render device: {render} | obs: {args.obs} | policy on: {'cpu' if args.no_cuda else 'cuda'}")
    print(f"SLURM_CPUS_PER_TASK = {os.environ.get('SLURM_CPUS_PER_TASK')}")
    results = []
    for n in args.workers:
        try:
            sps, shape = run(n, args.steps, render, args.obs, not args.no_cuda)
            print(f"workers={n:3d}  obs={shape}  ->  {sps:8.0f} env-steps/s", flush=True)
            results.append((n, sps))
        except Exception as e:
            print(f"workers={n:3d}  FAILED: {type(e).__name__}: {e}", flush=True)

    print("\nSUMMARY (env-steps/s; time for 1M steps)")
    for n, sps in results:
        print(f"  workers={n:3d}  {sps:8.0f}  ->  1M steps ~ {1e6 / sps / 3600:.2f} h")


if __name__ == "__main__":
    main()
