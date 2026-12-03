"""
Diagnose which physics/render combinations work on this node.

Each configuration runs in its own subprocess, so a segfault in one does not
kill the whole script. Run inside a GPU job:  python diag_render.py
"""
import os
import subprocess
import sys
import time

TIMEOUT = 300  # seconds per config


def gpu_pci_device():
    """Turn nvidia-smi's '00000000:1E:00.0' into SAPIEN's 'pci:0000:1e:00.0'."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
        dom, bus, devfn = out.split(":")
        return f"pci:{dom[-4:]}:{bus}:{devfn}".lower()
    except Exception as e:
        print("could not read PCI id:", e)
        return None


def patch_pci_parser():
    """ManiSkill 3.0.1 splits 'pci:0000:1e:00.0' on every ':' and crashes. Keep pci strings whole."""
    import mani_skill.envs.utils.system.backend as B

    orig = B.parse_backend_device_id

    def patched(backend):
        if isinstance(backend, str) and backend.startswith("pci:"):
            return backend, None
        return orig(backend)

    B.parse_backend_device_id = patched


# ---------------------------------------------------------------- one config
def run_one(sim, render, obs, num_envs):
    import faulthandler
    faulthandler.enable()
    patch_pci_parser()

    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  (registers envs)
    import torch

    env = gym.make("PickCube-v1", num_envs=num_envs, obs_mode=obs,
                   sim_backend=sim, render_backend=render)
    obs_, _ = env.reset(seed=0)
    if obs == "rgb":
        rgb = obs_["sensor_data"]["base_camera"]["rgb"]
        print(f"  rgb: shape={tuple(rgb.shape)} dtype={rgb.dtype} device={rgb.device} "
              f"min={int(rgb.min())} max={int(rgb.max())}")
    n = 50
    t0 = time.time()
    for _ in range(n):
        obs_, rew, term, trunc, info = env.step(env.action_space.sample())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"  {n} steps x {num_envs} envs in {dt:.2f}s  ->  ~{n * num_envs / dt:.0f} env-steps/s")
    env.close()


# ---------------------------------------------------------------- device info
def print_device_info():
    print("=" * 70)
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("SLURM_JOB_GPUS       =", os.environ.get("SLURM_JOB_GPUS"))
    print("hostname             =", os.uname().nodename)
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,compute_mode,pci.bus_id",
                    "--format=csv"])
    # SAPIEN's view BEFORE torch touches CUDA, then AFTER (the order can matter)
    code = ("import sapien; print('--- SAPIEN device summary (before torch) ---');"
            "print(sapien.render.get_device_summary());"
            "import torch; torch.zeros(1, device='cuda');"
            "print('--- SAPIEN device summary (after torch CUDA init) ---');"
            "print(sapien.render.get_device_summary());"
            "print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))")
    subprocess.run([sys.executable, "-c", code])
    print("=" * 70)


def main():
    print_device_info()
    pci = gpu_pci_device()
    print("PCI render device:", pci)

    configs = [
        # (name,                         sim,   render, obs,     num_envs)
        ("CPU physics + no render",      "cpu", "none", "state", 1),
        ("GPU physics + no render",      "gpu", "none", "state", 64),
        ("CPU physics + GPU render",     "cpu", "gpu",  "rgb",   1),
        ("CPU physics + PCI render",     "cpu", pci,    "rgb",   1),
        ("GPU physics + GPU render",     "gpu", "gpu",  "rgb",   16),
        ("GPU physics + PCI render",     "gpu", pci,    "rgb",   16),
    ]
    results = []
    for name, sim, render, obs, n in configs:
        if render is None:
            results.append((name, "SKIPPED (no PCI id)"))
            continue
        print(f"\n### {name}  (sim={sim}, render={render}, obs={obs}, num_envs={n})", flush=True)
        try:
            p = subprocess.run([sys.executable, __file__, "--one", sim, render, obs, str(n)],
                               timeout=TIMEOUT)
            code = p.returncode
            status = "OK" if code == 0 else ("SEGFAULT" if code == -11 else f"FAILED (exit {code})")
        except subprocess.TimeoutExpired:
            status = "TIMEOUT"
        results.append((name, status))

    print("\n" + "=" * 70 + "\nSUMMARY")
    for name, status in results:
        print(f"  {name:32s} {status}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        _, _, sim, render, obs, n = sys.argv
        run_one(sim, render, obs, int(n))
    else:
        main()
