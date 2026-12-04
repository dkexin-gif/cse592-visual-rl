"""Verify paired PickCube resets and save a grid of policy camera samples."""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

from ppo_rgb_cpu import Args, gpu_pci_device, patch_pci_parser
from randomization import (
    OOD_COLORS,
    OOD_CONDITIONS,
    OOD_LIGHT,
    OOD_TEXTURES,
    TRAIN_COLORS,
    TRAIN_LIGHT,
    TRAIN_TEXTURES,
    make_env,
)


def rgb(observation):
    frame = observation["sensor_data"]["base_camera"]["rgb"][0]
    assert frame.shape == (128, 128, 3) and frame.dtype == torch.uint8
    return frame.cpu().numpy().copy()


def task_state(base):
    return torch.cat((base.cube.pose.raw_pose, base.goal_site.pose.raw_pose, base.agent.robot.get_qpos()), dim=1)


def reset_and_step(env, seed, options=None):
    obs, _ = env.reset(seed=seed, options=options)
    frame = rgb(obs)
    initial_state = task_state(env.unwrapped)
    action_rng = np.random.default_rng(seed)
    trajectory = []
    for _ in range(4):
        action = action_rng.uniform(-0.12, 0.12, env.unwrapped.single_action_space.shape).astype(np.float32)
        _, reward, _, _, info = env.step(action)
        trajectory.append((task_state(env.unwrapped), reward.clone(), info["success"].clone()))
    return frame, initial_state, trajectory


def save_grid(output, seeds, frames):
    width, height = 128, 150
    grid = Image.new("RGB", (width * len(seeds), height * len(frames)), "white")
    draw = ImageDraw.Draw(grid)
    for row, (case, samples) in enumerate(frames.items()):
        for col, (seed, frame) in enumerate(zip(seeds, samples)):
            x, y = col * width, row * height
            grid.paste(Image.fromarray(frame), (x, y + 22))
            draw.text((x + 4, y + 5), f"{case} / {seed}", fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output)


def appearance(base):
    materials = [
        (tuple(material.base_color), Path(material.base_color_texture.filename).name)
        for group in base._materials
        for material in group
    ]
    return materials, tuple(base.scene.ambient_light), [tuple(light.color) for light, _ in base._lights]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-device", default="auto")
    args = parser.parse_args()
    patch_pci_parser()
    torch.set_num_threads(1)
    defaults = Args()
    render = gpu_pci_device() if args.render_device == "auto" else args.render_device
    kwargs = dict(obs_mode="rgb", control_mode=defaults.control_mode, render_backend=render)
    seeds = (1_000_000, 1_000_001, 1_000_002)

    assert set(sum(TRAIN_COLORS, ())).isdisjoint(sum(OOD_COLORS, ()))
    assert set(TRAIN_TEXTURES).isdisjoint(OOD_TEXTURES)
    assert OOD_LIGHT[0][1] < TRAIN_LIGHT[0] <= TRAIN_LIGHT[1] < OOD_LIGHT[1][0]

    original = gym.make(defaults.env_id, num_envs=1, sim_backend="cpu", **kwargs)
    try:
        reference = [reset_and_step(original, seed) for seed in seeds]
    finally:
        original.close()

    cases = [(f"l{level}", level, None) for level in range(4)]
    cases += [(condition, 3, condition) for condition in OOD_CONDITIONS]
    frames = {}
    l1_colors = {}
    for label, level, ood in cases:
        env = make_env(defaults.env_id, kwargs, level=level, ood=ood)
        try:
            frames[label] = []
            for seed, (ref_frame, ref_state, ref_trajectory) in zip(seeds, reference):
                frame, state, trajectory = reset_and_step(env, seed)
                torch.testing.assert_close(state, ref_state, rtol=0, atol=0)
                for observed, expected in zip(trajectory, ref_trajectory):
                    for actual, target in zip(observed, expected):
                        torch.testing.assert_close(actual, target)
                assert np.array_equal(frame, ref_frame) == (label == "l0"), (label, seed)
                obs, _ = env.reset(seed=seed)
                np.testing.assert_array_equal(rgb(obs), frame)
                frames[label].append(frame)
                if ood is None and level >= 1:
                    colors = [tuple(material.base_color) for group in env.unwrapped._materials for material in group]
                    if level == 1:
                        l1_colors[seed] = colors
                    else:
                        assert colors == l1_colors[seed]
            if label == "l3":
                before = appearance(env.unwrapped)
                state = task_state(env.unwrapped)
                obs, _ = env.reset(seed=seeds[-1], options={"reconfigure": True})
                assert appearance(env.unwrapped) == before
                torch.testing.assert_close(task_state(env.unwrapped), state, rtol=0, atol=0)
                # Renderer state can differ across scene instances. Check the
                # same-seed RGB reproducibility again within the rebuilt scene.
                rgb(obs)
                frame, _ = env.reset(seed=seeds[-1])
                repeated, _ = env.reset(seed=seeds[-1])
                np.testing.assert_array_equal(rgb(frame), rgb(repeated))
                unseeded = []
                for _ in range(8):
                    env.reset()
                    material = env.unwrapped._materials[0][0]
                    unseeded.append(tuple(material.base_color))
                assert len(set(unseeded)) > 1, "unseeded resets reused the cube color"
            elif ood == "distractors":
                for entity in env.unwrapped._distractors:
                    assert len(entity.components) == 1
            print(f"{label}: paired seeded frames and trajectories passed", flush=True)
        finally:
            env.close()
    for more, less in (("l2", "l1"), ("l3", "l2")):
        assert all(not np.array_equal(a, b) for a, b in zip(frames[more], frames[less])), (more, less)
    save_grid(args.output, seeds, frames)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
