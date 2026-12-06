"""Verify paired PickCube resets and save a grid of policy camera samples."""

import argparse
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

from ood_protocol import DIVERSE, EPISODES, L1_REFERENCE, NEW_SCENES, SEED_BASE, l1_color_pair
from ppo_rgb_cpu import Args, gpu_pci_device, patch_pci_parser
from randomization import (
    COLOR_DIAGNOSTICS,
    DR_DESIGNS,
    NESTED_OOD_COLORS,
    NESTED_TRAIN_COLORS,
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


def material_appearance(material):
    texture = material.base_color_texture
    return tuple(material.base_color), Path(texture.filename).name if texture is not None else None


def appearance(base):
    materials = [
        material_appearance(material)
        for group in base._materials
        for material in group
    ]
    return materials, tuple(base.scene.ambient_light), [tuple(light.color) for light, _ in getattr(base, "_lights", ())]


def assert_repeated_frame(actual, expected, *, allow_shading_variation, context):
    if allow_shading_variation:
        # The material choices and physical state are checked separately. A
        # Vulkan texture rebind can shift the shading of a few edge pixels.
        delta = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
        assert delta.any(axis=-1).mean() <= 0.0025 and delta.mean() <= 0.125, (context, delta.mean())
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=context)


def check_nested_samples(env, level, earlier, palette_output):
    base = env.unwrapped
    appearances = []
    images = []
    palette = {}
    for seed in range(1_000_000, 1_000_128):
        obs, _ = env.reset(seed=seed)
        appearances.append(appearance(base))
        images.append(rgb(obs))
        if level == 1:
            colors = tuple(tuple(group[0].base_color) for group in base._materials)
            if colors not in palette:
                palette[colors] = images[-1]
    if level == 1:
        assert len(palette) == 16, f"expected all 16 L1 color pairs, found {len(palette)}"
        native = tuple(tuple(group[0][0]) for group in base._original_materials)
        cube_colors = [native[0], *sorted(set(cube for cube, _ in palette) - {native[0]})]
        table_colors = [native[1], *sorted(set(table for _, table in palette) - {native[1]})]
        tabletop_pixels = [palette[native[0], table][82:106, 8:30].astype(np.int16) for table in table_colors]
        for i, pixels in enumerate(tabletop_pixels):
            for other in tabletop_pixels[:i]:
                assert np.abs(pixels - other).mean() > 1, "tabletop colors did not change in the actual camera image"
        save_grid(palette_output, ("original table", "table 2", "table 3", "table 4"), {
            "original cube" if i == 0 else f"cube {i + 1}": [palette[cube, table] for table in table_colors]
            for i, cube in enumerate(cube_colors)
        })
        print(f"All 16 L1 color combinations passed. Wrote {palette_output}", flush=True)
    else:
        previous, previous_images = earlier[level - 1]
        retained = sum(a[:2] == b[:2] for a, b in zip(previous, appearances))
        assert 0 < retained < len(appearances), (level, retained)
        assert any(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean() > 1
                   for a, b in zip(previous_images, images)), (level, "no rendered effect")
        print(f"L{level} retained the lower-level materials and ambient light on {retained}/128 matched seeds", flush=True)
    earlier[level] = appearances, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-device", default="auto")
    parser.add_argument("--dr-design", choices=DR_DESIGNS, default="legacy")
    parser.add_argument("--ood-suites", action="store_true", help="Also verify diverse and compositional OOD")
    args = parser.parse_args()
    if args.ood_suites and args.dr_design != "nested":
        parser.error("--ood-suites requires --dr-design nested")
    patch_pci_parser()
    torch.set_num_threads(1)
    defaults = Args()
    render = gpu_pci_device() if args.render_device == "auto" else args.render_device
    kwargs = dict(obs_mode="rgb", control_mode=defaults.control_mode, render_backend=render)
    seeds = (1_000_000, 1_000_001, 1_000_002)

    assert set(sum(TRAIN_COLORS, ())).isdisjoint(sum(OOD_COLORS, ()))
    assert set(sum(NESTED_TRAIN_COLORS, ())).isdisjoint(sum(NESTED_OOD_COLORS, ()))
    assert set(TRAIN_TEXTURES).isdisjoint(OOD_TEXTURES)
    assert OOD_LIGHT[0][1] < TRAIN_LIGHT[0] <= TRAIN_LIGHT[1] < OOD_LIGHT[1][0]

    original = gym.make(defaults.env_id, num_envs=1, sim_backend="cpu", **kwargs)
    try:
        reference = [reset_and_step(original, seed) for seed in seeds]
    finally:
        original.close()

    cases = [(f"l{level}", level, None) for level in range(4)]
    cases += [(condition, 3, condition) for condition in OOD_CONDITIONS]
    if args.dr_design == "nested":
        cases += [(condition, 0, condition) for condition in COLOR_DIAGNOSTICS]
    if args.ood_suites:
        cases += [(condition, 0, condition) for condition in NEW_SCENES]
        counts = Counter(l1_color_pair(seed) for seed in range(SEED_BASE, SEED_BASE + EPISODES))
        assert len(counts) == 16 and set(counts.values()) == {6, 7}
    frames = {}
    suite_samples = {}
    l1_colors = {}
    nested_appearances = {}
    palette_output = args.output.with_name(f"{args.output.stem}_palette.png")
    for label, level, ood in cases:
        env = make_env(defaults.env_id, kwargs, level=level, ood=ood, design=args.dr_design)
        scene = NEW_SCENES.get(label)
        patterned_nested = args.dr_design == "nested" and (
            label in ("l2", "l3", "unseen_texture") or (scene is not None and scene.texture)
        )
        try:
            frames[label] = []
            for seed, (ref_frame, ref_state, ref_trajectory) in zip(seeds, reference):
                frame, state, trajectory = reset_and_step(env, seed)
                original_appearance = appearance(env.unwrapped) if hasattr(env.unwrapped, "_materials") else None
                torch.testing.assert_close(state, ref_state, rtol=0, atol=0)
                for observed, expected in zip(trajectory, ref_trajectory):
                    for actual, target in zip(observed, expected):
                        torch.testing.assert_close(actual, target)
                if label == "l0" or args.dr_design == "legacy" or ood is not None:
                    assert np.array_equal(frame, ref_frame) == (label == "l0"), (label, seed)
                obs, _ = env.reset(seed=seed)
                if scene:
                    base = env.unwrapped
                    sample = base.ood_sample
                    assert sample["colors"] and all(
                        color in tuple(value or "original" for value in palette)
                        for color, palette in zip(sample["colors"], base._colors)
                    )
                    assert (all(p is not None for p in sample["patterns"])) == scene.texture
                    assert (any(lo <= sample["light"] <= hi for lo, hi in OOD_LIGHT)
                            if scene.light else sample["light"] == 1.0)
                    assert len(sample["distractors"]) == (2 if scene.distractors else 0)
                    if scene.texture:
                        for color, group, originals in zip(sample["colors"], base._materials, base._original_materials):
                            for material, (_, original) in zip(group, originals):
                                texture = material.base_color_texture
                                assert texture is not None
                                assert original is None or texture.filename != original.filename
                                if color != "original":
                                    pixels = texture.download()[..., :3]
                                    expected = np.array(list(bytes.fromhex(color)))
                                    measured = pixels.mean(axis=(0, 1))
                                    np.testing.assert_allclose(measured / measured.sum(), expected / expected.sum(), atol=0.01)
                    suite_samples[label, seed] = sample
                if original_appearance is not None:
                    assert appearance(env.unwrapped) == original_appearance, (label, seed, original_appearance,
                                                                             appearance(env.unwrapped))
                torch.testing.assert_close(task_state(env.unwrapped), state, rtol=0, atol=0)
                assert_repeated_frame(rgb(obs), frame, allow_shading_variation=patterned_nested,
                                      context=f"Repeated frame for {label}, seed {seed}")
                frames[label].append(frame)
                if ood in COLOR_DIAGNOSTICS:
                    base = env.unwrapped
                    unchanged = 1 if ood == "unseen_cube_color" else 0
                    for material, (color, texture) in zip(base._materials[unchanged], base._original_materials[unchanged]):
                        expected = Path(texture.filename).name if texture is not None else None
                        assert material_appearance(material) == (tuple(color), expected)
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
                assert_repeated_frame(rgb(frame), rgb(repeated), allow_shading_variation=patterned_nested,
                                      context="Repeated L3 frame after reconfiguration")
                unseeded = []
                for _ in range(8):
                    env.reset()
                    material = env.unwrapped._materials[0][0]
                    unseeded.append(tuple(material.base_color))
                assert len(set(unseeded)) > 1, "unseeded resets reused the cube color"
            elif ood == "distractors":
                for entity in env.unwrapped._distractors:
                    assert len(entity.components) == 1
            if args.dr_design == "nested" and ood is None and level >= 1:
                check_nested_samples(env, level, nested_appearances, palette_output)
            print(f"{label}: paired seeded frames and trajectories passed", flush=True)
        finally:
            env.close()
    for more, less in (("l2", "l1"), ("l3", "l2")):
        if args.dr_design == "legacy":
            assert all(not np.array_equal(a, b) for a, b in zip(frames[more], frames[less])), (more, less)
    if args.ood_suites:
        for seed in seeds:
            reference_colors = suite_samples[L1_REFERENCE, seed]["colors"]
            expected_colors = [palette[index] or "original"
                               for palette, index in zip(NESTED_TRAIN_COLORS, l1_color_pair(seed))]
            assert reference_colors == expected_colors
            for condition in (*DIVERSE[1:], "comp_texture_light"):
                assert suite_samples[condition, seed]["colors"] == reference_colors
            triple = suite_samples["comp_color_light_texture", seed]
            all_ood = suite_samples["comp_all", seed]
            assert triple == {**all_ood, "distractors": []}
        print("Diverse palette and compositional seed matching passed", flush=True)
    save_grid(args.output, seeds, frames)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
