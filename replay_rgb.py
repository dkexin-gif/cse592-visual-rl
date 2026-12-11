"""Render L0 PickCube evaluation replays from Visual PPO checkpoints."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-seed-base", type=int, default=1_000_000)
    parser.add_argument("--episodes", type=int, default=1,
                        help="Consecutive evaluation seeds to try, saving the first GIF per outcome")
    parser.add_argument("--all-episodes", action="store_true",
                        help="Save a GIF for every evaluation seed")
    parser.add_argument("--render-device", default="auto")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not 0 <= args.eval_seed_base <= 2**32 - args.episodes:
        parser.error("episode seeds must be within the unsigned 32-bit range")
    for checkpoint in args.checkpoints:
        if not checkpoint.is_file():
            parser.error(f"checkpoint not found: {checkpoint}")

    import gymnasium as gym
    import mani_skill.envs  # noqa: F401 (registers envs)
    import torch
    from eval_ood import write_csv
    from mani_skill.utils.gym_utils import find_max_episode_steps_value
    from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, FlattenRGBDObservationWrapper
    from ppo_rgb_cpu import Agent, Args, gpu_pci_device, patch_pci_parser

    torch.set_num_threads(1)
    defaults = Args()
    patch_pci_parser()
    render = gpu_pci_device() if args.render_device == "auto" else args.render_device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    env = gym.make(defaults.env_id, num_envs=1, obs_mode="rgb", render_mode="rgb_array",
                   sim_backend="cpu", render_backend=render, control_mode=defaults.control_mode)
    try:
        rows = []
        horizon = find_max_episode_steps_value(env)
        env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=defaults.include_state)
        if isinstance(env.action_space, gym.spaces.Dict):
            env = FlattenActionSpaceWrapper(env)
        base = env.unwrapped
        agent = Agent(base.single_observation_space, base.single_action_space, defaults.encoder).to(device).eval()
        with torch.inference_mode():
            for checkpoint in args.checkpoints:
                agent.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                saved = set()
                for seed in range(args.eval_seed_base, args.eval_seed_base + args.episodes):
                    metrics, frames = replay_episode(env, agent, device, seed, horizon)
                    outcome = metrics["outcome"]
                    if outcome in saved and not args.all_episodes:
                        continue
                    name = f"{checkpoint.parent.name}_{checkpoint.stem}_seed{seed}_{outcome}.gif"
                    path = args.output / name
                    pending = path.with_suffix(".gif.tmp")
                    frames[0].save(pending, format="GIF", save_all=True,
                                   append_images=frames[1:], duration=100, loop=0)
                    pending.replace(path)
                    saved.add(outcome)
                    rows.append(dict(checkpoint=str(checkpoint), eval_seed=seed, gif=name, **metrics))
                    print(path, flush=True)
        write_csv(args.output / "summary.csv", rows)
    finally:
        env.close()


def replay_episode(env, agent, device, seed, horizon):
    from PIL import Image, ImageDraw

    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    initial_height = base.cube.pose.p[0, 2].item()
    frames = []
    success_once = False
    grasp_steps = 0
    ever_at_goal = False
    min_distance = float("inf")
    max_rise = 0.0
    for step in range(horizon + 1):
        if step:
            action = agent.get_action({key: value.to(device) for key, value in obs.items()}, deterministic=True)
            obs, _, _, _, info = env.step(action[0].cpu().numpy())

        success = bool(info["success"].item())
        grasped = bool(info["is_grasped"].item())
        static = bool(info["is_robot_static"].item())
        at_goal = bool(info["is_obj_placed"].item())
        height = 100 * (base.cube.pose.p[0, 2].item() - initial_height)
        distance = 100 * (base.cube.pose.p - base.goal_site.pose.p).norm().item()
        if step:
            success_once |= success
            grasp_steps += int(grasped)
            ever_at_goal |= at_goal
            min_distance = min(min_distance, distance)
            max_rise = max(max_rise, height)
        pixels = env.render()[0].cpu().numpy()
        # The single human camera leaves its goal marker visible after rendering.
        # Restore the policy camera's visibility before continuing the episode.
        base.goal_site.hide_visual()
        image = Image.fromarray(pixels)
        frame = Image.new("RGB", (image.width, image.height + 41), "white")
        frame.paste(image, (0, 0))
        draw = ImageDraw.Draw(frame)
        draw.text((8, image.height + 4),
                  f"Seed {seed}  Step {step}/{horizon}  Grasp {int(grasped)}  Static {int(static)}  Success {int(success)}",
                  fill="black")
        draw.text((8, image.height + 21), f"Cube rise {height:.1f} cm   Goal distance {distance:.1f} cm", fill="black")
        frames.append(frame)

    outcome = "success_at_end" if success else "success_then_lost" if success_once else "never_success"
    metrics = dict(outcome=outcome, grasp_steps=grasp_steps, grasped_at_end=int(grasped),
                   max_cube_rise_cm=round(max_rise, 3), min_goal_distance_cm=round(min_distance, 3),
                   goal_distance_at_end_cm=round(distance, 3), ever_at_goal=int(ever_at_goal),
                   at_goal_at_end=int(at_goal), static_at_end=int(static))
    return metrics, frames


if __name__ == "__main__":
    main()
