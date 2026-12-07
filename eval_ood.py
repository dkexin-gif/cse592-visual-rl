"""Evaluate Visual PPO checkpoints on matched PickCube episodes."""

import argparse
import csv
import json
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from ood_protocol import NEW_SCENES


def evaluate_episode(env, agent, device, seed, horizon, *, record=None):
    obs, _ = env.reset(seed=seed)
    if record is not None:
        base = env.unwrapped
        sample = getattr(base, "ood_sample", None)
        record["appearance"] = json.dumps(sample, sort_keys=True, separators=(",", ":"))
        record["initial_state"] = json.dumps([
            value.flatten().tolist() for value in (
                base.cube.pose.raw_pose, base.goal_site.pose.raw_pose, base.agent.robot.get_qpos()
            )
        ], separators=(",", ":"))
    episode_return = 0.0
    success_once = False
    # Match the trainer's fixed-horizon evaluation, even after early success.
    for _ in range(horizon):
        action = agent.get_action({key: value.to(device) for key, value in obs.items()}, deterministic=True)
        obs, reward, _, _, info = env.step(action[0].cpu().numpy())
        episode_return += reward.item()
        success_at_end = bool(info["success"].item())
        success_once |= success_at_end
    return success_at_end, success_once, episode_return


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    from randomization import COLOR_DIAGNOSTICS, DR_DESIGNS, OOD_CONDITIONS, make_env

    training_levels = {"l0": 0, "l1": 1, "l2": 2, "l3": 3}
    default_conditions = ("l0", *OOD_CONDITIONS)
    shifted_conditions = (*OOD_CONDITIONS, *COLOR_DIAGNOSTICS, *NEW_SCENES)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode-output", type=Path, help="Write seed, scene, and outcome for each rollout")
    parser.add_argument("--encoder", choices=("nature_cnn", "resnet18_frozen", "resnet18_frozen_spatial"), default="nature_cnn")
    parser.add_argument("--conditions", nargs="+", choices=(*training_levels, *shifted_conditions),
                        default=default_conditions)
    parser.add_argument("--dr-design", choices=DR_DESIGNS, default="legacy")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=1, help="CPU simulation workers sharing one policy process")
    parser.add_argument("--eval-seed-base", type=int, default=1_000_000)
    parser.add_argument("--render-device", default="auto")
    parser.add_argument("--include-state", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not 1 <= args.num_envs <= args.episodes or args.episodes % args.num_envs:
        parser.error("--num-envs must be a positive divisor of --episodes")
    if not 0 <= args.eval_seed_base <= 2**32 - args.episodes:
        parser.error("episode seeds must be within the unsigned 32-bit range")
    if any(condition in NEW_SCENES for condition in args.conditions):
        if args.dr_design != "nested" or args.num_envs != 1:
            parser.error("the new OOD conditions require --dr-design nested --num-envs 1")
    if args.episode_output is not None:
        if args.num_envs != 1:
            parser.error("--episode-output requires --num-envs 1")
        if args.output.resolve() == args.episode_output.resolve():
            parser.error("--output and --episode-output must be different files")
    for checkpoint in args.checkpoints:
        if not checkpoint.is_file():
            parser.error(f"checkpoint not found: {checkpoint}")

    import gymnasium as gym
    import torch
    from mani_skill.utils.gym_utils import find_max_episode_steps_value
    from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, FlattenRGBDObservationWrapper

    from ppo_rgb_cpu import Agent, Args, ProcVecEnv, evaluate, gpu_pci_device, patch_pci_parser

    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    patch_pci_parser()
    defaults = Args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    render = gpu_pci_device() if args.render_device == "auto" else args.render_device
    env_kwargs = dict(obs_mode="rgb", control_mode=defaults.control_mode, render_backend=render)
    seeds = range(args.eval_seed_base, args.eval_seed_base + args.episodes)
    rows = []
    episode_rows = []
    agent = None
    for condition in args.conditions:
        ood = condition if condition in shifted_conditions else None
        level = training_levels.get(condition, 0)
        with ExitStack() as stack:
            if args.num_envs == 1:
                env = stack.enter_context(closing(make_env(
                    defaults.env_id, env_kwargs, level=level, ood=ood, design=args.dr_design
                )))
                horizon = find_max_episode_steps_value(env)
                env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=args.include_state)
                if isinstance(env.action_space, gym.spaces.Dict):
                    env = FlattenActionSpaceWrapper(env)
                base = env.unwrapped
            else:
                env = stack.enter_context(closing(ProcVecEnv(
                    args.num_envs, defaults.env_id, env_kwargs, args.include_state, device,
                    ignore_terminations=True, dr_level=level, dr_design=args.dr_design, ood=ood
                )))
                base = env
            if agent is None:
                agent = Agent(base.single_observation_space, base.single_action_space, args.encoder).to(device).eval()
            for checkpoint in args.checkpoints:
                agent.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                if args.num_envs == 1:
                    end_count = once_count = 0
                    total_return = 0.0
                    with torch.inference_mode():
                        for seed in seeds:
                            record = None
                            if args.episode_output is not None:
                                record = dict(checkpoint=str(checkpoint), encoder=args.encoder,
                                              condition=condition, dr_design=args.dr_design, seed=seed)
                            end, once, reward = evaluate_episode(env, agent, device, seed, horizon, record=record)
                            end_count += end
                            once_count += once
                            total_return += reward
                            if record is not None:
                                record.update(success_at_end=int(end), success_once=int(once), episode_return=reward)
                                episode_rows.append(record)
                    mean_return = total_return / args.episodes
                else:
                    metrics, count = evaluate(agent, env, args.episodes, args.eval_seed_base, single_env_actions=True)
                    if count != args.episodes:
                        raise RuntimeError(f"Expected {args.episodes} episodes, got {count}")
                    end_count = round(metrics["success_at_end"] * count)
                    once_count = round(metrics["success_once"] * count)
                    mean_return = metrics["return"]
                row = dict(
                    checkpoint=str(checkpoint), encoder=args.encoder, condition=condition,
                    eval_seed_base=args.eval_seed_base, episodes=args.episodes,
                    success_count=end_count, success_at_end=end_count / args.episodes,
                    success_once=once_count / args.episodes, mean_return=mean_return,
                )
                if args.dr_design != "legacy":
                    row["dr_design"] = args.dr_design
                rows.append(row)
                print(
                    f"{checkpoint.parent.name}/{checkpoint.name} {condition}: "
                    f"{row['success_count']}/{args.episodes} success_at_end, "
                    f"{once_count}/{args.episodes} success_once, "
                    f"mean return {row['mean_return']:.2f}",
                    flush=True,
                )
    if args.episode_output is not None:
        write_csv(args.episode_output, episode_rows)
    write_csv(args.output, rows)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
