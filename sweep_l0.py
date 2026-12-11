"""Plan, submit, or summarize the L0 Visual PPO hyperparameter sweep."""

import argparse
import csv
import json
import math
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp


REPO = Path(__file__).resolve().parent
SWEEP_ROOT = REPO / "runs" / "sweeps"
ENV_PREFIX = REPO.parents[1] / "maniskill" / "maniskill"
CONDA_PROFILE = Path("/sw/pkgs/arc/python3.10-anaconda/2023.03/etc/profile.d/conda.sh")
ACCOUNT = "cse592f26_class"
PARTITION = "spgpu"
STAGES = {"pilot": (1_048_576, "01:30:00"), "validate": (4_997_120, "04:00:00")}
RESOURCES = {8: (10, "48G"), 16: (18, "80G")}
FIXED_ARGS = {
    "encoder": "nature_cnn",
    "env-id": "PickCube-v1",
    "learning-rate": 3e-4,
    "gae-lambda": 0.9,
    "num-steps": 256,
    "num-minibatches": 8,
    "update-epochs": 4,
    "num-eval-envs": 8,
    "eval-freq": 25,
    "num-eval-episodes": 16,
    "num-final-eval-episodes": 100,
    "eval-seed-base": 1_000_000,
}
BASELINE = (0.0, 8, 0.8)
FINISHED = "SWEEP TRAINING COMPLETE"
FINAL_EVAL = re.compile(r"FINAL EVAL \((\d+) episodes\): (.*)")


@dataclass(frozen=True)
class Trial:
    num_envs: int
    task: int
    ent_coef: float
    gamma: float
    seed: int = 2

    def name(self, stage):
        config = f"n{self.num_envs}_ent{self.ent_coef:g}_gamma{self.gamma:g}"
        return f"{config}_seed{self.seed}" if stage == "validate" else config


def grid(stage):
    if stage == "validate":
        return [
            Trial(num_envs, task, ent_coef=0.0, gamma=0.8, seed=seed)
            for num_envs in RESOURCES
            for task, seed in enumerate((2, 1, 3))
        ]
    return [
        Trial(num_envs, task, ent_coef, gamma)
        for num_envs in RESOURCES
        for task, (ent_coef, gamma) in enumerate(product((0.0, 0.005), (0.8, 0.95)))
    ]


def show_plan(env_prefix, stage):
    steps, wall_time = STAGES[stage]
    trials = grid(stage)
    print(f"Repository: {REPO}")
    print(f"Conda prefix: {env_prefix}")
    print(f"Slurm: {ACCOUNT} / {PARTITION}, one GPU per task, {wall_time} wall time")
    print("Concurrency: one task per array, up to two tasks across both arrays")
    print(f"{stage.capitalize()}: {len(trials)} trials, {steps:,} steps per trial")
    print("Trial                          Seed CPUs  Memory")
    for trial in trials:
        cpus, memory = RESOURCES[trial.num_envs]
        print(f"{trial.name(stage):<30} {trial.seed:>4} {cpus:>4}  {memory}")


def batch_script(sweep_id, env_prefix, trials, stage):
    lines = [
        "#!/bin/bash",
        "set -eo pipefail",
        f"source {shlex.quote(str(CONDA_PROFILE))}",
        f"conda activate {shlex.quote(str(env_prefix))}",
        "export SAPIEN_DISABLE_RAY_TRACING=1",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        'case "$SLURM_ARRAY_TASK_ID" in',
    ]
    for trial in trials:
        options = {
            **FIXED_ARGS,
            "total-timesteps": STAGES[stage][0],
            "seed": trial.seed,
            "num-envs": trial.num_envs,
            "ent-coef": trial.ent_coef,
            "gamma": trial.gamma,
            "exp-name": f"sweeps/{sweep_id}/{trial.name(stage)}",
        }
        command = [str(env_prefix / "bin" / "python"), "-u", "ppo_rgb_cpu.py"]
        command.extend(f"--{key}={value}" for key, value in options.items())
        lines.append(f"  {trial.task}) {shlex.join(command)} ;;")
    lines.extend([
        '  *) echo "Unexpected task ID: $SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;',
        "esac",
        f"echo {shlex.quote(FINISHED)}",
    ])
    return "\n".join(lines) + "\n"


def write_manifest(sweep_dir, manifest):
    pending = sweep_dir / "manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    pending.replace(sweep_dir / "manifest.json")


def submit(env_prefix, stage):
    if not (env_prefix / "bin" / "python").is_file():
        raise ValueError(f"Python not found in Conda prefix {env_prefix}")
    if not CONDA_PROFILE.is_file():
        raise ValueError(f"Conda shell profile not found at {CONDA_PROFILE}")

    steps, wall_time = STAGES[stage]
    trials = grid(stage)
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    sweep_dir = Path(mkdtemp(prefix=f"{timestamp}-", dir=SWEEP_ROOT))
    manifest = {
        "stage": stage,
        "fixed_args": {**FIXED_ARGS, "total-timesteps": steps},
        "env_prefix": str(env_prefix),
        "trials": [asdict(trial) for trial in trials],
        "array_jobs": {},
    }
    write_manifest(sweep_dir, manifest)
    print(f"Sweep ID: {sweep_dir.name}", flush=True)

    for num_envs, (cpus, memory) in RESOURCES.items():
        group = [trial for trial in trials if trial.num_envs == num_envs]
        command = [
            "sbatch", "--parsable", f"--account={ACCOUNT}", f"--partition={PARTITION}",
            "--gpus=1", f"--cpus-per-task={cpus}", f"--mem={memory}",
            f"--time={wall_time}", f"--array=0-{len(group) - 1}%1",
            f"--chdir={REPO}", f"--job-name=l0-sweep-n{num_envs}",
            f"--output={sweep_dir}/slurm-%A_%a.out", "--open-mode=truncate",
        ]
        script = batch_script(sweep_dir.name, env_prefix, group, stage)
        result = subprocess.run(command, input=script, text=True, stdout=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(f"sbatch failed for {num_envs} environments; see {sweep_dir}")
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isascii() or not job_id.isdecimal():
            raise RuntimeError(f"Unexpected sbatch response for {num_envs} environments: {result.stdout!r}")
        manifest["array_jobs"][str(num_envs)] = job_id
        write_manifest(sweep_dir, manifest)
        print(f"{num_envs} environments: array {job_id}", flush=True)

    print(f"Summary: python3 sweep_l0.py summary {sweep_dir.name}")


def read_evaluation(log, expected_episodes):
    if not log.is_file():
        return "waiting for log", {}
    evaluation = None
    finished = False
    with log.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith("FINAL EVAL"):
                evaluation = FINAL_EVAL.fullmatch(line)
            if line == FINISHED:
                finished = True

    if not finished:
        return "incomplete", {}
    if evaluation is None or int(evaluation[1]) != expected_episodes:
        return "invalid evaluation", {}

    fields = dict(token.split("=", 1) for token in evaluation[2].split() if "=" in token)
    try:
        success = float(fields["success_at_end"])
        once = float(fields["success_once"])
        reward = float(fields["return"])
    except (KeyError, ValueError):
        return "invalid evaluation", {}
    if not (0 <= success <= once <= 1 and math.isfinite(reward)):
        return "invalid evaluation", {}
    return "complete", {
        "episodes": expected_episodes,
        "success_at_end": success,
        "success_once": once,
        "mean_return": reward,
    }


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def paired_effects(scores):
    effects = []
    for axis, name in enumerate(("ent_coef", "num_envs", "gamma")):
        low, high = sorted({config[axis] for config in scores})
        deltas = []
        for config, score in scores.items():
            if config[axis] == low:
                counterpart = config[:axis] + (high,) + config[axis + 1:]
                deltas.append(100 * (scores[counterpart] - score))
        effects.append({
            "parameter": name, "from": low, "to": high,
            "matched_pairs": len(deltas), "mean_delta_pp": round(mean(deltas), 4),
        })
    return effects


def summarize_validation(complete, path):
    comparison = []
    for num_envs in RESOURCES:
        group = [row for row in complete if row["num_envs"] == num_envs]
        successes = [row["success_at_end"] for row in group]
        comparison.append({
            "num_envs": num_envs,
            "num_seeds": len(group),
            "mean_success_at_end": round(mean(successes), 4),
            "worst_success_at_end": min(successes),
            "mean_delta_vs_baseline_pp": round(mean(row["delta_vs_baseline_pp"] for row in group), 4),
        })
    write_csv(path, comparison[0].keys(), comparison)
    print(f"Matched seed comparison: {path}")
    for row in comparison:
        print(f"  {row['num_envs']} environments: mean {row['mean_success_at_end']:.1%}, "
              f"worst {row['worst_success_at_end']:.1%}, delta {row['mean_delta_vs_baseline_pp']:+g} pp")


def summary(sweep_id):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-zA-Z0-9_]+", sweep_id):
        raise ValueError(f"Invalid sweep ID: {sweep_id}")
    sweep_dir = SWEEP_ROOT / sweep_id
    manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
    stage = manifest.get("stage", "pilot")
    fixed = manifest["fixed_args"]
    rows = []
    for spec in manifest["trials"]:
        trial = Trial(**{"seed": fixed.get("seed", 2), **spec})
        job_id = manifest["array_jobs"].get(str(trial.num_envs))
        status, metrics = "not submitted", {}
        if job_id:
            log = sweep_dir / f"slurm-{job_id}_{trial.task}.out"
            status, metrics = read_evaluation(log, fixed["num-final-eval-episodes"])
        rows.append({
            "trial": trial.name(stage), "status": status, "array_job_id": job_id,
            "steps": fixed["total-timesteps"], **asdict(trial), **metrics,
        })

    complete = sorted(
        (row for row in rows if row["status"] == "complete"),
        key=lambda row: row["success_at_end"], reverse=True,
    )
    baseline_scores = {
        row["seed"]: row["success_at_end"]
        for row in complete
        if (row["ent_coef"], row["num_envs"], row["gamma"]) == BASELINE
    }
    previous_score = None
    rank = 0
    for position, row in enumerate(complete, start=1):
        score = row["success_at_end"]
        if score != previous_score:
            rank = position
        row["rank"] = rank
        previous_score = score
        baseline_score = baseline_scores.get(row["seed"])
        if baseline_score is not None:
            row["delta_vs_baseline_pp"] = round(100 * (score - baseline_score), 4)

    incomplete = [row for row in rows if row["status"] != "complete"]
    columns = (
        "rank", "trial", "status", "array_job_id", "task", "seed", "steps",
        "ent_coef", "num_envs", "gamma", "episodes", "success_at_end", "success_once",
        "mean_return", "delta_vs_baseline_pp",
    )
    write_csv(sweep_dir / "summary.csv", columns, complete + incomplete)
    print(f"{len(complete)}/{len(rows)} trials complete. Results: {sweep_dir / 'summary.csv'}")
    for row in complete + incomplete:
        status = row["status"]
        if status == "complete":
            status = f"rank {row['rank']}, success_at_end {row['success_at_end']:.0%}"
        print(f"  {row['trial']:<28} {status}")

    effects_path = sweep_dir / ("validation.csv" if stage == "validate" else "effects.csv")
    if incomplete:
        effects_path.unlink(missing_ok=True)
    elif stage == "validate":
        summarize_validation(complete, effects_path)
    else:
        scores = {
            (row["ent_coef"], row["num_envs"], row["gamma"]): row["success_at_end"]
            for row in complete
        }
        effects = paired_effects(scores)
        write_csv(effects_path, effects[0].keys(), effects)
        if all(score == 0 for score in scores.values()):
            print("All trials scored zero on success_at_end. Use the auxiliary metrics to diagnose the runs.")
        print(f"Matched parameter effects: {effects_path}")
        for effect in effects:
            print(f"  {effect['parameter']}: {effect['mean_delta_pp']:+g} percentage points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("plan", "Preview trials"), ("submit", "Submit two Slurm arrays")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--stage", choices=STAGES, default="pilot",
                             help="pilot: eight short trials; validate: six matched-seed long trials")
        command.add_argument("--env-prefix", default=ENV_PREFIX, type=Path, help="Conda environment prefix")
    report = commands.add_parser("summary", help="Rank completed trials and export CSV results")
    report.add_argument("sweep_id", help="Sweep ID printed by submit")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            show_plan(args.env_prefix.expanduser().resolve(), args.stage)
        elif args.command == "submit":
            submit(args.env_prefix.expanduser().resolve(), args.stage)
        else:
            summary(args.sweep_id)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
