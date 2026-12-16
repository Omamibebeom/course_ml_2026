"""Train per-task state policies and export the team's baseline result rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from threadpoolctl import threadpool_limits

from .dataset import DEMO_COUNTS, PROJECT_TASKS, SPLIT_FIELDS, StateDataset, read_manifest, select_splits
from .evaluate import evaluate_rollouts, evaluation_environment
from .models import ABLATIONS, BASELINES, fit_policy


RESULT_FIELDS = (
    "model", "n_demos", "train_seed", "task", "n_success", "n_episodes", "who", "date", "note"
)
DETAIL_FIELDS = (
    "model", "n_demos", "train_seed", "task", "reset_seed", "steps", "success"
)
MODEL_FIELDS = (
    "model", "n_demos", "train_seed", "task", "n_train_frames", "learned_parameters",
    "stored_floats", "iterations", "hit_iteration_limit", "fit_seconds"
)


def run_task(task, train_data, train_seeds, eval_seed, protocol, date, fresh_frame=False):
    results = []
    details = []
    sizes = []
    with threadpool_limits(limits=1), evaluation_environment(task) as env:
        for count, (states, actions) in train_data.items():
            models = BASELINES + ABLATIONS if count == 50 else BASELINES
            for model in models:
                # The deterministic methods have no random initialization.
                seeds = train_seeds[:1] if model in ("knn", "ridge") else train_seeds
                for seed in seeds:
                    fit_started = perf_counter()
                    policy = fit_policy(model, states, actions, seed)
                    fit_seconds = round(perf_counter() - fit_started, 4)
                    rollouts = evaluate_rollouts(env, policy.predict, seed=eval_seed,
                                                 fresh_frame=fresh_frame)
                    name = model
                    if fresh_frame:
                        name = ("mlp_single" if model == "mlp" else model) + "_f0fix"
                    key = dict(model=name, n_demos=count, train_seed=seed, task=task)
                    success_count = sum(rollout.success for rollout in rollouts)
                    note = f"{protocol}, eval_seed={eval_seed}..{eval_seed + 19}, clip=[-1,1]"
                    note += ", state_zscore=per_task_selected_N"
                    if fresh_frame:
                        note += ", frame0_fixed"
                    if model in ("knn", "ridge"):
                        note += ", deterministic"
                    results.append(dict(
                        **key,
                        n_success=success_count,
                        n_episodes=len(rollouts),
                        who="B",
                        date=date,
                        note=note,
                    ))
                    sizes.append(dict(
                        **key,
                        n_train_frames=len(states),
                        learned_parameters=policy.learned_parameters,
                        stored_floats=policy.stored_floats,
                        iterations=policy.iterations,
                        hit_iteration_limit=int(policy.hit_iteration_limit),
                        fit_seconds=fit_seconds,
                    ))
                    details.extend(dict(
                        **key,
                        reset_seed=rollout.reset_seed,
                        steps=rollout.steps,
                        success=int(rollout.success),
                    ) for rollout in rollouts)
    return results, details, sizes


def write_csv(path: Path, fields, rows) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_results(out: Path, completed: dict) -> None:
    for index, (filename, fields) in enumerate((
        ("results.csv", RESULT_FIELDS),
        ("rollouts.csv", DETAIL_FIELDS),
        ("model_sizes.csv", MODEL_FIELDS),
    )):
        write_csv(out / filename, fields, (
            row for task in sorted(completed) for row in completed[task][index]
        ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-frame", action="store_true", help="Apply S5 frame-0 reset fix")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/B_repeat"))
    parser.add_argument("--tasks", nargs="+", help="Task names to run; defaults to all tasks in manifest")
    parser.add_argument("--manifest", type=Path, help="CSV with task,n_demos,episode_index")
    parser.add_argument("--demos", type=int, nargs="+", choices=DEMO_COUNTS, default=DEMO_COUNTS)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=(1000, 1001, 1002))
    parser.add_argument("--split-seed", type=int, help="Override the official first-N rule with a seeded shuffle")
    parser.add_argument("--eval-seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--date", help="Evaluation date (YYYY-MM-DD)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if min(*args.train_seeds, args.eval_seed, args.split_seed or 0) < 0:
        parser.error("Seeds must be nonnegative")
    date = args.date
    if date is None:
        try:
            date = datetime.now(ZoneInfo("Asia/Taipei")).date().isoformat()
        except ZoneInfoNotFoundError:
            date = datetime.now().date().isoformat()

    if args.manifest and args.split_seed is not None:
        parser.error("--manifest and --split-seed are mutually exclusive")
    shared = args.data_dir / "splits.csv"
    if args.manifest is None and args.split_seed is None and shared.exists():
        args.manifest = shared
    manifest = read_manifest(args.manifest) if args.manifest is not None else None
    tasks = args.tasks or (list(manifest) if manifest is not None else list(PROJECT_TASKS))
    tasks = list(dict.fromkeys(tasks))
    counts = sorted(set(args.demos))
    seeds = list(dict.fromkeys(args.train_seeds))
    dataset = StateDataset(args.data_dir)
    splits = select_splits(dataset, tasks, counts, manifest, args.split_seed)
    out = args.output_dir
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        parser.error("Output folder already exists. Use a new --output-dir.")
    write_csv(out / "demo_splits.csv", SPLIT_FIELDS, (
        dict(task=task, n_demos=count, episode_index=episode)
        for task, selections in splits.items()
        for count, episodes in selections.items()
        for episode in episodes
    ))
    protocol = "first_n_episode_index"
    if manifest is not None:
        protocol = args.manifest.as_posix() if args.manifest == shared else "provided_manifest"
    elif args.split_seed is not None:
        protocol = f"shuffled_split_seed={args.split_seed}"
    train_data = {
        task: {count: dataset.training_frames(episodes) for count, episodes in selections.items()}
        for task, selections in splits.items()
    }
    print(f"{len(tasks)} tasks, demos={counts}, train_seeds={seeds}, {protocol}", flush=True)
    completed = {}
    with (
        ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)))
        if args.workers > 1 else nullcontext()
    ) as pool:
        if pool is None:
            for task in tasks:
                completed[task] = run_task(task, train_data[task], seeds, args.eval_seed,
                                           protocol, date, args.fresh_frame)
                save_results(out, completed)
                print(f"{task}: {len(completed[task][0])} runs completed", flush=True)
        else:
            jobs = {
                pool.submit(run_task, task, train_data[task], seeds, args.eval_seed,
                            protocol, date, args.fresh_frame): task
                for task in tasks
            }
            for future in as_completed(jobs):
                task = jobs[future]
                completed[task] = future.result()
                save_results(out, completed)
                print(
                    f"{task}: {len(completed[task][0])} runs completed "
                    f"({len(completed)}/{len(tasks)} tasks)", flush=True
                )
    print(f"Saved {sum(len(value[0]) for value in completed.values())} rows to {out}", flush=True)


if __name__ == "__main__":
    main()
