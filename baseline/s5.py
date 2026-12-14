"""Member B: pooled and per-task state MLPs with A's S5 reset."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .dataset import PROJECT_TASKS, DEMO_COUNTS, StateDataset, read_manifest, select_splits
from .evaluate import evaluation_environment, evaluate_rollouts
from .models import fit_policy
from .run import write_csv, RESULT_FIELDS, DETAIL_FIELDS

OUT = Path("results/B_state/S5")
CODES = np.eye(len(PROJECT_TASKS), dtype=np.float32)
SEEDS = (1000, 1001, 1002)


def features(state, task, pooled, blind):
    x = np.array(state, dtype=np.float32, copy=True)
    if blind:
        x[..., 36:39] = 0
    if pooled:
        code = CODES[PROJECT_TASKS.index(task)]
        x = np.concatenate((x, np.broadcast_to(code, x.shape[:-1] + code.shape)), axis=-1)
    return x


def train_group(tasks, count, seed, blind, date):
    pooled = len(tasks) > 1
    model = "mlp_multi" if pooled else "mlp_single"
    model += "_noxyz_f0fix" if blind else "_f0fix"
    data = StateDataset(Path("data"))
    splits = select_splits(data, tasks, [count], read_manifest(Path("data/splits.csv")))
    xs, ys = [], []
    for task in tasks:
        x, y = data.training_frames(splits[task][count])
        xs.append(features(x, task, pooled, blind))
        ys.append(y)
    results, details = [], []
    with threadpool_limits(limits=1):
        policy = fit_policy("mlp", np.concatenate(xs), np.concatenate(ys), seed,
                            one_hot_width=len(PROJECT_TASKS) if pooled else 0)
        for task in tasks:
            def predict(obs, task=task):
                return policy.predict(features(obs, task, pooled, blind))

            with evaluation_environment(task) as env:
                episodes = evaluate_rollouts(env, predict, fresh_frame=True)
            key = dict(model=model, n_demos=count, train_seed=seed, task=task)
            note = ("frame0_fixed, eval_seed=1000..1019, clip=[-1,1], "
                    f"state_zscore={'pooled' if pooled else 'per_task'}_selected_N, "
                    f"onehot={int(pooled)}, zero_xyz={int(blind)}")
            results.append(dict(**key, n_success=sum(e.success for e in episodes),
                                n_episodes=len(episodes), who="B", date=date, note=note))
            details.extend(dict(**key, reset_seed=e.reset_seed, steps=e.steps,
                                success=int(e.success)) for e in episodes)
    return results, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    date = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    jobs = [(PROJECT_TASKS, n, seed, blind) for n in reversed(DEMO_COUNTS)
            for blind in (False, True) if not blind or n == 50 for seed in SEEDS]
    jobs.extend(((task,), 50, seed, blind) for task in PROJECT_TASKS
                for blind in (False, True) for seed in SEEDS)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(train_group, *job, date): i for i, job in enumerate(jobs)}
        done = {}
        for future in as_completed(futures):
            rows, episodes = future.result()
            done[futures[future]] = rows, episodes
            print(len(done), "/", len(jobs), rows[0]["model"], rows[0]["n_demos"],
                  rows[0]["train_seed"], "all" if len(rows)>1 else rows[0]["task"],
                  sum(e["success"] for e in episodes), "/", len(episodes), flush=True)
    for i, (name, fields) in enumerate([("runs", RESULT_FIELDS), ("rollouts", DETAIL_FIELDS)]):
        write_csv(OUT / f"{name}.csv", fields,
                  (row for j in range(len(jobs)) for row in done[j][i]))


if __name__ == "__main__":
    main()
