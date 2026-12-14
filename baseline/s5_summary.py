"""Member B: verify S5 episodes and aggregate success counts for the report."""
import csv
from pathlib import Path

from .s5 import OUT, PROJECT_TASKS, SEEDS
from .run import write_csv


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["model"], int(row["n_demos"]), int(row["train_seed"]), row["task"]


def main():
    expected = {("mlp_multi_f0fix", n) for n in (10, 25, 50)}
    expected.update((name, 50) for name in (
        "mlp_multi_noxyz_f0fix", "mlp_single_f0fix", "mlp_single_noxyz_f0fix"))
    b_keys = {(model, n, s, t) for model, n in expected for s in SEEDS for t in PROJECT_TASKS}
    episodes = {k: {} for k in b_keys}
    for row in read(OUT / "rollouts.csv"):
        group = episodes[key(row)]
        seed, success = int(row["reset_seed"]), int(row["success"])
        if seed in group or not 1 <= int(row["steps"]) <= 500 or success not in (0, 1):
            raise ValueError(row)
        group[seed] = success
    results = {}
    for row in read(OUT / "runs.csv"):
        k = key(row)
        group = episodes[k]
        if (k in results or row["who"] != "B" or int(row["n_episodes"]) != 20
                or set(group) != set(range(1000, 1020)) or sum(group.values()) != int(row["n_success"])):
            raise ValueError(row)
        results[k] = sum(group.values())
    if results.keys() != b_keys:
        raise ValueError("Incomplete B results")
    for row in read(Path("results/S5_runs.csv")):
        k = key(row)
        if k[:2] not in {("act_f0fix", 50), ("smolvla_f0fix", 50)}:
            continue
        if k in results or row["who"] != "A" or int(row["n_episodes"]) != 20:
            raise ValueError(row)
        results[k] = int(row["n_success"])
    expected.update([("act_f0fix", 50), ("smolvla_f0fix", 50)])
    rows = []
    for model, n in sorted(expected):
        for task in (*PROJECT_TASKS, "all"):
            tasks = PROJECT_TASKS if task == "all" else (task,)
            counts = {f"success_{s}": sum(results[model, n, s, t] for t in tasks) for s in SEEDS}
            total = sum(counts.values())
            size = len(tasks) * 20 * len(SEEDS)
            rows.append(dict(model=model, n_demos=n, task=task, **counts, n_success=total,
                             n_episodes=size, success_pct=round(100 * total / size, 2)))
            if task == "all":
                print(model, n, list(counts.values()), total, "/", size)
    write_csv(OUT / "summary.csv", list(rows[0]), rows)


if __name__ == "__main__":
    main()
