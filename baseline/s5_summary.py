"""Member B: verify S5 episodes and aggregate success counts for the report."""
import argparse
import csv
from pathlib import Path

from .s5 import OUT, PROJECT_TASKS, SEEDS
from .run import write_csv


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["model"], int(row["n_demos"]), int(row["train_seed"]), row["task"]


def seeds(model):
    return SEEDS[:1] if model in ("knn_f0fix", "ridge_f0fix") else SEEDS


def verify(folder, filename, expected):
    b_keys = {(model, n, s, t) for model, n in expected for s in seeds(model) for t in PROJECT_TASKS}
    episodes = {k: {} for k in b_keys}
    for row in read(folder / "rollouts.csv"):
        group = episodes[key(row)]
        seed, success = int(row["reset_seed"]), int(row["success"])
        if seed in group or not 1 <= int(row["steps"]) <= 500 or success not in (0, 1):
            raise ValueError(row)
        group[seed] = success, int(row["steps"])
    results = {}
    for row in read(folder / filename):
        k = key(row)
        group = episodes[k]
        total = sum(e[0] for e in group.values())
        if (k in results or row["who"] != "B" or int(row["n_episodes"]) != 20
                or "frame0_fixed" not in row["note"]
                or set(group) != set(range(1000, 1020)) or total != int(row["n_success"])):
            raise ValueError(row)
        results[k] = total
    if results.keys() != b_keys:
        raise ValueError("Incomplete B results")
    return results, episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, default=OUT / "baselines")
    args = parser.parse_args()
    counts_n = (10, 25, 50)
    expected = {("mlp_multi_f0fix", n) for n in counts_n}
    expected.update((name, 50) for name in (
        "mlp_multi_noxyz_f0fix", "mlp_single_f0fix", "mlp_single_noxyz_f0fix"))
    results, original = verify(OUT, "runs.csv", expected)
    single = {(name + "_f0fix", n) for name in ("knn", "ridge", "mlp_single") for n in counts_n}
    single.update((name + "_f0fix", 50) for name in ("mlp_deep", "mlp_narrow", "mlp_identity"))
    repeat, episodes = verify(args.baseline_dir, "results.csv", single)
    for k in original.keys() & episodes.keys():
        if original[k] != episodes[k]:
            raise ValueError(f"Conflicting repeat at {k}")
    results.update(repeat)
    expected.update(single)
    vision = {(name + "_f0fix", n) for name in ("act", "smolvla", "xvla") for n in counts_n}
    for row in read(Path("results/S5_runs.csv")):
        k = key(row)
        if k[:2] not in vision:
            continue
        if k in results or row["who"] != "A" or int(row["n_episodes"]) != 20:
            raise ValueError(row)
        results[k] = int(row["n_success"])
    expected.update(vision)
    rows = []
    for model, n in sorted(expected):
        for task in (*PROJECT_TASKS, "all"):
            tasks = PROJECT_TASKS if task == "all" else (task,)
            counts = {f"success_{s}": sum(results[model, n, s, t] for t in tasks) for s in seeds(model)}
            total = sum(counts.values())
            size = len(tasks) * 20 * len(seeds(model))
            rows.append(dict(model=model, n_demos=n, task=task, **counts, n_success=total,
                             n_episodes=size, success_pct=round(100 * total / size, 2)))
            if task == "all":
                print(model, n, list(counts.values()), total, "/", size)
    write_csv(OUT / "summary.csv", list(rows[0]), rows)


if __name__ == "__main__":
    main()
