"""Read member A's state export and select entire demonstration episodes."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_TASKS = (
    "reach-v3", "button-press-v3", "drawer-open-v3", "door-open-v3",
    "bin-picking-v3", "hammer-v3", "box-close-v3",
    "pick-place-v3", "assembly-v3", "shelf-place-v3",
)
DEMO_COUNTS = (10, 25, 50)
SPLIT_FIELDS = ("task", "n_demos", "episode_index")


class StateDataset:
    def __init__(self, data_dir: Path):
        with np.load(data_dir / "metaworld_mt50_state.npz", allow_pickle=False) as data:
            self.states = data["environment_state"]
            self.actions = data["action_clipped"] if "action_clipped" in data else np.clip(data["action"], -1, 1)
            episode_ids = data["episode_index"]
            task_ids = data["task_id"]

        n_frames = len(episode_ids)
        if (
            self.states.shape != (n_frames, 39)
            or self.actions.shape != (n_frames, 4)
            or task_ids.shape != (n_frames,)
            or not np.isfinite(self.states).all()
            or not np.isfinite(self.actions).all()
            or np.any(episode_ids[1:] < episode_ids[:-1])
        ):
            raise ValueError("Invalid states, actions, or frame index in the NPZ export")

        ids, starts, counts = np.unique(episode_ids, return_index=True, return_counts=True)
        spans = {
            int(episode): slice(start, start + count)
            for episode, start, count in zip(ids, starts, counts)
        }
        self.episodes_by_task: dict[str, list[int]] = defaultdict(list)
        self.frames_by_episode: dict[int, slice] = {}
        with (data_dir / "episodes.csv").open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                episode = int(row["episode_index"])
                span = spans.pop(episode, None)
                if (
                    span is None
                    or span.stop - span.start != int(row["num_frames"])
                    or not np.all(task_ids[span] == int(row["task_id"]))
                ):
                    raise ValueError(f"episodes.csv does not match the NPZ for episode {episode}")
                self.episodes_by_task[row["task_name"]].append(episode)
                self.frames_by_episode[episode] = span
        if spans:
            raise ValueError("episodes.csv is missing some episodes in the NPZ")

    def training_frames(self, episodes: list[int]) -> tuple[np.ndarray, np.ndarray]:
        spans = [self.frames_by_episode[episode] for episode in episodes]
        return (
            np.concatenate([self.states[span] for span in spans]),
            np.concatenate([self.actions[span] for span in spans]),
        )


def read_manifest(path: Path) -> dict[str, dict[int, list[int]]]:
    splits = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            task, count, episode = row["task"], int(row["n_demos"]), int(row["episode_index"])
            splits.setdefault(task, {}).setdefault(count, []).append(episode)
    if not splits:
        raise ValueError(f"No episode selections found in {path}")
    return splits


def select_splits(
    dataset: StateDataset,
    tasks: list[str],
    counts: list[int],
    manifest: dict[str, dict[int, list[int]]] | None,
    split_seed: int | None = None,
) -> dict[str, dict[int, list[int]]]:
    splits = {}
    for task in tasks:
        available = sorted(dataset.episodes_by_task.get(task, []))
        if manifest is None:
            order = available
            if split_seed is not None:
                order = np.random.default_rng(split_seed).permutation(available).tolist()
            by_count = {count: order[:count] for count in counts}
        else:
            by_count = manifest.get(task, {})
        splits[task] = {}
        for count in counts:
            chosen = by_count.get(count, [])
            if len(chosen) != count or len(set(chosen)) != count:
                raise ValueError(f"{task} needs exactly {count} distinct episodes")
            if not set(chosen).issubset(available):
                raise ValueError(f"Some selected episodes for {task} belong to another task")
            splits[task][count] = chosen
    return splits
