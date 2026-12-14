"""Member B: compare S5 starting states to A's S0 true coordinates."""
import csv
from pathlib import Path

import numpy as np

from .evaluate import evaluation_environment, reset_episode
from .run import write_csv

FIELDS = [f"{key}_{axis}" for key in ("obj", "goal") for axis in "xyz"]


def main():
    with Path("results/S0_positions.csv").open(encoding="utf-8-sig") as f:
        source = list(csv.DictReader(f))
    ref = {(r["task"], int(r["reset_seed"])): r for r in source}
    if len(ref) != 40 or len(source) != 40:
        raise ValueError("Expected 40 unique S0 records")
    rows = []
    for task in ("drawer-open-v3", "reach-v3"):
        with evaluation_environment(task) as env:
            for seed in range(1000, 1020):
                obs = reset_episode(env, seed, fresh_frame=True)
                # S0 records the drawer body, not the handle returned in obs[4:7].
                drawer = task == "drawer-open-v3"
                obj = env.model.body("drawer").pos if drawer else env._get_pos_objects()
                goal = env._target_pos
                shown = env.data.body("drawer").xpos if drawer else env.data.site("goal").xpos
                np.testing.assert_allclose(shown, obj if drawer else goal, atol=1e-7, rtol=0)
                np.testing.assert_allclose(obs[36:39], goal, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(obs[:18], obs[18:36])
                a = ref[task, seed]
                values = np.r_[obj, goal]
                expected = [float(a[k]) for k in FIELDS]
                match = [round(float(v), 4) for v in values] == expected
                row = dict(task=task, episode=seed-999, reset_seed=seed, **dict(zip(FIELDS, values)),
                           max_abs_diff_m=max(abs(values - expected)), match_4dp=int(match))
                rows.append(row)
                print(task, seed, values.round(4), match)
    path = Path("results/B_state/S5/positions.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, list(rows[0]), rows)
    print("max abs diff (m)", max(r["max_abs_diff_m"] for r in rows))
    if not all(r["match_4dp"] for r in rows):
        raise ValueError("S0 position mismatch")


if __name__ == "__main__":
    main()
