"""Rebuild the S5 tables from episode records. No model execution."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import norm, t

HERE = Path(__file__).resolve().parent
R = HERE.parent / "results"
OUT = HERE / "tables"
KEY = ["model", "n_demos", "checkpoint"]
RUN = KEY + ["train_seed"]
TASK = RUN + ["task"]
MAIN = ["act_f0fix", "smolvla_f0fix", "xvla_f0fix", "mlp_multi_f0fix"]


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.8f")


def read_s5():
    images = []
    for path in sorted((R / "eval_raw_s5").glob("*.json")):
        m, n, seed, step = re.fullmatch(
            r"(.+_f0fix)_n(\d+)_s(\d+)(?:_(\d+))?", path.stem).groups()
        raw = json.loads(path.read_text(encoding="utf8"))
        assert len(raw["per_task"]) == 10
        for group in raw["per_task"]:
            v = group["metrics"]["successes"]
            assert len(v) == 20 and all(isinstance(x, bool) for x in v)
            images.append([m, int(n), int(step or 0), int(seed),
                           group["task_group"], sum(v), len(v)])
    cols = TASK + ["n_success", "n_episodes"]
    img = pd.DataFrame(images, columns=cols)
    b = pd.read_csv(R / "B_state/S5/rollouts.csv").assign(checkpoint=0)
    assert b.success.isin([0, 1]).all() and not b.duplicated(TASK + ["reset_seed"]).any()
    assert b.groupby(TASK).reset_seed.apply(lambda x: set(x) == set(range(1000, 1020))).all()
    assert b.groupby(TASK).reset_seed.apply(lambda x: list(x) == list(range(1000, 1020))).all()
    state = b.groupby(TASK).success.agg(n_success="sum", n_episodes="size").reset_index()
    for actual, file in [(img, "S5_runs.csv"), (state, "B_state/S5/runs.csv")]:
        ref = pd.read_csv(R / file)
        ref["checkpoint"] = ref.note.str.extract(r"steps=(\d+)")[0].fillna("0").astype(int)
        assert not actual.duplicated(TASK).any()
        pd.testing.assert_frame_equal(actual.sort_values(TASK).reset_index(drop=True),
                                      ref[cols].sort_values(TASK).reset_index(drop=True))
    data = pd.concat([img, state], ignore_index=True)
    assert len(img) == 390 and len(state) == 180
    assert data.groupby(RUN).task.nunique().eq(10).all() and data.task.nunique() == 10
    assert data.n_episodes.eq(20).all()
    for (model, _, step), group in data.groupby(KEY):
        assert set(group.train_seed) == ({1000} if step else {1000, 1001, 1002})
        assert ("_long_" in model) == bool(step)
    return data, b


def summarize(data):
    p = data.n_success / data.n_episodes
    z = norm.ppf(.975)
    n = data.n_episodes
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    data["pct"] = p*100
    data["wilson_lo"] = 100*(center-half).clip(lower=0)
    data["wilson_hi"] = 100*(center+half).clip(upper=1)
    save(data, "task_seed")
    seed = data.groupby(RUN).agg(n_success=("n_success", "sum"), n_episodes=("n_episodes", "sum"),
                                 pct=("pct", "mean"), sd_tasks_pp=("pct", "std")).reset_index()
    save(seed, "seed")
    for source, by, name in [(data, KEY+["task"], "task"), (seed, KEY, "model")]:
        stats = source.groupby(by).agg(n_success=("n_success", "sum"), n_episodes=("n_episodes", "sum"),
                                       seeds=("pct", "size"), mean_pct=("pct", "mean"),
                                       sd_seed_pp=("pct", "std")).reset_index()
        if name == "model":
            half = t.ppf(.975, 2)*stats.sd_seed_pp/np.sqrt(3)
            stats["t95_lo"] = stats.mean_pct-half
            stats["t95_hi"] = stats.mean_pct+half
        save(stats, name)


def bootstrap(b):
    # Fixed training seeds. Resample positions within task, sharing each draw across all policies.
    x = b[b.n_demos == 50].pivot(index=["task", "reset_seed"], columns=["model", "train_seed"],
                                 values="success").sort_index()
    assert x.shape == (200, 12) and not x.isna().any().any()
    rng = np.random.default_rng(20261216)
    idx = rng.integers(20, size=(10000, 10, 20))
    rows = []
    for a, c in [("multi", "multi_noxyz"), ("single", "single_noxyz"), ("multi", "single")]:
        u, v = ["mlp_"+s+"_f0fix" for s in (a, c)]
        delta = (x[u] - x[v]).mean(axis=1).to_numpy().reshape(10, 20)*100
        rep = delta[np.arange(10)[None, :, None], idx].mean(axis=(1, 2))
        rows.append([u, v, 50, delta.mean(), *np.quantile(rep, [.025, .975])])
    save(pd.DataFrame(rows, columns=["left","right","n_demos","delta_pp","boot_lo","boot_hi"]),
         "state_paired")


def comparisons(data):
    old = pd.read_csv(R / "runs.csv")
    keep = [m.removesuffix("_f0fix") for m in MAIN[:3]]
    pre = old[old.model.isin(keep)].copy()
    pre["model"] += "_f0fix"
    by = ["model","n_demos","train_seed","task"]
    pair = data[data.model.isin(MAIN[:3])][by+["pct"]].merge(
        pre.assign(before_pct=100*pre.n_success/pre.n_episodes)[by+["before_pct"]],
        on=by, validate="1:1").rename(columns={"pct":"after_pct"})
    assert len(pair) == 270 and pre.n_episodes.eq(20).all()
    check = pd.read_csv(R/"S5_frame0_check.csv")
    shift = check.groupby("task").old_frame0_shift_m.max()
    assert len(shift) == 10 and (shift > 0).sum() == 5
    pair["affected"] = pair.task.map(shift.gt(0))
    assert pair.affected.notna().all()
    save(pair, "frame0")
    arch = old[(old.n_demos == 50) & old.model.isin(["mlp","mlp_narrow","mlp_deep","mlp_identity"])]
    assert len(arch)==120 and arch.n_episodes.eq(20).all()
    arch = arch.groupby(["model","train_seed"])[["n_success","n_episodes"]].sum().reset_index()
    arch["pct"] = 100*arch.n_success/arch.n_episodes
    save(arch, "prefix_architecture")
    # Parameter counts in millions from report_draft_A.md Table 2.
    costs = pd.concat([pd.read_csv(R/f) for f in ("R_configs.csv","S_configs.csv")])
    costs = costs[costs.model.isin(keep)][["model","n_demos","train_seed","steps","batch_size","train_time_s"]].copy()
    assert len(costs)==27 and costs.train_time_s.gt(0).all()
    costs["total_M"] = costs.model.map(dict(zip(keep,[52,450,879])))
    costs["trainable_M"] = costs.model.map(dict(zip(keep,[52,100,879])))
    costs["concurrent"] = (costs.model=="xvla") & (costs.train_seed==1000)
    save(costs, "cost")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    records, state = read_s5()
    summarize(records)
    bootstrap(state)
    comparisons(records)
    print("Checked 390 image and 180 state task counts against S5.")
