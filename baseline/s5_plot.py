"""Member B: render the corrected S5 curves and N=50 controls."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .s5_summary import OUT, read


def main():
    rates = {(r["model"], int(r["n_demos"])): float(r["success_pct"])
             for r in read(OUT / "summary.csv") if r["task"] == "all"}
    sizes = {}
    for row in read(OUT / "baselines/model_sizes.csv"):
        sizes.setdefault(row["model"], set()).add(int(row["learned_parameters"]))
    plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"],
                         "font.size": 12, "text.color": "#172e45", "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#ccd7df"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6.4))
    fig.subplots_adjust(left=.067, right=.97, top=.73, bottom=.23, wspace=.24)
    fig.text(.055, .90, "示範數量、模型大小與非線性對任務成功率的影響", fontsize=21, weight="bold")
    fig.text(.055, .838, "Meta-World   /   10 個任務等權平均   /   S5 修正第 0 幀後的評估", color="#50677a")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ee")
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(length=0, pad=9, colors="#40566b")
    left.set_title("每個任務的示範數量", loc="left", pad=18)
    ns = [10, 25, 50]
    for model, name, color, marker in [
        ("knn", "kNN", "#ae5806", "s"), ("ridge", "Ridge", "#7450a3", "D"),
        ("mlp_single", "單任務 MLP", "#1164ae", "o"), ("mlp_multi", "多任務 MLP", "#00816f", "^")]:
        values = [rates[model + "_f0fix", n] for n in ns]
        left.plot(ns, values, label=name, marker=marker, lw=2.5, ms=8, color=color)
    left.set(xticks=ns, ylim=(40, 90), xlim=(7, 53))
    left.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12),
                frameon=False, fontsize=10, handlelength=1.4, columnspacing=1.2)
    right.set_title("單任務 MLP 的架構與參數量（N=50）", loc="left", pad=18)
    right.set_ylim(0, 100)
    for i, (model, label) in enumerate([("narrow", "32 × 2 層"), ("single", "64 × 2 層"),
                                         ("deep", "64 × 3 層"), ("identity", "64 × 2 層")]):
        key = f"mlp_{model}_f0fix"
        value = rates[key, 50]
        params, = sizes[key]
        right.bar(i, value, width=.65, color="#1164ae" if i < 3 else "#b85429")
        right.text(i, value+2, f"{value:.2f}%", ha="center", weight="bold")
        right.text(i, 5, "ReLU" if i < 3 else "無 ReLU", ha="center", color="white")
        right.text(i, -7, f"{label}\n{params:,} 參數", ha="center", va="top", fontsize=11)
    right.set_xticks([])
    fig.text(.055, .044, "各任務固定評估 20 回合。MLP 使用 3 個訓練 seed（共 600 回合），kNN 和 Ridge 各評估一次（共 200 回合）。",
             fontsize=11, color="#50677a")
    fig.savefig(OUT / "demo_count_curve.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
