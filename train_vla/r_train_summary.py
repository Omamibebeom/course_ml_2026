# 從 <設定資料夾>/train.log 算出 loss@100、最後一步的 loss、第 200 步之後的 steps/s、峰值記憶體，寫進 train_summary.json
# 用法：python course_ml/train_vla/r_train_summary.py course_ml/outputs/r/<設定>
# 出現 NaN，或最後一步的 loss 沒有低於第 100 步時，結束碼 1（佇列看到就停，R 階段的停止條件）
# 算法同 scripts/parse_train_log.py：log 第 1000 步以後會縮寫成 1K、2K，所以第 n 筆紀錄的步數用 n × 100 推回來（佇列固定 --log_freq=100）
# steps/s 用 log 的時間戳（系統時鐘）算，不用 step_s（perf_counter；這台 WSL 有時快約 9.3%）
import json
import sys
from datetime import datetime

run_dir = sys.argv[1]
text = open(run_dir + "/train.log", encoding="utf-8", errors="replace").read().replace("\r", "\n")

steps = []
times = []
losses = []
has_nan = False
reserved = None
allocated = None
for line in text.split("\n"):
    if "ot_train.py" in line and " step:" in line and " loss:" in line:
        line = line[line.index("INFO "):]  # 去掉同一行前面的進度條
        tokens = line.split()
        times.append(datetime.strptime(tokens[1] + " " + tokens[2], "%Y-%m-%d %H:%M:%S"))
        steps.append(len(steps) * 100 + 100)
        for token in tokens:
            if token.startswith("loss:"):
                losses.append(float(token[len("loss:"):]))
        if "nan" in line.lower():
            has_nan = True
    if "max_memory_reserved GiB:" in line:
        reserved = float(line.split()[-1])
    if "max_memory_allocated GiB:" in line:
        allocated = float(line.split()[-1])

i200 = steps.index(200)
wall_s = (times[-1] - times[i200]).total_seconds()
steps_per_s = None
if steps[-1] > 200:  # R1 的 200 步指令確認沒有第 200 步之後的紀錄，不算 steps/s
    steps_per_s = round((steps[-1] - 200) / wall_s, 3)

used_mib = []
for line in open(run_dir + "/train_nvsmi.csv"):
    parts = line.strip().split(", ")
    if len(parts) == 3:
        used_mib.append(int(parts[1]))
baseline_mib = int(open(run_dir + "/train_baseline.txt").readline().split(",")[0])
start, end = open(run_dir + "/train_time.txt").read().split()

summary = {
    "last_step": steps[-1],
    "loss_100": losses[0],
    "loss_last": losses[-1],
    "has_nan": has_nan,
    "loss_decreased": losses[-1] < losses[0],
    "steps_per_s": steps_per_s,
    "max_memory_reserved_gib": reserved,
    "max_memory_allocated_gib": allocated,
    "nvsmi_peak_mib": max(used_mib),
    "nvsmi_baseline_mib": baseline_mib,
    "train_time_s": int(end) - int(start),
}
json.dump(summary, open(run_dir + "/train_summary.json", "w"), indent=1)
print(summary)
if has_nan or not summary["loss_decreased"]:
    sys.exit(1)
