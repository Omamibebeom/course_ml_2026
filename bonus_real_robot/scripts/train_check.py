# 訓練後檢查：loss 有沒有 NaN、最後的 loss 有沒有低於第一筆（第 log_freq 步）（CLAUDE.md §8 通過條件 ①②），
# 另外算第 2 筆紀錄之後的平均 steps/s，並抓 train_with_mem 印的峰值記憶體
# 用法：python train_check.py <train.log> <log_freq>；印出一行 json；NaN 或 loss 沒下降時結束碼是 1
# log 裡第 1000 步以後的 step 會縮寫成 1K、2K，所以第 n 筆紀錄的步數用 n × log_freq 推回來
import json
import sys
from datetime import datetime

log_path = sys.argv[1]
log_freq = int(sys.argv[2])
text = open(log_path, encoding="utf-8", errors="replace").read().replace("\r", "\n")

losses = []
times = []
memory = {}
for line in text.split("\n"):
    if "ot_train.py" in line and " step:" in line and " loss:" in line:
        line = line[line.index("INFO "):]   # 去掉同一行前面的進度條
        tokens = line.split()
        times.append(datetime.strptime(tokens[1] + " " + tokens[2], "%Y-%m-%d %H:%M:%S"))
        for token in tokens:
            if token.startswith("loss:"):
                losses.append(float(token[len("loss:"):]))
    if line.startswith("[train_with_mem]"):
        name, value = line.replace("[train_with_mem] ", "").split(":", 1)
        key = name.strip().replace(" ", "_")
        try:
            memory[key] = float(value)
        except ValueError:          # 例如「cudnn enabled: False」
            memory[key] = value.strip()

steps = []
for k in range(len(losses)):
    steps.append((k + 1) * log_freq)

summary = {"records": len(losses), "last_step": steps[-1] if steps else 0}
if losses:
    summary["loss_first"] = losses[0]
    summary["loss_mid"] = losses[len(losses) // 2]
    summary["loss_last"] = losses[-1]
if len(times) > 2:
    wall_s = (times[-1] - times[1]).total_seconds()
    summary["steps_per_s"] = round((steps[-1] - steps[1]) / wall_s, 3)
    summary["train_minutes"] = round((times[-1] - times[0]).total_seconds() / 60, 1)
summary.update(memory)
summary["has_nan"] = any(x != x for x in losses)   # NaN 是唯一不等於自己的數
summary["loss_decreased"] = len(losses) > 1 and losses[-1] < losses[0]
print(json.dumps(summary))
if summary["has_nan"] or not summary["loss_decreased"]:
    sys.exit(1)
