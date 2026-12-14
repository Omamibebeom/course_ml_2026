# 除錯用：和 train_with_mem.py 一樣執行 lerobot-train，但可用環境變數 DBG_MODE 改變卷積／梯度設定
#   anomaly：開 torch.autograd 異常偵測，第一個算出 NaN 的反向運算會直接報錯並印出名稱
#   nocudnn：關掉 cuDNN／MIOpen，卷積改用 PyTorch 內建實作
#   nobench：不讓 lerobot 開 cudnn.benchmark（不在第 1 步試跑挑卷積實作）
import os

import torch

mode = os.environ.get("DBG_MODE", "")
if mode == "anomaly":
    torch.autograd.set_detect_anomaly(True)
if mode == "nocudnn":
    torch.backends.cudnn.enabled = False
if mode == "nobench":
    torch.backends.cudnn.benchmark = False
    torch._C._set_cudnn_benchmark = lambda flag: None
print("[train_dbg] mode:", mode, "| cudnn enabled:", torch.backends.cudnn.enabled, "| benchmark:", torch.backends.cudnn.benchmark)

from lerobot.scripts.lerobot_train import main

if __name__ == "__main__":
    main()
    print(f"[train_with_mem] max_memory_reserved GiB: {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f}")
