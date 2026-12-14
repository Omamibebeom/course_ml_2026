# 執行和 lerobot-train 完全相同的訓練，結束時另外印出 torch.cuda 的峰值記憶體
# 原因：機器 A（WSL2）顯存用完不會報 OOM，要另記 max_memory_reserved（CLAUDE.md §3，使用者 2026-11-13 決定）
# 環境變數 NO_CUDNN=1：關掉 cuDNN／MIOpen，卷積改用 PyTorch 內建實作
#   原因：機器 B（ROCm 10、R9700 gfx1201）的 MIOpen 卷積反向計算在 bf16 會算出 NaN（2026-12-14 X-VLA 實驗）
# 用法：python train_with_mem.py <和 lerobot-train 完全相同的參數>
import os

import torch
from lerobot.scripts.lerobot_train import main

gib = 1024 ** 3

if os.environ.get("NO_CUDNN") == "1":
    torch.backends.cudnn.enabled = False

# dataloader 的 worker 用 spawn 啟動時會重新 import 這個檔；這個判斷讓 worker 不會再跑一次訓練
if __name__ == "__main__":
    print(f"[train_with_mem] cudnn enabled: {torch.backends.cudnn.enabled}")
    main()
    print(f"[train_with_mem] max_memory_allocated GiB: {torch.cuda.max_memory_allocated() / gib:.2f}")
    print(f"[train_with_mem] max_memory_reserved GiB: {torch.cuda.max_memory_reserved() / gib:.2f}")
    print(f"[train_with_mem] total_memory GiB: {torch.cuda.get_device_properties(0).total_memory / gib:.2f}")
