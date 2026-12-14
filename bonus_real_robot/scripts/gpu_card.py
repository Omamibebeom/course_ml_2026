# 印出 HIP_VISIBLE_DEVICES=<i> 時訓練程式實際用到的那張卡對應的 /sys/class/drm/cardN，用 PCI 位址對照
# 原因：rocm-smi 的 GPU 編號順序和 HIP（PyTorch）的裝置順序可能不同（2026-12-14 在機器 B 懷疑對應錯誤），
#       所以直接問 PyTorch：只看得到第 i 張卡時，它的 PCI 位址是什麼
# 用法：python gpu_card.py 0   →  例如 card4
import glob
import os
import sys

os.environ["HIP_VISIBLE_DEVICES"] = sys.argv[1]
import torch  # noqa: E402  要在設定 HIP_VISIBLE_DEVICES 之後才 import

props = torch.cuda.get_device_properties(0)
bus = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}"
for path in glob.glob("/sys/class/drm/card*/device"):
    card = os.path.basename(os.path.dirname(path))
    # 只看 cardN（不看 card1-DP-1 這類接頭），PCI 位址的前段要對得上（最後的 .function 不比）
    if card[4:].isdigit() and os.path.basename(os.path.realpath(path)).startswith(bus):
        print(card)
