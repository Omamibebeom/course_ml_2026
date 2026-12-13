# K3：不下載任何資料，只向 Hugging Face Hub 查詢資料集的檔案清單：總大小、檔案數、各資料夾的大小與檔案數、最大的檔案
# 用法（先 source course_ml/env_mw.sh）：
#   HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python course_ml/train_vla/list_hub_files.py lerobot/metaworld_mt50
import sys

from huggingface_hub import HfApi, constants
from huggingface_hub.hf_api import RepoFile

from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
from lerobot.datasets.utils import get_safe_version

repo_id = sys.argv[1]
print("implicit token disabled:", constants.HF_HUB_DISABLE_IMPLICIT_TOKEN)

# 查詢和 LeRobot 下載時同一個版本（Hub 上的 tag），清單才和實際會下載的檔案一致
revision = get_safe_version(repo_id, CODEBASE_VERSION)
print("repo_id:", repo_id, "| LeRobot codebase:", CODEBASE_VERSION, "| revision used:", revision)

files = []
for item in HfApi().list_repo_tree(repo_id, recursive=True, revision=revision, repo_type="dataset"):
    # 清單裡同時有資料夾和檔案，只留檔案（只有檔案有大小）
    if isinstance(item, RepoFile):
        files.append(item)

total_bytes = 0
group_bytes = {}
group_count = {}
group_examples = {}
for f in files:
    total_bytes = total_bytes + f.size
    parts = f.path.split("/")
    # 分組用路徑的前兩層，例如 videos/observation.image；只有一兩層的路徑用第一層
    if len(parts) > 2:
        group = parts[0] + "/" + parts[1]
    else:
        group = parts[0]
    group_bytes[group] = group_bytes.get(group, 0) + f.size
    group_count[group] = group_count.get(group, 0) + 1
    if group_count[group] <= 2:
        group_examples[group] = group_examples.get(group, []) + [f.path + " (" + str(round(f.size / 1e6, 1)) + " MB)"]

print("files:", len(files), "| total GB (10^9 bytes):", round(total_bytes / 1e9, 2), "| total GiB (2^30 bytes):", round(total_bytes / 2**30, 2))
print("--- by folder (first two path levels) ---")
for group in sorted(group_bytes):
    print(group, "| files:", group_count[group], "| MB:", round(group_bytes[group] / 1e6, 1), "| e.g.", group_examples[group])

print("--- 10 largest files ---")
# 依檔案大小由大到小排序
files_sorted = sorted(files, key=lambda f: f.size, reverse=True)
for f in files_sorted[:10]:
    print(round(f.size / 1e6, 1), "MB |", f.path)
