#!/bin/bash
# 額外離線驗證：JetArm 的 N=10、N=25 模型，在 N=25（因為巢狀，N=10 也一樣）沒訓練過的 26 集上再驗證一次
# 原本的驗證集只有第 42 集（147 幀）：N=50 用掉其他 50 集，只剩這 1 集；N=10/25 的模型還有 25 集沒看過，拿來驗證，模型之間的比較比較可靠
# 等佇列清空、而且這張卡的 worker 沒在跑工作才開始，所以只用到佇列尾端空出來的 GPU 時間，不拖慢訓練
# 每個 checkpoint 用 mkdir 上鎖，4 張卡同時跑也不會重複驗證；還沒訓練完的 checkpoint 會等它的 results/<名稱>.status 出現
# 產出：results/<名稱>.eval26.json（失敗時 results/<名稱>.eval26.failed）、logs/<名稱>.eval26.log
# 用法：bash eval_ext.sh <GPU 編號>
W=$HOME/hong-vla-work/jetarm_ml
cd $W
source $W/env_b.sh
Q=$W/queue
gpu=$1
export HIP_VISIBLE_DEVICES=$gpu

# 26 集 = 全部 51 集 − N=25 用的 25 集（和 episodes.py 同一套選集規則）
EP=$(python - <<'PY' 2>/dev/null
import json, subprocess, sys
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
total = LeRobotDatasetMetadata("DevanshL/jetarm_color_sort").total_episodes
out = subprocess.run([sys.executable, "episodes.py", "jetarm", "25"], capture_output=True, text=True).stdout
used = set(json.loads(out.strip().splitlines()[-1]))
print(json.dumps(sorted(set(range(total)) - used)))
PY
)
if [ -z "$EP" ]; then echo "[eval_ext gpu$gpu] could not compute episodes"; exit 1; fi
echo "[eval_ext gpu$gpu] episodes: $EP"

names=""
for p in xvla smolvla act; do for n in 10 25; do for s in 1000 1001 1002; do names="$names jetarm_${p}_n${n}_s${s}"; done; done; done

# 等佇列清空、這張卡空下來
while [ -s $Q/pending.txt ] || [ -e $Q/gpu$gpu.current ]; do sleep 60; done
echo "[eval_ext gpu$gpu] $(date '+%F %T') gpu free, starting"

while true; do
  left=0
  for name in $names; do
    if [ -e results/$name.eval26.json ] || [ -e results/$name.eval26.failed ]; then continue; fi
    left=$((left + 1))
    [ -e results/$name.status ] || continue                    # 還在訓練或還沒開始
    mkdir results/$name.eval26.lock 2>/dev/null || continue    # 別張卡正在驗證這個
    last=$(ls -d outputs/$name/checkpoints/[0-9]* 2>/dev/null | sort | tail -n 1)
    case $name in *xvla*) export NO_CUDNN=1 ;; *) unset NO_CUDNN ;; esac
    echo "[eval_ext gpu$gpu] $(date '+%F %T') $name ($last)"
    if ! EVAL_EPISODES="$EP" EVAL_STRIDE=4 python offline_eval.py $last/pretrained_model jetarm results/$name.eval26.json > logs/$name.eval26.log 2>&1; then
      echo failed > results/$name.eval26.failed
      echo "[eval_ext gpu$gpu] $name FAILED, see logs/$name.eval26.log"
    fi
    rmdir results/$name.eval26.lock
  done
  [ $left -eq 0 ] && break
  sleep 60
done
echo "[eval_ext gpu$gpu] $(date '+%F %T') all done"
