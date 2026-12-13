# K5：SmolVLA 訓練煙霧測試，設定比照 A3（results/A/2026-11-13_smoke_smolvla.md），只換資料集與 rename_map
# 做法比照 scripts/run_vram_table.sh 的 run_cell：先記 nvidia-smi 基準，背景每 0.5 秒取樣，訓練 log 與結束碼各存一個檔
# 用法：bash course_ml/train_vla/run_k5_smolvla.sh（會自己 cd 到 repo、載入 course_ml/env_mw.sh；建議放在 tmux 裡跑）
# --policy.path 指向 make_smolvla_base_mw.py 做的複製（權重同 smolvla_base，只改 input_features），先跑那支腳本；
# 原因：直接用 lerobot/smolvla_base，checkpoint 會沿用 state 6 維與 camera1～3，lerobot-eval 比對模擬器時會停下來（K6 前兩次的錯誤）

cd ~/vla-bringup
source course_ml/env_mw.sh

out=course_ml/outputs
name=k5_smolvla

# 訓練前的 GPU 基準：用量與使用率，另存一份完整的 nvidia-smi 畫面（看有沒有其他程式在用 GPU）
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits > $out/${name}_baseline.txt
nvidia-smi >> $out/${name}_baseline.txt
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > $out/${name}_nvsmi.csv &
sampler=$!

# /proc/uptime 是開機後的秒數；這台 WSL 的計時快約 9.3%（K4 實測），真實時間另從 Windows 端量
echo "$(date '+%F %T') start $name | uptime $(cut -d' ' -f1 /proc/uptime)"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python scripts/train_with_mem.py \
  --policy.path=$out/smolvla_base_mw \
  --dataset.repo_id=lerobot/metaworld_mt50 \
  '--rename_map={"observation.image": "observation.images.camera1"}' \
  --batch_size=16 \
  --steps=2000 \
  --seed=1000 \
  --log_freq=100 \
  --output_dir=$out/$name \
  --job_name=$name \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --trackio.enable=false \
  > $out/${name}_train.log 2>&1
echo $? > $out/${name}_exit.txt
kill $sampler
echo "$(date '+%F %T') end $name exit=$(cat $out/${name}_exit.txt) | uptime $(cut -d' ' -f1 /proc/uptime)"
