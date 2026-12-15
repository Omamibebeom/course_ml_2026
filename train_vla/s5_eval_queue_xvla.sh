# S5 延伸 2（課程專題支線，機器 A）：用第 0 幀修正版重評 S4 的 X-VLA 9 個 checkpoint，加 R 的 smolvla N=25 三個
# 2026-12-15 使用者同意（選項 1；R 的 ACT N=10、25 共 6 個由訓練視窗同時評估）
# 評估旗標照抄每個設定原本的 eval_cmd.txt：X-VLA 原本用 xvla_eval_fp32.py，這裡換成 s5_eval_frame0_fixed_xvla.py；SmolVLA 原本用 lerobot-eval，換成 s5_eval_frame0_fixed.py
# 用法：tmux new-session -d -s s5_eval3 "bash ~/vla-bringup/course_ml/train_vla/s5_eval_queue_xvla.sh >> ~/vla-bringup/course_ml/outputs/s5/queue_xvla_console.log 2>&1"
#   看進度：tail -f ~/vla-bringup/course_ml/outputs/s5/queue_xvla.log
# 續跑：重新執行同一行。有 DONE 的設定跳過；評估中斷的設定整個重跑（舊的 eval/ 改名保留）
# 失敗不重試：寫 course_ml/outputs/s5/STOP（內容是原因）後結束；處理完刪掉 STOP 再重跑（CLAUDE.md §3）
# 只讀 course_ml/outputs/s、course_ml/outputs/r 裡的 checkpoint，輸出都寫在 course_ml/outputs/s5
# 訓練視窗同時在跑另一個評估；開始前若 GPU 已用超過 16 GB 就每分鐘再看一次

cd ~/vla-bringup
source course_ml/env_mw.sh

S5=course_ml/outputs/s5
S=course_ml/outputs/s
R=course_ml/outputs/r
TASKS=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3
RENAME_SMOLVLA='--rename_map={"observation.image": "observation.images.camera1"}'
RENAME_XVLA='--rename_map={"observation.image": "observation.images.image"}'
mkdir -p $S5 course_ml/results/eval_raw_s5

# 和其他 S5 佇列共用同一個鎖：同一時間只能有一個 S5 佇列（flock -n 不等待）
exec 9> $S5/queue.lock
if ! flock -n 9; then echo "另一個 S5 佇列正在跑，結束"; exit 1; fi

log() {
  echo "$(date '+%F %T') $*" | tee -a $S5/queue_xvla.log
}

# 每一列：設定名稱|model 欄|n_demos|train_seed|checkpoint|模型種類（決定評估程式與 rename_map）
# 順序：每個 seed 先 X-VLA 的 N=10、25、50，再 SmolVLA N=25，所以每跑完一個 seed 就有一條完整的曲線
ENTRIES=()
for seed in 1000 1001 1002; do
  for n in 10 25 50; do
    ENTRIES+=("xvla_f0fix_n${n}_s$seed|xvla_f0fix|$n|$seed|$S/xvla_n${n}_s$seed/train/checkpoints/last/pretrained_model|xvla")
  done
  ENTRIES+=("smolvla_f0fix_n25_s$seed|smolvla_f0fix|25|$seed|$R/smolvla_n25_s$seed/train/checkpoints/last/pretrained_model|smolvla")
done

log "queue start (pid $$, ${#ENTRIES[@]} configs)"
for entry in "${ENTRIES[@]}"; do
  # 用 | 把一列切成 6 個變數
  IFS='|' read -r config label n seed ckpt kind <<< "$entry"
  dir=$S5/$config
  if [ -f $dir/DONE ]; then continue; fi
  if [ -f $S5/STOP ]; then log "STOP 檔存在，不開始：$(cat $S5/STOP)"; exit 1; fi
  mkdir -p $dir
  if [ -d $dir/eval ]; then mv $dir/eval $dir/eval_interrupted_$(date +%s); fi
  while [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) -gt 16384 ]; do
    log "wait: GPU used > 16 GB before $config"
    sleep 60
  done

  # 評估指令（bash 陣列：每個元素是一個參數，含空格的參數也不會被拆開）
  if [ $kind = xvla ]; then
    eval_cmd=(python course_ml/train_vla/s5_eval_frame0_fixed_xvla.py --policy.path=$ckpt "$RENAME_XVLA")
  else
    eval_cmd=(python course_ml/train_vla/s5_eval_frame0_fixed.py --policy.path=$ckpt "$RENAME_SMOLVLA")
  fi
  eval_cmd+=(--env.type=metaworld --env.task=$TASKS --eval.n_episodes=20 --eval.batch_size=5
             --seed=1000 --policy.device=cuda --output_dir=$dir/eval)

  # 完整指令：每個參數用單引號括起來，在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後可以直接複製重跑
  echo "HF_HUB_DISABLE_IMPLICIT_TOKEN=1 $(printf "'%s' " "${eval_cmd[@]}")" > $dir/eval_cmd.txt
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits > $dir/eval_baseline.txt
  nvidia-smi >> $dir/eval_baseline.txt
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > $dir/eval_nvsmi.csv &
  sampler=$!
  start=$(date +%s)
  log "start $config"
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "${eval_cmd[@]}" > $dir/eval.log 2>&1
  code=$?
  echo "$start $(date +%s)" > $dir/eval_time.txt
  echo $code > $dir/eval_exit.txt
  kill $sampler
  log "end $config exit=$code"
  if [ $code != 0 ]; then
    echo "$(date '+%F %T') $config 評估失敗（exit $code）：$(grep -v '^\s*$' $dir/eval.log | tail -1 | cut -c1-300)" > $S5/STOP
    log "STOP: $(cat $S5/STOP)"
    exit 1
  fi
  # 每個任務開 5 個環境子行程，10 個任務共 50 個；每個子行程第一次 reset 時印一行，少於 50 代表修正沒有套用到全部
  n_fix=$(grep -c "\[s5\] frame-0 fix active" $dir/eval.log)
  if [ $n_fix -lt 50 ]; then
    echo "$(date '+%F %T') $config 只有 $n_fix 個環境子行程套用第 0 幀修正（應為 50）" > $S5/STOP
    log "STOP: $(cat $S5/STOP)"
    exit 1
  fi

  cp -p $dir/eval/eval_info.json course_ml/results/eval_raw_s5/$config.json
  python course_ml/train_vla/s1_eval_to_csv.py course_ml/results/eval_raw_s5/$config.json $label $n $seed "frame0_fixed" course_ml/results/S5_runs.csv
  touch $dir/DONE
  log "done $config (frame-0 fix in $n_fix env processes)"
done
log "queue finished"
