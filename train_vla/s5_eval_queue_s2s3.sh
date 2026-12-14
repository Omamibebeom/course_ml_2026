# S5 延伸（課程專題支線，機器 A）：用第 0 幀修正版重評 S2、S3 的 12 個 checkpoint，另加 R 的 smolvla N=10 三個當對照
# 2026-12-14 使用者在訓練視窗同意，由訓練視窗轉來的請求；評估旗標照抄每個設定原本的 eval*_cmd.txt，只把 lerobot-eval 換成 s5_eval_frame0_fixed.py
# 用法：tmux new-session -d -s s5_eval2 "bash ~/vla-bringup/course_ml/train_vla/s5_eval_queue_s2s3.sh >> ~/vla-bringup/course_ml/outputs/s5/queue_s2s3_console.log 2>&1"
#   看進度：tail -f ~/vla-bringup/course_ml/outputs/s5/queue_s2s3.log
# 續跑：重新執行同一行。有 DONE 的設定跳過；評估中斷的設定整個重跑（舊的 eval/ 改名保留）
# 失敗不重試：寫 course_ml/outputs/s5/STOP（內容是原因）後結束；處理完刪掉 STOP 再重跑（CLAUDE.md §3）
# 只讀 course_ml/outputs/s、course_ml/outputs/r 裡的 checkpoint，輸出都寫在 course_ml/outputs/s5
# 另一個視窗的佇列同時在用 GPU（X-VLA 訓練約 12 GB）；開始前若 GPU 已用超過 16 GB 就每分鐘再看一次

cd ~/vla-bringup
source course_ml/env_mw.sh

S5=course_ml/outputs/s5
S=course_ml/outputs/s
R=course_ml/outputs/r
TASKS=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3
RENAME='--rename_map={"observation.image": "observation.images.camera1"}'
mkdir -p $S5 course_ml/results/eval_raw_s5

# 和 S5 佇列共用同一個鎖：同一時間只能有一個 S5 佇列（flock -n 不等待）
exec 9> $S5/queue.lock
if ! flock -n 9; then echo "另一個 S5 佇列正在跑，結束"; exit 1; fi

log() {
  echo "$(date '+%F %T') $*" | tee -a $S5/queue_s2s3.log
}

# 每一列：設定名稱|model 欄|n_demos|train_seed|checkpoint|要不要 rename_map|note 欄
# S2 的 smolvla_noexpert 原本的評估指令沒有 rename_map（相機 key 直接用資料集的 observation.image），其餘 SmolVLA 都有
ENTRIES=(
  "act_long_f0fix_n50_s1000_049000|act_long_f0fix|50|1000|$S/act_long_n50_s1000/train/checkpoints/049000/pretrained_model|no|steps=49000"
  "act_long_f0fix_n50_s1000_098000|act_long_f0fix|50|1000|$S/act_long_n50_s1000/train/checkpoints/098000/pretrained_model|no|steps=98000"
  "act_long_f0fix_n50_s1000_147000|act_long_f0fix|50|1000|$S/act_long_n50_s1000/train/checkpoints/147000/pretrained_model|no|steps=147000"
  "smolvla_noexpert_f0fix_n50_s1000|smolvla_noexpert_f0fix|50|1000|$S/smolvla_noexpert_n50_s1000/train/checkpoints/last/pretrained_model|no|frame0_fixed"
  "smolvla_noexpert_f0fix_n50_s1001|smolvla_noexpert_f0fix|50|1001|$S/smolvla_noexpert_n50_s1001/train/checkpoints/last/pretrained_model|no|frame0_fixed"
  "smolvla_noexpert_f0fix_n50_s1002|smolvla_noexpert_f0fix|50|1002|$S/smolvla_noexpert_n50_s1002/train/checkpoints/last/pretrained_model|no|frame0_fixed"
  "smolvla_long_f0fix_n50_s1000_020000|smolvla_long_f0fix|50|1000|$S/smolvla_long_n50_s1000/train/checkpoints/020000/pretrained_model|yes|steps=20000"
  "smolvla_long_f0fix_n50_s1000_040000|smolvla_long_f0fix|50|1000|$S/smolvla_long_n50_s1000/train/checkpoints/040000/pretrained_model|yes|steps=40000"
  "smolvla_long_f0fix_n50_s1000_060000|smolvla_long_f0fix|50|1000|$S/smolvla_long_n50_s1000/train/checkpoints/060000/pretrained_model|yes|steps=60000"
  "smolvla_noexpert_f0fix_n10_s1000|smolvla_noexpert_f0fix|10|1000|$S/smolvla_noexpert_n10_s1000/train/checkpoints/last/pretrained_model|no|frame0_fixed"
  "smolvla_f0fix_n10_s1000|smolvla_f0fix|10|1000|$R/smolvla_n10_s1000/train/checkpoints/last/pretrained_model|yes|frame0_fixed"
  "smolvla_noexpert_f0fix_n10_s1001|smolvla_noexpert_f0fix|10|1001|$S/smolvla_noexpert_n10_s1001/train/checkpoints/last/pretrained_model|no|frame0_fixed"
  "smolvla_f0fix_n10_s1001|smolvla_f0fix|10|1001|$R/smolvla_n10_s1001/train/checkpoints/last/pretrained_model|yes|frame0_fixed"
  "smolvla_noexpert_f0fix_n10_s1002|smolvla_noexpert_f0fix|10|1002|$S/smolvla_noexpert_n10_s1002/train/checkpoints/last/pretrained_model|no|frame0_fixed"
  "smolvla_f0fix_n10_s1002|smolvla_f0fix|10|1002|$R/smolvla_n10_s1002/train/checkpoints/last/pretrained_model|yes|frame0_fixed"
)

log "queue start (pid $$, ${#ENTRIES[@]} configs)"
for entry in "${ENTRIES[@]}"; do
  # 用 | 把一列切成 7 個變數
  IFS='|' read -r config label n seed ckpt rename note <<< "$entry"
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
  eval_cmd=(python course_ml/train_vla/s5_eval_frame0_fixed.py --policy.path=$ckpt)
  if [ $rename = yes ]; then eval_cmd+=("$RENAME"); fi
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
  python course_ml/train_vla/s1_eval_to_csv.py course_ml/results/eval_raw_s5/$config.json $label $n $seed "$note" course_ml/results/S5_runs.csv
  touch $dir/DONE
  log "done $config (frame-0 fix in $n_fix env processes)"
done
log "queue finished"
