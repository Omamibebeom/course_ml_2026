# S5 延伸（課程專題支線，機器 A）：用第 0 幀修正版重評 R 的 ACT N=10、N=25 × seed 1000–1002（6 個）
# 2026-12-15 使用者在評估視窗同意用第 0 幀修正版重評，並要兩個視窗一人做一個選項：評估視窗做 X-VLA 9 個 + R 的 SmolVLA N=25 三個，這支（訓練視窗）做 R 的 ACT 6 個
# 評估旗標照抄 R 的 eval_cmd.txt（ACT 沒有 rename_map、n_action_steps 不覆寫），只把 lerobot-eval 換成 s5_eval_frame0_fixed.py；結構照抄 s5_eval_queue_s2s3.sh
# 用法：tmux new-session -d -s s5_eval_act "bash ~/vla-bringup/course_ml/train_vla/s5_eval_queue_act.sh >> ~/vla-bringup/course_ml/outputs/s5/queue_act_console.log 2>&1"
#   看進度：tail -f ~/vla-bringup/course_ml/outputs/s5/queue_act.log
# 續跑：重新執行同一行。有 DONE 的設定跳過；評估中斷的設定整個重跑（舊的 eval/ 改名保留）
# 失敗不重試：寫 course_ml/outputs/s5/STOP_act（內容是原因）後結束；處理完刪掉 STOP_act 再重跑（CLAUDE.md §3）
# 和評估視窗的佇列同時跑：鎖、log、STOP 都用 _act 結尾的檔名，不碰它的 queue.lock、STOP；不寫 S5_runs.csv（評估視窗之後一起寫）
# 數字另寫一份 course_ml/outputs/s5/act_f0fix_runs.csv（欄位同 runs.csv，不進 git），只給訓練視窗寫報告用
# GPU：評估視窗的 X-VLA 評估連同基準約 3.2 GB；開始前 GPU 已用超過 8 GB 就停（S 階段的 5 GB 是對「另一個視窗約 2 GB」定的）
# 兩個評估同時跑會互搶 CPU，這次的評估時間不和之前比較

cd ~/vla-bringup
source course_ml/env_mw.sh

S5=course_ml/outputs/s5
R=course_ml/outputs/r
TASKS=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3
mkdir -p $S5 course_ml/results/eval_raw_s5

# 自己的鎖：同一時間只能有一個這支佇列（flock -n 不等待）
exec 9> $S5/queue_act.lock
if ! flock -n 9; then echo "另一個 ACT 重評佇列正在跑，結束"; exit 1; fi

log() {
  echo "$(date '+%F %T') $*" | tee -a $S5/queue_act.log
}

log "queue start (pid $$)"
for seed in 1000 1001 1002; do
  for n in 10 25; do
    config=act_f0fix_n${n}_s${seed}
    dir=$S5/$config
    ckpt=$R/act_n${n}_s${seed}/train/checkpoints/last/pretrained_model
    if [ -f $dir/DONE ]; then continue; fi
    if [ -f $S5/STOP_act ]; then log "STOP_act 檔存在，不開始：$(cat $S5/STOP_act)"; exit 1; fi
    mkdir -p $dir
    if [ -d $dir/eval ]; then mv $dir/eval $dir/eval_interrupted_$(date +%s); fi
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ $used -gt 8192 ]; then
      echo "$(date '+%F %T') $config 開始前 GPU 已用 $used MiB（門檻 8192）" > $S5/STOP_act
      log "STOP: $(cat $S5/STOP_act)"
      exit 1
    fi

    # 評估指令（bash 陣列：每個元素是一個參數）
    eval_cmd=(python course_ml/train_vla/s5_eval_frame0_fixed.py --policy.path=$ckpt
              --env.type=metaworld --env.task=$TASKS --eval.n_episodes=20 --eval.batch_size=5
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
      echo "$(date '+%F %T') $config 評估失敗（exit $code）：$(grep -v '^\s*$' $dir/eval.log | tail -1 | cut -c1-300)" > $S5/STOP_act
      log "STOP: $(cat $S5/STOP_act)"
      exit 1
    fi
    # 每個任務開 5 個環境子行程，10 個任務共 50 個；每個子行程第一次 reset 時印一行，少於 50 代表修正沒有套用到全部
    n_fix=$(grep -c "\[s5\] frame-0 fix active" $dir/eval.log)
    if [ $n_fix -lt 50 ]; then
      echo "$(date '+%F %T') $config 只有 $n_fix 個環境子行程套用第 0 幀修正（應為 50）" > $S5/STOP_act
      log "STOP: $(cat $S5/STOP_act)"
      exit 1
    fi

    cp -p $dir/eval/eval_info.json course_ml/results/eval_raw_s5/$config.json
    python course_ml/train_vla/s1_eval_to_csv.py course_ml/results/eval_raw_s5/$config.json act_f0fix $n $seed frame0_fixed $S5/act_f0fix_runs.csv
    # 成功集數／集數，從 eval_info.json 的 per_task 加總
    ok=$(python -c "import json, sys; t = json.load(open(sys.argv[1]))['per_task']; print(sum(x['n_success'] for x in t), '/', sum(x['n_episodes'] for x in t))" $dir/eval/eval_info.json)
    touch $dir/DONE
    log "done $config (frame-0 fix in $n_fix env processes; success $ok)"
  done
done
log "queue finished"
