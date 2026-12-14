# S4 佇列（課程專題支線，機器 A）：X-VLA 從 lerobot/xvla-base 微調，CLAUDE.md §5 的官方建議設定，batch size 8
# 由 s_queue.sh 在 S3 之後呼叫（沿用它的鎖）。單獨重跑：
#   tmux new-session -d -s s_queue "bash ~/vla-bringup/course_ml/train_vla/s4_queue.sh >> ~/vla-bringup/course_ml/outputs/s/queue_console.log 2>&1"
# 輸入清單照 K5 的做法：course_ml/outputs/xvla_base_mw 是 xvla-base 的複製，只把 input_features 改成一台相機與 4 維狀態（make_xvla_base_mw.py）
# 步驟：(1) 等另一個視窗沒在用 GPU，跑 2,000 步量 steps/s 與 max_memory_reserved（超出 24 GB 就停），再用 reach-v3 5 集確認評估指令（不算結果）
#       (2) xvla_steps.py 照 R2 的規則算步數  (3) 9 個設定；第一個（N=50、seed 1000）10 個任務合計成功率低於 10% 就停
# 評估用 xvla_eval_fp32.py：lerobot-eval 加上把 bfloat16 動作轉成 float32（原本在 action.to("cpu").numpy() 出錯；使用者 2026-12-14 決定）

source ~/vla-bringup/course_ml/train_vla/s_lib.sh

RENAME_X='--rename_map={"observation.image": "observation.images.image"}'
XVLA_ARGS="--policy.path=course_ml/outputs/xvla_base_mw --policy.dtype=bfloat16 --policy.action_mode=auto --policy.freeze_vision_encoder=false --policy.freeze_language_encoder=false --policy.train_policy_transformer=true --policy.train_soft_prompts=true"
XVLA_COMMON="--batch_size=8 --log_freq=100 --policy.device=cuda --policy.push_to_hub=false --trackio.enable=false"

if [ ! -f course_ml/outputs/xvla_base_mw/config.json ]; then stop "找不到 course_ml/outputs/xvla_base_mw（先跑 make_xvla_base_mw.py）"; fi
log "S4 start (pid $$)"

# (1) 2,000 步量測（N=50、seed 1000）
m=$S/xvla_2000
mkdir -p $m
if [ ! -f $m/TRAIN_DONE ]; then
  for attempt in 1 2; do
    # 量的時候另一個視窗不能在評估：每 30 秒看一次 nvidia-smi，連續 4 次（約 2 分鐘）都低於 1,500 MiB 才開始；最多等 6 小時
    idle=0
    waited=0
    while [ $idle -lt 4 ]; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      if [ $used -lt 1500 ]; then idle=$((idle + 1)); else idle=0; fi
      if [ $waited -gt 21600 ]; then stop "S4 量測前等了 6 小時，GPU 一直有別的程式在用（${used} MiB）"; fi
      sleep 30
      waited=$((waited + 30))
    done
    echo "量測第 $attempt 次開始前：GPU 閒置約 2 分鐘（${used} MiB）；tmux：$(tmux ls 2>&1 | tr '\n' ' ')" >> $m/note.txt
    log "S4 measure attempt $attempt: GPU idle (${used} MiB); tmux: $(tmux ls 2>&1 | tr '\n' ' ')"
    if [ -d $m/train ]; then
      moved=train_attempt_$(date +%s)
      mv $m/train $m/$moved
      mv $m/train.log $m/$moved.log
    fi
    run_job $m train python scripts/train_with_mem.py $XVLA_ARGS "$RENAME_X" $DATA $XVLA_COMMON \
      --steps=2000 --seed=1000 --output_dir=$m/train --job_name=xvla_2000
    python course_ml/train_vla/r_train_summary.py $m || stop "S4 量測（X-VLA 2,000 步）出現 NaN 或 loss 沒有下降"
    # 量測中有沒有別的程式也在用 GPU：nvidia-smi 峰值 − 基準 − 這個程序的 max_memory_reserved。自己的額外用量約 0.5 GB（A4、K5），超過 1.6 GB 就當作有
    extra=$(python -c "import json, sys; s = json.load(open(sys.argv[1])); print(int(s['nvsmi_peak_mib'] - s['nvsmi_baseline_mib'] - s['max_memory_reserved_gib'] * 1024))" $m/train_summary.json)
    if [ $extra -lt 1600 ]; then break; fi
    echo "量測第 $attempt 次：nvidia-smi 峰值比基準加 max_memory_reserved 多 ${extra} MiB，可能有別的程式同時在用 GPU" >> $m/note.txt
    if [ $attempt = 2 ]; then log "S4 量測兩次都可能有別的程式同時在用 GPU，用第 2 次的數字（見 $m/note.txt）"; fi
  done
  over=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['max_memory_reserved_gib'] > 24)" $m/train_summary.json)
  if [ $over = True ]; then stop "S4 量測：max_memory_reserved 超出 24 GB（$(cat $m/train_summary.json | tr '\n' ' ')）"; fi
  touch $m/TRAIN_DONE
fi
# 只確認評估指令吃得下 X-VLA 的 checkpoint：reach-v3 跑 5 集，不算進結果
if [ ! -f $m/EVAL_DONE ]; then
  if [ -d $m/eval ]; then mv $m/eval $m/eval_interrupted_$(date +%s); fi
  run_job $m eval python course_ml/train_vla/xvla_eval_fp32.py --policy.path=$m/train/checkpoints/last/pretrained_model "$RENAME_X" \
    --env.type=metaworld --env.task=reach-v3 --eval.n_episodes=5 --eval.batch_size=5 --seed=1000 --policy.device=cuda --output_dir=$m/eval
  touch $m/EVAL_DONE
  rm -rf $m/train/checkpoints/*/training_state
fi
if [ ! -f $S/xvla_steps.txt ]; then
  python course_ml/train_vla/xvla_steps.py || stop "S4 算不出 X-VLA 的步數"
  python course_ml/train_vla/s_progress.py > /dev/null
  git add $RESULTS
  git commit -q -m "課程專題 S4：X-VLA 正式步數 $(cat $S/xvla_steps.txt)" -- $RESULTS || log "commit failed (S4 steps)"
fi
steps=$(cat $S/xvla_steps.txt)

# (3) 9 個設定：seed 1000 的 N=50、10、25 → seed 1001 → seed 1002
for seed in 1000 1001 1002; do
  for n in 50 10 25; do
    config=xvla_n${n}_s$seed
    dir=$S/$config
    if [ -f $dir/DONE ]; then continue; fi
    mkdir -p $dir
    train_cmd=(python scripts/train_with_mem.py $XVLA_ARGS "$RENAME_X" $DATA)
    if [ $n != 50 ]; then train_cmd+=("--dataset.episodes=$(python course_ml/train_vla/r_episodes.py $n)"); fi
    train_cmd+=($XVLA_COMMON --steps=$steps --save_freq=10000 --seed=$seed --output_dir=$dir/train --job_name=$config)

    if [ ! -f $dir/TRAIN_DONE ]; then
      if [ -d $dir/train ]; then
        moved=train_interrupted_$(date +%s)
        mv $dir/train $dir/$moved
        mv $dir/train.log $dir/$moved.log
        echo "訓練曾中斷（舊的輸出在 $moved），整個重訓" >> $dir/note.txt
      fi
      run_job $dir train "${train_cmd[@]}"
      python course_ml/train_vla/r_train_summary.py $dir || stop "$config 訓練出現 NaN 或 loss 沒有下降：$(cat $dir/train_summary.json)"
      touch $dir/TRAIN_DONE
    fi

    if [ ! -f $dir/EVAL_DONE ]; then
      if [ -d $dir/eval ]; then mv $dir/eval $dir/eval_interrupted_$(date +%s); fi
      # lerobot-eval 會用命令列的 rename_map 蓋掉 checkpoint 裡存的（K6），要再給一次
      run_job $dir eval python course_ml/train_vla/xvla_eval_fp32.py --policy.path=$dir/train/checkpoints/last/pretrained_model "$RENAME_X" $EVAL_ARGS --output_dir=$dir/eval
      touch $dir/EVAL_DONE
    fi

    python course_ml/train_vla/eval_to_runs.py $dir/eval/eval_info.json xvla $n $seed "$(cat $dir/note.txt 2> /dev/null | tr '\n' ' ')"

    # 第一個設定的檢查：10 個任務合計 200 集，成功率低於 10%（少於 20 集）就停。使用者決定照跑時，建立 course_ml/outputs/s/S4_LOW_OK 再重跑
    if [ $config = xvla_n50_s1000 ]; then
      total=$(python -c "import json, sys; info = json.load(open(sys.argv[1])); print(sum(t['n_success'] for t in info['per_task']))" $dir/eval/eval_info.json)
      log "S4 first config check: $total / 200"
      if [ $total -lt 20 ] && [ ! -f $S/S4_LOW_OK ]; then stop "S4 第一個設定（X-VLA N=50 seed 1000）10 個任務合計成功 $total／200，低於 10%"; fi
    fi

    # 只留最後的 pretrained_model：刪掉中途的 checkpoint，以及最後一個的 training_state（同 R3）
    last_step=$(basename $(readlink $dir/train/checkpoints/last))
    if [ ! -d $dir/train/checkpoints/$last_step/pretrained_model ]; then stop "$config 找不到最後的 checkpoint，不清理"; fi
    for ckpt in $dir/train/checkpoints/*; do
      if [ $(basename $ckpt) != last ] && [ $(basename $ckpt) != $last_step ]; then rm -rf $ckpt; fi
    done
    rm -rf $dir/train/checkpoints/$last_step/training_state

    touch $dir/DONE
    python course_ml/train_vla/s_progress.py > /dev/null
    git add $RESULTS
    git commit -q -m "課程專題 S4：$config 完成" -- $RESULTS || log "commit failed ($config)"
    log "done $config"
  done
done
log "S4 finished"
