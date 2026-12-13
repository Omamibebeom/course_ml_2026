# R 階段佇列（課程專題支線，機器 A）：照 R3 的順序訓練＋評估 18 個設定，一次只跑一個 GPU 工作
# 用法：tmux new-session -d -s r_queue "bash ~/vla-bringup/course_ml/train_vla/r_queue.sh >> ~/vla-bringup/course_ml/outputs/r/queue_console.log 2>&1"
#   看進度：tail -f ~/vla-bringup/course_ml/outputs/r/queue.log，或看 course_ml/results/R_progress.md
#   queue_console.log 另外留住 bash 自己的錯誤訊息（tmux 視窗在佇列結束時會關掉）
# 續跑：重新執行同一行。有 DONE 的設定直接跳過；訓練中斷的設定整個重訓（舊的 train/ 改名保留），評估中斷的只重跑評估
# 停止條件成立時寫 course_ml/outputs/r/STOP（內容是原因）、更新 R_progress.md 後結束；STOP 存在時不開始任何工作，處理完刪掉再重跑
# 每個設定的檔案在 course_ml/outputs/r/<設定>/：train/、eval/（lerobot 的輸出）、{train,eval}.log、{train,eval}_cmd.txt（完整指令）、
#   *_nvsmi.csv（每 0.5 秒取樣）、*_baseline.txt（開始前的 nvidia-smi）、*_exit.txt、*_time.txt（開始與結束的 date +%s）、note.txt
# R2 在第一個 ACT 設定之前跑（course_ml/outputs/r/r2_act2000/），算出的 ACT 步數存在 course_ml/outputs/r/act_steps.txt

cd ~/vla-bringup
source course_ml/env_mw.sh

R=course_ml/outputs/r
DATA="--dataset.repo_id=local/metaworld_r10_clip --dataset.root=$R/dataset"
TASKS=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3
RENAME='--rename_map={"observation.image": "observation.images.camera1"}'
# ACT 只吃影像和 4 維狀態（和 SmolVLA 相同）。不寫的話，policies/factory.py:340-341 會從資料集把 39 維的
# observation.environment_state 也加進輸入，而模擬器評估時沒有這個欄位
ACT_FEATURES='--policy.input_features={"observation.image": {"type": "VISUAL", "shape": [3, 480, 480]}, "observation.state": {"type": "STATE", "shape": [4]}}'
COMMON="--batch_size=16 --log_freq=100 --policy.device=cuda --policy.push_to_hub=false --trackio.enable=false"
RESULTS="course_ml/results/runs.csv course_ml/results/R_configs.csv course_ml/results/R_progress.md"

# 同一時間只能有一個佇列在跑：拿不到鎖就結束（flock -n 不等待）
exec 9> $R/queue.lock
if ! flock -n 9; then echo "另一個佇列正在跑，結束"; exit 1; fi

log() {
  echo "$(date '+%F %T') $*" | tee -a $R/queue.log
}

stop() {   # 停止條件：寫下原因、更新 R_progress.md、結束佇列
  echo "$(date '+%F %T') $*" > $R/STOP
  log "STOP: $*"
  python course_ml/train_vla/r_progress.py > /dev/null
  exit 1
}

run_job() {   # 用法：run_job <資料夾> <train 或 eval> <指令與參數...>
  # 開始前檢查停止條件（STOP 檔、C 槽空間、別的程式佔用的顯存）；記 nvidia-smi 基準並每 0.5 秒取樣；log、指令、結束碼、時間各存一個檔
  # 失敗時重試一次（第一次的輸出搬到 <名稱>_fail1/ 保留）；I/O error、segfault 不重試；兩次都失敗就停（CLAUDE.md §3）
  local dir=$1 name=$2
  shift 2
  local attempt code last last1=""
  for attempt in 1 2; do
    if [ -f $R/STOP ]; then log "STOP 檔存在，不開始：$(cat $R/STOP)"; exit 1; fi
    local avail_gb=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
    if [ $avail_gb -lt 100 ]; then stop "C 槽可用空間 ${avail_gb} GB，低於 100 GB"; fi
    sleep 10   # 等上一個工作把顯存還回去，基準才準
    local used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ $used_mib -gt 2048 ]; then stop "$dir $name 開始前 nvidia-smi 顯示 GPU 已用 ${used_mib} MiB：別的程式佔用超過 2 GB"; fi
    # 完整指令：每個參數用單引號括起來，在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後可以直接複製重跑
    echo "HF_HUB_DISABLE_IMPLICIT_TOKEN=1 $(printf "'%s' " "$@")" > $dir/${name}_cmd.txt
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits > $dir/${name}_baseline.txt
    nvidia-smi >> $dir/${name}_baseline.txt
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > $dir/${name}_nvsmi.csv &
    local sampler=$!
    local start=$(date +%s)
    log "start $dir $name (attempt $attempt)"
    python course_ml/train_vla/r_progress.py > /dev/null
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 "$@" > $dir/$name.log 2>&1
    code=$?
    echo "$start $(date +%s)" > $dir/${name}_time.txt
    echo $code > $dir/${name}_exit.txt
    kill $sampler
    log "end $dir $name exit=$code"
    if [ $code = 0 ]; then return 0; fi
    last=$(grep -v '^\s*$' $dir/$name.log | tail -1 | cut -c1-300)
    if [ $code = 139 ] || [ $code = 135 ] || grep -q -i -E "input/output error|segmentation fault|bus error" $dir/$name.log; then
      stop "$dir $name：I/O error 或 segfault（exit $code）：$last"
    fi
    if [ $attempt = 2 ]; then
      stop "$dir $name 重試後仍失敗（exit $code）。第 1 次：$last1 ／ 第 2 次：$last"
    fi
    last1=$last
    mkdir -p $dir/${name}_fail1
    mv $dir/$name $dir/$name.log $dir/${name}_*.csv $dir/${name}_*.txt $dir/${name}_fail1/ 2> /dev/null
    echo "$name 第 1 次失敗（exit $code）：$last；重試一次" >> $dir/note.txt
  done
}

log "queue start (pid $$)"
for seed in 1000 1001 1002; do
  for job in smolvla_n50 act_n50 smolvla_n10 smolvla_n25 act_n10 act_n25; do
    config=${job}_s$seed
    dir=$R/$config
    if [ -f $dir/DONE ]; then continue; fi
    mkdir -p $dir
    model=${job%_n*}   # smolvla_n50 → smolvla（去掉 _n 之後的部分）
    n=${job#*_n}       # smolvla_n50 → 50（去掉 _n 之前的部分）

    # R2：第一個 ACT 設定之前，先用 ACT、N=50 跑 2,000 步量速度與記憶體，算出 ACT 的正式步數
    if [ $model = act ] && [ ! -f $R/act_steps.txt ]; then
      r2=$R/r2_act2000
      mkdir -p $r2
      if [ ! -f $r2/TRAIN_DONE ]; then
        if [ -d $r2/train ]; then mv $r2/train $r2/train_interrupted_$(date +%s); fi
        run_job $r2 train python scripts/train_with_mem.py --policy.type=act "$ACT_FEATURES" $DATA $COMMON \
          --steps=2000 --seed=1000 --output_dir=$r2/train --job_name=r2_act2000
        python course_ml/train_vla/r_train_summary.py $r2 || stop "R2（ACT 2,000 步）出現 NaN 或 loss 沒有下降"
        touch $r2/TRAIN_DONE
      fi
      # 只確認評估指令吃得下 ACT 的 checkpoint：reach-v3 跑 5 集，不算進結果
      if [ ! -f $r2/EVAL_DONE ]; then
        if [ -d $r2/eval ]; then mv $r2/eval $r2/eval_interrupted_$(date +%s); fi
        run_job $r2 eval lerobot-eval --policy.path=$r2/train/checkpoints/last/pretrained_model \
          --env.type=metaworld --env.task=reach-v3 --eval.n_episodes=5 --eval.batch_size=5 --seed=1000 \
          --policy.device=cuda --output_dir=$r2/eval
        touch $r2/EVAL_DONE
      fi
      python course_ml/train_vla/r_act_steps.py || stop "R2 算不出 ACT 的步數"
      python course_ml/train_vla/r_progress.py > /dev/null
      git add $RESULTS
      git commit -q -m "課程專題 R2：ACT 正式步數 $(cat $R/act_steps.txt)" -- $RESULTS || log "commit failed (R2)"
    fi

    # 這個設定的訓練指令（bash 陣列：每個元素是一個參數，含空格的參數也不會被拆開）
    if [ $model = smolvla ]; then
      steps=20000
      train_cmd=(python scripts/train_with_mem.py --policy.path=course_ml/outputs/smolvla_base_mw "$RENAME")
    else
      steps=$(cat $R/act_steps.txt)
      train_cmd=(python scripts/train_with_mem.py --policy.type=act "$ACT_FEATURES")
    fi
    train_cmd+=($DATA)
    if [ $n != 50 ]; then train_cmd+=("--dataset.episodes=$(python course_ml/train_vla/r_episodes.py $n)"); fi
    train_cmd+=($COMMON --steps=$steps --save_freq=10000 --seed=$seed --output_dir=$dir/train --job_name=$config)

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
      eval_cmd=(lerobot-eval --policy.path=$dir/train/checkpoints/last/pretrained_model)
      # lerobot-eval 會用命令列的 rename_map 蓋掉 checkpoint 裡存的（K6），SmolVLA 要再給一次
      if [ $model = smolvla ]; then eval_cmd+=("$RENAME"); fi
      eval_cmd+=(--env.type=metaworld --env.task=$TASKS --eval.n_episodes=20 --eval.batch_size=5 --seed=1000
                 --policy.device=cuda --output_dir=$dir/eval)
      run_job $dir eval "${eval_cmd[@]}"
      touch $dir/EVAL_DONE
    fi

    python course_ml/train_vla/eval_to_runs.py $dir/eval/eval_info.json $model $n $seed "$(cat $dir/note.txt 2> /dev/null | tr '\n' ' ')"

    # R1 的健康檢查：4 個 easy 任務合計 80 集，一集都沒成功就停
    if [ $config = smolvla_n50_s1000 ]; then
      easy=$(python -c "import json, sys; info = json.load(open(sys.argv[1])); print(sum(t['n_success'] for t in info['per_task'] if t['task_group'] in ['reach-v3', 'button-press-v3', 'drawer-open-v3', 'door-open-v3']))" $dir/eval/eval_info.json)
      log "R1 health check: easy-task successes $easy / 80"
      if [ "$easy" = 0 ]; then stop "R1 健康檢查沒過：4 個 easy 任務合計 80 集，成功 0 集"; fi
    fi

    # 只留最後的 pretrained_model：刪掉中途的 checkpoint，以及最後一個的 training_state
    last_step=$(basename $(readlink $dir/train/checkpoints/last))
    if [ ! -d $dir/train/checkpoints/$last_step/pretrained_model ]; then stop "$config 找不到最後的 checkpoint，不清理"; fi
    for ckpt in $dir/train/checkpoints/*; do
      if [ $(basename $ckpt) != last ] && [ $(basename $ckpt) != $last_step ]; then rm -rf $ckpt; fi
    done
    rm -rf $dir/train/checkpoints/$last_step/training_state

    touch $dir/DONE
    python course_ml/train_vla/r_progress.py > /dev/null
    git add $RESULTS
    git commit -q -m "課程專題 R：$config 完成" -- $RESULTS || log "commit failed ($config)"
    log "done $config"
  done
done
log "queue finished"
