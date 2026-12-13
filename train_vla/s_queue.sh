# S 階段佇列（課程專題支線，機器 A）：S2 → S3，最後呼叫 s4_queue.sh（S4 X-VLA）。一次只跑一個 GPU 工作
# 用法：tmux new-session -d -s s_queue "bash ~/vla-bringup/course_ml/train_vla/s_queue.sh >> ~/vla-bringup/course_ml/outputs/s/queue_console.log 2>&1"
#   看進度：tail -f ~/vla-bringup/course_ml/outputs/s/queue.log，或看 course_ml/results/S_progress.md
# 續跑：重新執行同一行。有 DONE 的設定直接跳過；訓練中斷的設定整個重訓（舊的 train/ 改名保留），評估中斷的只重跑那一個評估
# 每個設定的檔案在 course_ml/outputs/s/<設定>/，檔名規則同 r_queue.sh（train/、eval/、{train,eval}.log、*_cmd.txt、*_nvsmi.csv ……）

source ~/vla-bringup/course_ml/train_vla/s_lib.sh

log "queue start (pid $$)"

# S2：SmolVLA 只載入視覺語言模型的權重，動作頭與投影層隨機初始化（--policy.type=smolvla 加 load_vlm_weights=true）
# 另外三個旗標讓設定和 smolvla_base_mw 相同（比對見 course_ml/train_vla/s2_compare.py 與 S2 報告）；
# fresh 初始化不接受 rename_map，所以相機 key 用資料集原本的 observation.image，評估也不用 rename_map（同 ACT）
for seed in 1000 1001 1002; do
  for n in 50 10; do
    config=smolvla_noexpert_n${n}_s$seed
    dir=$S/$config
    if [ -f $dir/DONE ]; then continue; fi
    mkdir -p $dir
    # 這個設定的訓練指令（bash 陣列：每個元素是一個參數，含空格的參數也不會被拆開）
    train_cmd=(python scripts/train_with_mem.py --policy.type=smolvla --policy.load_vlm_weights=true
               --policy.pad_language_to=max_length --policy.prefix_length=0 --policy.num_expert_layers=0
               "$NOEXP_FEATURES" $DATA)
    if [ $n != 50 ]; then train_cmd+=("--dataset.episodes=$(python course_ml/train_vla/r_episodes.py $n)"); fi
    train_cmd+=($COMMON --steps=20000 --save_freq=10000 --seed=$seed --output_dir=$dir/train --job_name=$config)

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
      run_job $dir eval lerobot-eval --policy.path=$dir/train/checkpoints/last/pretrained_model $EVAL_ARGS --output_dir=$dir/eval
      touch $dir/EVAL_DONE
    fi

    python course_ml/train_vla/eval_to_runs.py $dir/eval/eval_info.json smolvla_noexpert $n $seed "$(cat $dir/note.txt 2> /dev/null | tr '\n' ' ')"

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
    git commit -q -m "課程專題 S2：$config 完成" -- $RESULTS || log "commit failed ($config)"
    log "done $config"
  done
done

# S3：N=50、seed 1000 加長訓練。SmolVLA 60,000 步（每 20,000 步存）、ACT 147,000 步（每 49,000 步存），每個 checkpoint 都評估
# 每個 checkpoint 的評估輸出在 <設定>/eval_<步數>/；runs.csv 的 note 寫 steps=<步數>（eval_to_runs.py 用它區分同一設定的不同 checkpoint）
for job in smolvla_long act_long; do
  config=${job}_n50_s1000
  dir=$S/$config
  if [ -f $dir/DONE ]; then continue; fi
  mkdir -p $dir
  if [ $job = smolvla_long ]; then
    train_cmd=(python scripts/train_with_mem.py --policy.path=course_ml/outputs/smolvla_base_mw "$RENAME" $DATA $COMMON
               --steps=60000 --save_freq=20000)
    ckpts="020000 040000 060000"
  else
    train_cmd=(python scripts/train_with_mem.py --policy.type=act "$ACT_FEATURES" $DATA $COMMON
               --steps=147000 --save_freq=49000)
    ckpts="049000 098000 147000"
  fi
  train_cmd+=(--seed=1000 --output_dir=$dir/train --job_name=$config)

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

  for ckpt in $ckpts; do
    if [ ! -d $dir/train/checkpoints/$ckpt/pretrained_model ]; then stop "$config 找不到 checkpoint $ckpt"; fi
    if [ ! -f $dir/EVAL_${ckpt}_DONE ]; then
      if [ -d $dir/eval_$ckpt ]; then mv $dir/eval_$ckpt $dir/eval_${ckpt}_interrupted_$(date +%s); fi
      eval_cmd=(lerobot-eval --policy.path=$dir/train/checkpoints/$ckpt/pretrained_model)
      # lerobot-eval 會用命令列的 rename_map 蓋掉 checkpoint 裡存的（K6），從 smolvla_base_mw 微調的要再給一次
      if [ $job = smolvla_long ]; then eval_cmd+=("$RENAME"); fi
      eval_cmd+=($EVAL_ARGS --output_dir=$dir/eval_$ckpt)
      run_job $dir eval_$ckpt "${eval_cmd[@]}"
      touch $dir/EVAL_${ckpt}_DONE
    fi
    # 10#：把 020000 當十進位讀（開頭的 0 會被 bash 當成八進位）
    python course_ml/train_vla/eval_to_runs.py $dir/eval_$ckpt/eval_info.json $job 50 1000 "steps=$((10#$ckpt)) $(cat $dir/note.txt 2> /dev/null | tr '\n' ' ')"
    python course_ml/train_vla/s_progress.py > /dev/null
    git add $RESULTS
    git commit -q -m "課程專題 S3：$config 第 $((10#$ckpt)) 步評估完成" -- $RESULTS || log "commit failed ($config $ckpt)"
  done

  # 每個 checkpoint 都評估過，pretrained_model 全部保留；只刪 training_state
  rm -rf $dir/train/checkpoints/*/training_state
  touch $dir/DONE
  python course_ml/train_vla/s_progress.py > /dev/null
  git add $RESULTS
  git commit -q -m "課程專題 S3：$config 完成" -- $RESULTS || log "commit failed ($config)"
  log "done $config"
done

# S4：X-VLA（另一支腳本，S2、S3 跑的同時準備；它會沿用這個佇列的鎖）
if [ ! -f course_ml/train_vla/s4_queue.sh ]; then stop "S2、S3 完成，但 S4 的佇列腳本 course_ml/train_vla/s4_queue.sh 還沒準備好"; fi
bash course_ml/train_vla/s4_queue.sh || exit 1
log "queue finished"
