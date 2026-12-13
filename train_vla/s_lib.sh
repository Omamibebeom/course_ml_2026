# S 階段佇列共用的設定與函式（課程專題支線，機器 A）：s_queue.sh、s4_queue.sh 開頭都 source 這個檔
# 和 R 階段（r_queue.sh）相同，只改兩點：
#   別的程式佔用 GPU 的停止門檻由 2 GB 改成 5 GB（另一個 Claude Code 視窗的評估約用 2 GB）；檔案放在 course_ml/outputs/s/
# 停止條件成立時寫 course_ml/outputs/s/STOP（內容是原因）、更新 S_progress.md 後結束；STOP 存在時不開始任何工作，處理完刪掉再重跑

cd ~/vla-bringup
source course_ml/env_mw.sh

S=course_ml/outputs/s
R=course_ml/outputs/r
DATA="--dataset.repo_id=local/metaworld_r10_clip --dataset.root=$R/dataset"
TASKS=reach-v3,button-press-v3,drawer-open-v3,door-open-v3,bin-picking-v3,hammer-v3,box-close-v3,pick-place-v3,assembly-v3,shelf-place-v3
RENAME='--rename_map={"observation.image": "observation.images.camera1"}'
# ACT 與 noexpert 只吃影像和 4 維狀態。不寫的話，policies/factory.py 會從資料集把 39 維的 observation.environment_state 也加進輸入
ACT_FEATURES='--policy.input_features={"observation.image": {"type": "VISUAL", "shape": [3, 480, 480]}, "observation.state": {"type": "STATE", "shape": [4]}}'
NOEXP_FEATURES='--policy.input_features={"observation.state": {"type": "STATE", "shape": [4]}, "observation.image": {"type": "VISUAL", "shape": [3, 480, 480]}}'
COMMON="--batch_size=16 --log_freq=100 --policy.device=cuda --policy.push_to_hub=false --trackio.enable=false"
EVAL_ARGS="--env.type=metaworld --env.task=$TASKS --eval.n_episodes=20 --eval.batch_size=5 --seed=1000 --policy.device=cuda"
RESULTS="course_ml/results/runs.csv course_ml/results/S_configs.csv course_ml/results/S_progress.md"
GPU_LIMIT_MIB=5120

mkdir -p $S
# 同一時間只能有一個 S 佇列（flock -n 不等待）。s_queue.sh 呼叫 s4_queue.sh 時，子程序沿用父程序的鎖（S_QUEUE_LOCKED=1）
if [ -z "$S_QUEUE_LOCKED" ]; then
  exec 9> $S/queue.lock
  if ! flock -n 9; then echo "另一個 S 佇列正在跑，結束"; exit 1; fi
  export S_QUEUE_LOCKED=1
fi

log() {
  echo "$(date '+%F %T') $*" | tee -a $S/queue.log
}

stop() {   # 停止條件：寫下原因、更新 S_progress.md、結束佇列
  echo "$(date '+%F %T') $*" > $S/STOP
  log "STOP: $*"
  python course_ml/train_vla/s_progress.py > /dev/null
  exit 1
}

run_job() {   # 用法：run_job <資料夾> <名稱> <指令與參數...>（和 r_queue.sh 的 run_job 相同，只差 GPU 門檻與 progress 腳本）
  # 開始前檢查停止條件（STOP 檔、C 槽空間、別的程式佔用的顯存）；記 nvidia-smi 基準並每 0.5 秒取樣；log、指令、結束碼、時間各存一個檔
  # 失敗時重試一次（第一次的輸出搬到 <名稱>_fail1/ 保留）；I/O error、segfault 不重試；兩次都失敗就停（CLAUDE.md §3）
  local dir=$1 name=$2
  shift 2
  local attempt code last last1=""
  for attempt in 1 2; do
    if [ -f $S/STOP ]; then log "STOP 檔存在，不開始：$(cat $S/STOP)"; exit 1; fi
    local avail_gb=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
    if [ $avail_gb -lt 100 ]; then stop "C 槽可用空間 ${avail_gb} GB，低於 100 GB"; fi
    sleep 10   # 等上一個工作把顯存還回去，基準才準
    local used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ $used_mib -gt $GPU_LIMIT_MIB ]; then stop "$dir $name 開始前 nvidia-smi 顯示 GPU 已用 ${used_mib} MiB：別的程式佔用超過 5 GB"; fi
    # 完整指令：每個參數用單引號括起來，在 ~/vla-bringup 執行 source course_ml/env_mw.sh 之後可以直接複製重跑
    echo "HF_HUB_DISABLE_IMPLICIT_TOKEN=1 $(printf "'%s' " "$@")" > $dir/${name}_cmd.txt
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits > $dir/${name}_baseline.txt
    nvidia-smi >> $dir/${name}_baseline.txt
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > $dir/${name}_nvsmi.csv &
    local sampler=$!
    local start=$(date +%s)
    log "start $dir $name (attempt $attempt)"
    python course_ml/train_vla/s_progress.py > /dev/null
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
