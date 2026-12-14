#!/bin/bash
# 跑一個訓練工作：等 GPU 空出來 → 訓練（失敗就整個重跑一次，不重試第二次；CLAUDE.md §8）→ 檢查 loss → 離線驗證
#                 → 刪掉中間 checkpoint 的 optimizer 狀態（只在接續訓練時用得到）省空間
# 用法：bash run_job.sh <GPU 編號> <名稱> <資料集 jetarm|so101> <模型 xvla|smolvla|act> <N> <seed> <步數或 auto>
#   步數 auto（X-VLA、ACT 用）：步數 = 20000 × 該模型速度 ÷ SmolVLA 速度，讓訓練時間和 SmolVLA 20,000 步一樣長
#   （課程的「步數對齊時間」原則，在機器 B、各資料集上重算）；速度取自同一個資料集的煙霧測試
#   results/smoke_<資料集>_<模型>.train.json 與 results/smoke_<資料集>_smolvla.train.json
# 產出：logs/<名稱>.log（訓練）、.cmd（完整指令）、.vram.csv（每秒顯存 MiB 與 GPU 忙碌度 %）、.eval.log
#       results/<名稱>.train.json、.eval.json、.steps、.status（ok／train_check_failed／eval_failed／failed_twice）
W=$HOME/hong-vla-work/jetarm_ml
source $W/env_b.sh
cd $W
gpu=$1; name=$2; data=$3; policy=$4; n=$5; seed=$6; steps=$7
L=$W/logs
export HIP_VISIBLE_DEVICES=$gpu
card=$(python gpu_card.py $gpu)
D=/sys/class/drm/$card/device

# SO-101 的合併資料集還沒準備好就等（每 30 秒看一次，最多 2 小時）
if [ $data = so101 ]; then
  for k in $(seq 240); do [ -e $W/datasets/so101_rc5/.ready ] && break; sleep 30; done
  if [ ! -e $W/datasets/so101_rc5/.ready ]; then echo "[$name] so101 dataset not ready"; echo failed_twice > results/$name.status; exit 1; fi
fi

if [ $steps = auto ]; then
  for k in $(seq 120); do
    [ -s results/smoke_${data}_${policy}.train.json ] && [ -s results/smoke_${data}_smolvla.train.json ] && break
    sleep 30
  done
  steps=$(python - $data $policy <<'PY'
import json, sys
d, p = sys.argv[1], sys.argv[2]
try:
    x = json.load(open(f"results/smoke_{d}_{p}.train.json"))["steps_per_s"]
    s = json.load(open(f"results/smoke_{d}_smolvla.train.json"))["steps_per_s"]
    print(int(round(20000 * x / s / 1000.0)) * 1000)
except Exception:
    print({"xvla": 10000, "act": 49000}.get(p, 20000))   # 讀不到煙霧測試時的保底值
PY
)
fi
echo $steps > results/$name.steps

# 別人正在用這張卡（顯存超過 1 GiB）就先等，每分鐘看一次
while [ $(( $(cat $D/mem_info_vram_used) / 1048576 )) -gt 1024 ]; do
  echo "[$name] $(date '+%F %T') gpu$gpu has $(( $(cat $D/mem_info_vram_used) / 1048576 )) MiB in use, waiting"
  sleep 60
done

episodes=$(python episodes.py $data $n)
args=(--dataset.episodes="$episodes" --steps=$steps --seed=$seed --log_freq=100 --save_freq=10000 --num_workers=8
      --dataset.video_backend=pyav --policy.device=cuda --policy.push_to_hub=false --trackio.enable=false
      --output_dir=$W/outputs/$name --job_name=$name)
if [ $data = jetarm ]; then
  args+=(--dataset.repo_id=DevanshL/jetarm_color_sort)
else
  args+=(--dataset.repo_id=local/so101_rc5 --dataset.root=$W/datasets/so101_rc5)
fi
case $policy in
  xvla)
    # 機器 B 的 MIOpen 卷積反向計算在 bf16 會算出 NaN（2026-12-14 用 autograd 異常偵測確認是 ConvolutionBackward0），
    # 所以 X-VLA 關掉 cuDNN／MIOpen，卷積改用 PyTorch 內建實作（梯度範數和 float32 一致，速度也較快）
    export NO_CUDNN=1
    # 官方微調參數（CLAUDE.md §5）；batch 8（課程 S4）
    args+=(--policy.path=lerobot/xvla-base --batch_size=8 --policy.dtype=bfloat16 --policy.action_mode=auto
           --policy.freeze_vision_encoder=false --policy.freeze_language_encoder=false
           --policy.train_policy_transformer=true --policy.train_soft_prompts=true)
    if [ $data = jetarm ]; then
      args+=(--rename_map='{"observation.images.camera1": "observation.images.image"}')
    else
      args+=(--rename_map='{"observation.images.front": "observation.images.image", "observation.images.wrist": "observation.images.image2"}')
    fi ;;
  smolvla)
    args+=(--policy.path=$W/bases/smolvla_base_$data --batch_size=16)
    if [ $data = so101 ]; then
      args+=(--rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}')
    fi ;;
  act)
    args+=(--policy.type=act --batch_size=16) ;;
esac

run_train() {
  echo "[$name] $(date '+%F %T') start on gpu$gpu ($card) | steps $steps | episodes $episodes"
  printf '%q ' python train_with_mem.py "${args[@]}" > $L/$name.cmd
  rm -f $L/$name.vram.csv
  ( while true; do echo "$(date +%T), $(( $(cat $D/mem_info_vram_used) / 1048576 )), $(cat $D/gpu_busy_percent 2>/dev/null)" >> $L/$name.vram.csv; sleep 1; done ) &
  sampler=$!
  python train_with_mem.py "${args[@]}" > $L/$name.log 2>&1
  rc=$?
  kill $sampler
  echo "[$name] $(date '+%F %T') training exit code $rc"
  return $rc
}

if ! run_train; then
  rm -rf $W/outputs/$name.fail1
  mv $W/outputs/$name $W/outputs/$name.fail1 2>/dev/null
  mv $L/$name.log $L/$name.fail1.log
  echo "[$name] retrying once"
  if ! run_train; then
    echo failed_twice > results/$name.status
    exit 1
  fi
fi

python train_check.py $L/$name.log 100 > results/$name.train.json
check_rc=$?
last=$(ls -d $W/outputs/$name/checkpoints/[0-9]* | sort | tail -n 1)
python offline_eval.py $last/pretrained_model $data results/$name.eval.json > $L/$name.eval.log 2>&1
eval_rc=$?
for c in $(ls -d $W/outputs/$name/checkpoints/[0-9]* | sort | head -n -1); do rm -rf $c/training_state; done
if [ $check_rc -ne 0 ]; then echo train_check_failed > results/$name.status
elif [ $eval_rc -ne 0 ]; then echo eval_failed > results/$name.status
else echo ok > results/$name.status; fi
echo "[$name] $(date '+%F %T') finished: $(cat results/$name.status)"
