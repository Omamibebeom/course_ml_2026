# K6：用 K5 的 checkpoint 跑 lerobot-eval，2 個任務 × 各 5 集。--eval.batch_size 用 1 和 5 各跑一次，回答「同時跑多個環境」在這台可不可行
# 做法比照 run_k5_smolvla.sh：先記 nvidia-smi 基準，背景每 0.5 秒取樣，log 與結束碼各存一個檔
# 用法：bash course_ml/train_vla/run_k6_eval.sh（會自己 cd 到 repo、載入 course_ml/env_mw.sh；建議放在 tmux 裡跑）

cd ~/vla-bringup
source course_ml/env_mw.sh

out=course_ml/outputs
ckpt=$out/k5_smolvla/checkpoints/002000/pretrained_model

for batch_size in 1 5; do
  name=k6_eval_bs$batch_size
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits > $out/${name}_baseline.txt
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 500 > $out/${name}_nvsmi.csv &
  sampler=$!
  echo "$(date '+%F %T') start $name"
  # --rename_map 要再給一次：lerobot-eval 會用它蓋掉 checkpoint 裡存的改名設定（lerobot_eval.py:874），不給就是空的
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 lerobot-eval \
    --policy.path=$ckpt \
    '--rename_map={"observation.image": "observation.images.camera1"}' \
    --env.type=metaworld \
    --env.task=assembly-v3,pick-place-v3 \
    --eval.n_episodes=5 \
    --eval.batch_size=$batch_size \
    --seed=1000 \
    --policy.device=cuda \
    --output_dir=$out/$name \
    > $out/${name}.log 2>&1
  echo $? > $out/${name}_exit.txt
  kill $sampler
  echo "$(date '+%F %T') end $name exit=$(cat $out/${name}_exit.txt)"
  sleep 5  # 等這一次的程式把顯存還回去，下一次的基準才準
done
