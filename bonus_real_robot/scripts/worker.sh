#!/bin/bash
# 一張 GPU 一個 worker：從 queue/pending.txt 最上面拿一個工作來跑，跑完再拿下一個
# （拿的時候用 flock 上鎖，兩個 worker 不會拿到同一個；單一工作就能讓 GPU 忙碌度到 94–97%，所以一張卡只跑一個）
# 停止：建立 queue/STOP，目前的工作跑完就停；同一張卡連續兩個工作失敗（各已重試一次）也會停，並留下 queue/HALT_gpu<編號>
# 用法：bash worker.sh <GPU 編號>（放在 tmux 裡）
W=$HOME/hong-vla-work/jetarm_ml
Q=$W/queue
gpu=$1
fails=0
while true; do
  if [ -e $Q/STOP ]; then echo "[worker $gpu] $(date '+%F %T') STOP found"; break; fi
  job=$(flock $Q/lock -c "head -n 1 $Q/pending.txt; sed -i 1d $Q/pending.txt")
  if [ -z "$job" ]; then echo "[worker $gpu] $(date '+%F %T') queue empty"; break; fi
  echo "$job" > $Q/gpu$gpu.current
  echo "$(date '+%F %T') gpu$gpu start $job" >> $Q/history.txt
  bash $W/run_job.sh $gpu $job
  rc=$?
  rm -f $Q/gpu$gpu.current
  if [ $rc -eq 0 ]; then
    echo "$(date '+%F %T') gpu$gpu done $job" >> $Q/history.txt
    echo "$job" >> $Q/done.txt
    fails=0
  else
    echo "$(date '+%F %T') gpu$gpu FAILED $job" >> $Q/history.txt
    echo "$job" >> $Q/failed.txt
    fails=$((fails + 1))
    if [ $fails -ge 2 ]; then echo "two consecutive failures $(date '+%F %T')" > $Q/HALT_gpu$gpu; break; fi
  fi
done
