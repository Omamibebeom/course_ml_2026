#!/bin/bash
# 印出佇列進度：每張 GPU 正在跑的工作與目前步數、各狀態的工作數、GPU 顯存、磁碟空間
# 用法：bash status.sh（完整）／ bash status.sh brief（一行摘要，給監看程式用）
W=$HOME/hong-vla-work/jetarm_ml
Q=$W/queue
pending=$(grep -c . $Q/pending.txt 2>/dev/null); pending=${pending:-0}
done_n=$(grep -c . $Q/done.txt 2>/dev/null); done_n=${done_n:-0}
failed=$(grep -c . $Q/failed.txt 2>/dev/null); failed=${failed:-0}
running=$(ls $Q/gpu*.current 2>/dev/null | wc -l)
halted=$(ls $Q/HALT_gpu* 2>/dev/null | wc -l)
workers=$(tmux list-windows -t hongq -F '#W' 2>/dev/null | grep -c '^worker')
notok=$(grep -L '^ok$' $W/results/*.status 2>/dev/null | wc -l)
ok=$(grep -l '^ok$' $W/results/*.status 2>/dev/null | grep -v '/smoke_' | wc -l)
if [ "$1" = brief ]; then
  echo "pending=$pending running=$running finished=$done_n failed=$failed halted=$halted ok=$ok notok=$notok workers=$workers"
  exit 0
fi
echo "== $(date '+%F %T') | pending $pending | running $running | done $done_n | failed $failed | halted $halted | results ok $ok, not ok $notok | worker windows $workers"
for f in $(ls $Q/gpu*.current 2>/dev/null); do
  job=$(cat $f); name=${job%% *}
  progress=$(tr '\r' '\n' < $W/logs/$name.log 2>/dev/null | grep -oE '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:]+' | tail -n 1)
  loss=$(tr '\r' '\n' < $W/logs/$name.log 2>/dev/null | grep -E 'ot_train.py.* step:' | tail -n 1 | grep -oE 'loss:[^ ]+')
  echo "$(basename $f .current): $name | $progress | $loss"
done
echo "-- not ok:"; for s in $(grep -L '^ok$' $W/results/*.status 2>/dev/null); do echo "$(basename $s .status): $(cat $s)"; done
echo "-- gpu (used MiB, busy %):"
for g in 0 1 2 3; do c=$(source $W/env_b.sh; python $W/gpu_card.py $g); echo "gpu$g $c: $(( $(cat /sys/class/drm/$c/device/mem_info_vram_used) / 1048576 )) MiB, $(cat /sys/class/drm/$c/device/gpu_busy_percent) %"; done
echo "-- disk: $(df -h / | tail -n 1 | awk '{print $4 " free of " $2}')"
echo "-- last history:"; tail -n 6 $Q/history.txt 2>/dev/null
