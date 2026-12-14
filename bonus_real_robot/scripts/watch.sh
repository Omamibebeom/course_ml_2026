#!/bin/bash
# 在控制電腦（Windows，Git Bash）上監看機器 B 的訓練佇列：每 10 分鐘看一次，遇到下列情況就印出原因並結束（結束時會叫醒 Claude 處理）
#   有工作失敗或結果不是 ok、某張卡的 worker 停了、成功的工作數達到門檻、全部跑完、連續 1 小時連不上 B
# 用法：bash watch.sh <成功工作數門檻>
target=$1
miss=0
first=1
while true; do
  line=$(MSYS_NO_PATHCONV=1 /c/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ConnectTimeout=20 vla-b 'bash ~/hong-vla-work/jetarm_ml/status.sh brief' 2>/dev/null)
  if [ -z "$line" ]; then
    miss=$((miss + 1))
    if [ $miss -ge 6 ]; then echo "WAKE: cannot reach B for 1 hour"; exit 0; fi
    sleep 600
    continue
  fi
  miss=0
  eval "$line"
  if [ $first = 1 ]; then base_failed=$failed; base_notok=$notok; first=0; fi
  if [ $failed -gt $base_failed ] || [ $notok -gt $base_notok ] || [ $halted -gt 0 ]; then echo "WAKE: problem | $line"; exit 0; fi
  if [ $pending -eq 0 ] && [ $running -eq 0 ]; then echo "WAKE: all done | $line"; exit 0; fi
  if [ $workers -lt 4 ] && [ $pending -gt 0 ]; then echo "WAKE: a worker stopped | $line"; exit 0; fi
  if [ $ok -ge $target ]; then echo "WAKE: reached ok=$ok | $line"; exit 0; fi
  sleep 600
done
