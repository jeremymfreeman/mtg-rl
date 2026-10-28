#!/usr/bin/env bash
# Continue the multi-deck PPO run until DEADLINE, niced so the search evaluation keeps its CPU time.
set -u
cd /home/cbu-5090-left/jeremyf/mtg-rl
DEADLINE=$(TZ=America/Los_Angeles date -d "2026-10-28 10:30" +%s)
left=$(( DEADLINE - $(date +%s) ))
hours=$(python3 -c "print(max(0.1, ($left - 1800) / 3600))")   # stop starting iterations 30 min early
echo $$ > runs/logs/rl-multi5.pid
timeout -k 120 $left nice -n 5 .venv/bin/python scripts/train_rl.py @scripts/multi5.args --resume \
  --hours $hours --workers 8 >> runs/logs/rl-multi5.log 2>> runs/logs/rl-multi5.err
echo "$(date) training stopped (exit $?)" >> runs/logs/rl-multi5.log
pgrep -g $(ps -o pgid= $$ | tr -d ' ') | grep -vx $$ | xargs -r kill 2>/dev/null
