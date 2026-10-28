#!/usr/bin/env bash
# Network vs network+search, batch after batch of 100 new seeded games per deck, until DEADLINE.
# Each (batch, deck, agent) is its own evaluate.py run, so finished results survive a stop at the deadline.
set -u
cd /home/cbu-5090-left/jeremyf/mtg-rl
DEADLINE=$(TZ=America/Los_Angeles date -d "2026-10-28 10:30" +%s)
CK=runs/multi5/rl_vectors/iter_0522.pt
DECKS=("Izzet Spellementals" "Mono-Green Landfall" "Azorius Control")
WORKERS=14
LOG=runs/search_eval/campaign.log
echo "$(date) campaign start, pid $$, deadline $(date -d @$DEADLINE)" >> $LOG

run() {  # run <agent> <deck> <seed> <out>
  local left=$(( DEADLINE - $(date +%s) ))
  [ $left -le 120 ] && return 1
  echo "$(date) $1 | $2 | seed $3" >> $LOG
  timeout -k 60 $left .venv/bin/python scripts/evaluate.py --agent "$1" --checkpoint $CK --opponents Easy \
    --games 100 --decks "$2" --seed "$3" --workers $WORKERS --timeout 14400 --out "$4" >> $LOG 2>&1
  .venv/bin/python scripts/search_summary.py > /dev/null 2>> $LOG
  return 0
}

for b in $(seq 0 99); do
  seed=$(( 70000000 + 1000 * b ))
  dir=runs/search_eval/b$b
  mkdir -p $dir
  for agent in net search; do
    for deck in "${DECKS[@]}"; do
      out="$dir/${agent}_${deck// /_}.json"
      [ -f "$out" ] && continue
      run $agent "$deck" $seed "$out" || break 3
    done
  done
done
echo "$(date) campaign done" >> $LOG
# Stop any game workers still alive in this process group.
pgrep -g $(ps -o pgid= $$ | tr -d ' ') | grep -vx $$ | xargs -r kill 2>/dev/null
