# Progress

Where the project is now and what's next, against the 10-week plan in the proposal. The dated record of
changes and results is [HISTORY.md](HISTORY.md); how the system works is in [README.md](README.md).

## Status (2026-10-12)

**Done:**
- Engine and Python bridge.
- Monte Carlo baseline.
- Scry trained by imitation + PPO in the Mono-Green mirror: 59% -> 72% vs Easy and 49% -> 67% vs Hard.
- Card vectors, which double the win rate on a deck Scry never saw (14% -> 31% vs Easy).

**Running: multi-deck PPO with the TD(λ) value target** (`runs/multi5/rl_vectors`):
- 5 training decks in mirrors, vs Easy; evaluated on Mono-Green and Azorius (held out) and Izzet (trained).
- Resumed from iteration 60 at 08:53 for 12 hours (until ~20:53 on 2026-10-12).
- PID in `runs/logs/rl-multi5.pid`, log in `runs/logs/rl-multi5-long.log`.
- Evals every 10 iterations, 150 games per deck.
- Why: the training win rate had plateaued at ~54% and the value head was at base-rate accuracy (Brier ~0.24).
  With the new target, Brier is ~0.18 from iteration 62 on.
- Iteration 70 (first eval after the change): Izzet 54.7% (best so far); Mono-Green 32% and Azorius 45.5%, within
  noise of before.
- The untouched iteration-60 state is in `runs/multi5/rl_vectors_iter60_backup` in case the change has to be
  reverted.

**Nightly:** the Task Scheduler task "mtg-rl nightly training" runs `scripts/nightly_rl.ps1` daily at 22:00:
- It resumes the multi-deck run until ~06:45, then refreshes `results/multi5_*` (plots and copies of the run's
  metrics and evals).
- It skips the night if a run is already going or it's outside 21:00–07:00, and says why in
  `runs/logs/nightly.log`.
- The PC must stay on and signed in overnight; locking the screen is fine.
- Change the time or remove it: `scripts/schedule_nightly.ps1 -At 23:00` / `-Remove`.
- Start it by hand in the daytime: `scripts/nightly_rl.ps1 -Force -MaxHours 18` trains through to 06:45 (the 22:00
  run then skips). Without `-MaxHours` a run is capped at 9 hours.

**Paused:** the Mono-Green run (`runs/rl`) at iteration 20, vs Hard.

## How to resume

```bash
cd /b/Repos/mtg-rl && source .venv/Scripts/activate
pytest tests                                          # 19 tests
tail -f runs/logs/rl-multi5-long.log                  # watch the multi-deck run, if it's still going
python scripts/train_rl.py --out runs/multi5/rl_vectors --resume --hours 12 --value-target lambda --pairing mirror \
    --decks "Izzet Spellementals" "Dimir Midrange" "Boros Dragons" "Dimir Excruciator" "Mardu Discard" \
    --eval-decks "Mono-Green Landfall" "Azorius Control" "Izzet Spellementals" --eval-opponents Easy \
    --eval-games 150 --eval-every 10
python scripts/plot_results.py --run runs/multi5/rl_vectors --calibration none --prefix multi5_ \
    --held-out "Mono-Green Landfall" "Azorius Control"     # refresh results/multi5_*.png
python scripts/train_rl.py --resume --hours 8         # continue the Mono-Green run (runs/rl)
python scripts/plot_results.py                        # refresh results/*.png from runs/rl
```

- **Stopping a run:** `taskkill /T /F /PID <pid in runs/logs/rl.pid or rl-multi5.pid>`. Use `/T`: the venv's
  `python.exe` is a launcher, and killing only its PID leaves the 14 workers running.
- **Stopping without losing work:** the run saves its state after every iteration, so stopping or shutting down
  loses at most the iteration in progress.
- **After an unexpected stop:** since 2026-10-12, `state.json` is saved with each checkpoint, before the evals, so a
  shutdown can only lose that iteration's eval. Runs stopped before that fix can leave `state.json` one iteration
  behind `metrics.jsonl`; check before resuming them.
- **Where things are:** `runs/` (gitignored) holds `runs/imitation/` (data 1.4 GB, models), `runs/rl/` and
  `runs/multi5/`. Each run has `latest.pt`, `iter_XXXX.pt` every 10 iterations, `optimizer.pt`, `metrics.jsonl`,
  `evals.jsonl` and `state.json`.

## Next steps

1. **Read the long run.** At the end, compare iteration 0, 60 and the final model on more games (300+ per deck)
   so the improvement is outside the noise. Copy `metrics.jsonl` and `evals.jsonl` into `results/` and refresh
   the plots.
2. **Control for card vectors in RL.** Run the same mirror RL from the names-only imitation model
   (`runs/multi5/imitation_hash.pt`), so the report can say whether card vectors help RL transfer, not just
   imitation.
3. **More training decks.** Generalization should grow with the number of different cards Scry trains on. The 7
   bundled MTGGoldfish decks are all there is; more Standard decklists (other feeds, or decks built from the
   Standard pool) would add far more card variety. Each new deck has to be fully supported (`deck_gaps`).
4. **Calibration after the value fix.** Re-run `scripts/calibrate.py` on the new model. Imitation could use the
   same idea: train the value on a few decisions per game, or on a TD target.
5. **Search on top of the network:** done (`mtgrl/search.py`): +3.6 to +12.6 points against Easy with iteration
   522, ~9 pooled, at ~1.5-2 minutes a turn. Next is making it cheaper and the network better from it: expert
   iteration on search's moves, a calibrated value, searching only uncertain decisions, pruning and tree reuse,
   better world sampling, an opponent model (HISTORY.md, 2026-10-26/28).
6. **Hard / VeryHard** on held-out decks as the final benchmark.

Hardware: the desktop (Ryzen 7 9800X3D, RTX 3070 Ti 8 GB, 31 GB RAM). Simulation is CPU-bound; skip Colab.

Housekeeping: add `jeremymatthew.freeman@calbaptist.edu` to the GitHub account so commits link to the profile.
