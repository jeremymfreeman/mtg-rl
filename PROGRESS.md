# Progress

Where the project is now and what's next, against the 10-week plan in the proposal. The dated record of
changes and results is [HISTORY.md](HISTORY.md); how the system works is in [README.md](README.md).

## Status (2026-11-17)

**Done:**
- Engine and Python bridge.
- Monte Carlo baseline.
- Scry trained by imitation + PPO in the Mono-Green mirror: 59% -> 72% vs Easy and 49% -> 67% vs Hard.
- Card vectors, which double the win rate on a deck Scry never saw (14% -> 31% vs Easy).
- Multi-deck PPO with a deck curriculum over 27 decks (10 done), and search on top of the network (~+9 points
  against Easy at iteration 522).
- Scry builds its own attacks and blocks one creature at a time; before 2026-11-17 it could only attack with
  one creature or all of them and block with one.

**Stopped: the multi-deck run** (`runs/multi5/rl_vectors`, arguments in `scripts/multi5.args`) at iteration 906:
- In focus: Starter: Green Stompy (vs Easy) and Starter: White Weenie (vs Medium); the other creature decks are
  next in the queue.
- The night of 11-16/17 (875 -> 906, with the builder): Green Stompy 22.5% -> 46.5% against Easy on paired
  games; White Weenie, the eval decks and the review games against Hard unchanged within noise.
- Windows Update restarted the PC at 04:41 and ended that run early. Before the next night, pause updates or move
  the active hours (08:00-02:00 now) to cover it.
- The state at 906 is in `checkpoints/multi5/` (`run_snapshot.py restore` on another machine).

**Nightly:** the Task Scheduler task "mtg-rl nightly training" is disabled (runs are started by hand, see the
last bullet). When enabled it runs `scripts/nightly_rl.ps1` daily at 22:00:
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
pytest tests                                          # 39 tests (the 2 search tests need rebuilt bindings here)
python scripts/train_rl.py @scripts/multi5.args --resume --hours 12   # continue the multi-deck run
python scripts/plot_results.py --run runs/multi5/rl_vectors --calibration none --prefix multi5_ --opponent Hard \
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
7. **Combat builder** (HISTORY.md, 2026-11-16/17): continue the run through the creature decks; rerun 875-906
   with `--engine-combat` as the control; the paired comparison against Hard on the eval decks; give search the
   builder.

Hardware: the desktop (Ryzen 7 9800X3D, RTX 3070 Ti 8 GB, 31 GB RAM). Simulation is CPU-bound; skip Colab.

Housekeeping: add `jeremymatthew.freeman@calbaptist.edu` to the GitHub account so commits link to the profile.
