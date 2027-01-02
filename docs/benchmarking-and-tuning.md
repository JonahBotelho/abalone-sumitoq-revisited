# Benchmarking & Adaptive Tuning

This guide covers head-to-head matches (`run.py match`), duels and gauntlets (`run.py duel`), checkpointed adaptive weight tuning, and native engine profiling.

## Head-to-Head Match Mode (`run.py match`)

Compare two presets over side-swapped rounds (one round = two games with colors swapped):

```bash
python run.py match \
  --black-ai default \
  --white-ai cole \
  --rounds 3 \
  --depth 2 \
  --move-time-s 5 \
  --max-moves 50 \
  --seed 7 \
  --jobs 4
```

### Flags

| Flag | Meaning |
|------|---------|
| `--black-ai` | Preset assigned to Black in game 1 of each round |
| `--white-ai` | Preset assigned to White in game 1 of each round |
| `--rounds` | Number of side-swapped rounds |
| `--depth` | Maximum search depth for both players (`1–60`). Omit to use each preset's default depth. |
| `--layout` | `standard`, `belgian_daisy`, or `german_daisy` |
| `--move-time-s` | Per-turn time limit in seconds for both colors |
| `--max-moves` | Move cap before draw/tiebreak |
| `--seed` | Base seed for reproducible random Black openings |
| `--jobs` | Worker process count (defaults to CPU count; use `1` for serial execution) |

The summary reports wins, losses, draws, total captures, partial search count (`timeout_partial` / fallback outcomes), average move time, and average completed depth.

---

## Duel & One-vs-All Gauntlet (`run.py duel`)

### Single Duel

```bash
python run.py duel --black-ai default --white-ai cole --depth 2
```

Plays one AI-vs-AI game and prints the winner, score, move count, time usage, and active heuristic weights for both sides.

### One-vs-All Gauntlet

```bash
python run.py duel --agent jonah --all-opponents --depth 2 --jobs 4
```

- Plays the target agent against every other registered agent twice (once as Black, once as White).
- `--jobs` defaults to the host CPU count; pass `--jobs 1` for serial execution.
- Displays a live `stderr` progress bar and sorts completed games back into schedule order before reporting.

---

## Adaptive Heuristic Tuning

```bash
python run.py duel \
  --agent jonah \
  --all-opponents \
  --tune \
  --iterations 20 \
  --depth 2 \
  --layout standard \
  --move-time-s 5 \
  --max-moves 80 \
  --seed 7 \
  --jobs 4
```

### How Each Iteration Works

1. Runs a side-swapped gauntlet for the target agent against all registered opponents.
2. Analyzes each game using heuristic feature telemetry and search diagnostics.
3. Aggregates root-cause signals for losses and weak draws (`edge_exposure`, `fragmentation`, `mobility_collapse`, `weak_push_threat`, `poor_center_control`, `material_loss`, and `search_instability`).
4. Updates candidate weights and persists a checkpoint before advancing to the next iteration.

### Tuning Flags

| Flag | Meaning |
|------|---------|
| `--agent` | Tuned preset ID for fresh tuning runs |
| `--all-opponents` | Required for gauntlet and tuning modes |
| `--tune` | Enable adaptive heuristic tuning |
| `--iterations` | Total tuning iterations to run |
| `--resume-from` | Resume from an existing `checkpoint.json` |
| `--depth` | Shared search-depth override; omit to use each preset's default depth |
| `--layout` | `standard`, `belgian_daisy`, or `german_daisy` |
| `--move-time-s` | Per-turn time limit for both colors |
| `--max-moves` | Move cap before draw/tiebreak |
| `--seed` | Base seed for reproducible random Black openings |
| `--jobs` | Worker process count for parallel games |

### Tuning Artifacts

Each run writes checkpoint and telemetry logs under:

```text
abalone/eval_runs/<agent>/<config-slug>/<timestamp>/
```

| File | Purpose |
|------|---------|
| `checkpoint.json` | Source of truth for baseline, current, and best weights, config, progress, and latest analyses |
| `matches.jsonl` | One JSON line per completed game with telemetry summaries and inferred reasons |
| `iterations.jsonl` | One JSON line per completed iteration with score tuple, accepted/rejected status, and weight deltas |

Notes:
- Tuning never modifies `abalone/ai/presets.py` or `abalone/ai/heuristics.py`; candidate weights stay in checkpoint files.
- Interrupting a run (`Ctrl+C`) flushes current progress to `checkpoint.json`. Resume with `--resume-from <path/to/checkpoint.json>`.
- `current_weights` are the candidate weights being evaluated; `best_weights` are the strongest profile seen so far under the optimizer's full tie-break ordering.

### Reading the Final Summary

```text
Final summary:
Time elapsed: 10m42s
Iterations completed: 10
Layout: belgian_daisy
Agent: tournament-belgian-1
Max moves: 80

Average win rate 60.00%
Best win rate 80.00% (Iterations, 2, 4, 7)

Best heuristic:
marble 50000.000->50284.038 (+284.038, x1.006)
...
```

- `Average win rate`: mean win rate across all completed iterations.
- `Best win rate`: peak win rate and every iteration that achieved it.
- `Best heuristic`: the single strongest profile in `best_weights` (by full optimizer tie-break ordering, not averaged), shown as a delta and multiplier from the baseline heuristic.

---

## Native Profiling & Build Comparison

- **Application-level search profile:**
  ```bash
  python run.py profile --depth 4 --max-moves 4 --opening-seed 7 --top 20
  ```
- **Cross-build native parity & paired timing (`scripts/benchmark_native.py`):**
  Compares separate `setup.py build_ext --build-lib <dir>` outputs on a deterministic position corpus, move/score replay diffs, and paired opening timings:
  ```bash
  python scripts/benchmark_native.py --help
  ```

### Testing a search change on all three layouts

Run `python scripts/benchmark_native.py check-core` after editing the C core. This builds a temporary executable with assertions enabled using the local compiler and setuptools. It checks both sides of 50,000 seeded boards, comparing move hints with the full legal list, search and push ordering with the public move sorter, and incremental board updates with explicit cell shifts. It also checks the rebuilt position hash and feature totals, and compares incremental network sums and scores with fresh evaluations. No installed native extension is required for this command.

Keep a copy of the original extension before editing the engine. The paths here assume you built it with `python setup.py build_ext --build-lib build/before` and rebuilt the candidate in place. Use a fresh build directory or pass `--force` when changing headers.

Run two tests to separate computation speed from the evaluation and pruning changes.

1. Hold the search depth and weights fixed. The benchmark alternates build order, rejects incomplete searches and checks the move, score and node count. The corpus includes seven positions from each layout. Use the registered weights to exercise the shipped network. The historical `tournament-belgian-3-baseline.json` vector disables it.

   ```bash
   python scripts/benchmark_native.py --engine . --workers 1 paired --baseline build/before --preset tournament-belgian-3 --positions tests/fixtures/search_positions.jsonl --max-moves 80 --depths 10 --pairs 5 --batches 1 --output build/fixed.jsonl
   ```

2. Hold the clock fixed and compare both engines with the same model. All positions count toward the depth summary, including timeouts. Adjust `--workers` to match the machine.

   ```bash
   python scripts/benchmark_native.py --engine . --workers 11 paired --baseline build/before --preset tournament-belgian-3 --positions tests/fixtures/search_positions.jsonl --max-moves 80 --depths 25 --budget-ms 5000 --pairs 2 --batches 1 --output build/timed.jsonl
   ```

Deep timed searches keep their table between searches, so a position timed twice in one process continues from the first result. `paired` starts a new process for every pass. Do the same in your own timing scripts. Fixed-depth searches always start clean.

Both tests call native search directly. This bypasses the opening book and random first move. Without `--positions`, the tool measures the three starts. Pass `--reply` to measure the response to a seeded opening instead.

### Timing the browser engines

Use `--wasm mt` for threaded SIMD, `--wasm st` for single-threaded SIMD or `--wasm scalar` for the portable single-threaded fallback. The Node harness warms up each engine, checks move legality and measures the search itself. Loading the game, downloading assets and looking up book entries are outside the measurement. The bundles use their compiled thread settings.

```bash
python scripts/benchmark_native.py --engine abalone/static/wasm time --wasm mt --preset tournament-belgian-3 --positions tests/fixtures/search_positions.jsonl --max-moves 80 --depths 25 --budget-ms 5000 --output build/web.jsonl
```

For the same paired comparisons as above, save the original JS and Wasm files together in `build/before/wasm`. Replace `--engine . --workers 11 paired --baseline build/before` with `--engine abalone/static/wasm paired --wasm mt --baseline build/before/wasm`. The two builds run separately in alternating order.

### Measuring playing strength across builds

The `match` subcommand keeps the two engines in separate processes. Only the side to move runs, with timing measured inside its process. Each pair uses one seeded opening with the colors swapped. The summary scores equal captures as draws, and the JSONL includes both clocks for checking time tiebreaks separately.

```bash
python scripts/benchmark_native.py --engine . --workers 11 match --baseline build/before --preset tournament-belgian-3 --depth 25 --budget-ms 250 --max-moves 80 --seed 5401 --opening-plies 3 --pairs 32 --output build/games.jsonl
```

Each layout receives 32 pairs for 192 games in total. The seed reproduces the starts. Timed searches can finish at different depths and choose different moves as thread scheduling varies.

Use `--baseline-budget-ms` to give the baseline a different clock. It defaults to `--budget-ms`, which always controls the candidate. The budgets follow the builds across color swaps. For a 402-game run across all three layouts with a one-second candidate and a five-second baseline, use a fresh starting seed.

```bash
python scripts/benchmark_native.py --engine . --workers 1 match --baseline build/before --preset tournament-belgian-3 --depth 60 --budget-ms 1000 --baseline-budget-ms 5000 --max-moves 120 --seed 17001 --opening-plies 3 --pairs 67 --output build/confirmation.jsonl
```

For Wasm matches, point both directories at the bundles and select `--wasm mt`, `--wasm st` or `--wasm scalar`. The same Python driver generates the openings, excludes repeats and validates the moves. Two persistent Node processes run the searches. Each JSONL row includes per-move timings, total nodes and depths. Search timing excludes communication with Node.

```bash
python scripts/benchmark_native.py --engine abalone/static/wasm match --wasm mt --baseline build/before/wasm --preset tournament-belgian-3 --depth 25 --budget-ms 300 --max-moves 80 --seed 5401 --opening-plies 3 --pairs 2 --output build/games-mt.jsonl
```

### Summarizing paired results

Run the statistics tool on one preset, depth and runtime at a time for timings. Use the original engine budget for timed comparisons. The script counts incomplete searches in depth and deadline statistics and rejects incomplete fixed-depth rows.

```bash
python scripts/benchmark_stats.py timings build/fixed.jsonl
python scripts/benchmark_stats.py timings --budget-ms 5000 build/timed.jsonl
python scripts/benchmark_stats.py games build/games.jsonl
```

For fixed depth the tool averages log speedups by layout and ply, then resamples positions within each layout to estimate a 95% interval. The fixture uses one position per layout and ply. On other corpora, distinct boards at the same layout and ply count as one group.

For games you can pass multiple files covering the same builds, clocks and limits. Older files without `baseline_budget_ms` count as equal-clock games. Include every runtime and both colors for each opening. The tool reports scores and Elo with 95% and 97.5% intervals, resampling complete openings within each layout so that repeated colors and runtimes stay together. It also reports which side used less time on drawn games. Small batches give imprecise estimates.

### Fitting a candidate locally

`scripts/fit_selfplay.py` uses NumPy and SciPy for offline fitting. No additional libraries are needed for play. The following command fits the first retune from the previous weights, then tests both sides on 32 unseen Black openings per layout.

```bash
python scripts/fit_selfplay.py --agent tournament-belgian-3 --weights tests/fixtures/tournament-belgian-3-baseline.json --depth 11 --games-per-layout 10 --validation-pairs 32 --jobs 6
```

The script holds the material value fixed, fits the other features to successive search scores and blends in a quarter of the change. It prints the candidate and validation results without changing any registered agent. Check the candidate in timed games as well before adopting it.

For long experiments, add `--sample-dir build/training`. Each worker saves features, score targets and completed depths after a game finishes. Repeat the command to resume or try `--mix 0.4` to reuse the games for a different blend. Validation games run again from both sides. The script checks the native binary, agent, weights, board, opening seed, feature order, depth and clock settings before loading a game. Use a fresh directory after rebuilding or changing the search.

By default the fit penalizes departures from the weights used during training. To use a different starting point for this penalty, pass `--regularize-toward tests/fixtures/tournament-belgian-3-baseline.json`. The script still blends the fitted vector into the training agent's weights. This is how the second update kept the original weights as a reference.
