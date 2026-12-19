# Learned evaluation network for `tournament-belgian-3`

- **Date:** 18 December 2026
- **Branch:** `feat/learned-eval`, five commits on top of `master` at `a61535f`. It is pushed but has no pull request and is not merged.
- **Full write-up:** [docs/evaluation-network.md](../docs/evaluation-network.md)
- **Status:** 151 tests pass (1 skipped) at the branch head. The native build and both Wasm bundles carry generation 3.

## Summary

- `tournament-belgian-3` now adds a small learned correction (an NNUE-style network) to its hand-weighted evaluation. Every other preset is unchanged.
- The shipped network is **generation 3**, fingerprint `243daa978066abb5`.
- **Against the same preset without the network** at 1 s per move, generation 1 scored +76 =2 −2. Generation 2 then gained +124 Elo over generation 1, and generation 3 gained +28 over generation 2.
- **Against four other presets** at 300 ms per move, the network raised the score from 68% to 96%: +148 =11 −1 in 160 games.
- **Generation 4 and a retune of the search settings did not beat generation 3.** Both are ruled out, see below. More of the same self-play no longer pays.

## Commits

| Commit | What |
| --- | --- |
| `ea8f62f` | Engine support for the network, generation 1, tests, book rebuilt with the network |
| `6b995f9` | Docs: `docs/evaluation-network.md`, README, AGENTS.md |
| `f007b2e` | Generation 2, book and Wasm rebuilt |
| `3ce26a9` | Generation 3, book rebuilt, check against other presets |
| `ff4c1cf` | Docs only: generation 4 and the search retune did not help |

## Before this branch (already on `master`)

The engine overhaul from `perf/engine-overhaul` was merged as pull request #1. It made the shared C engine faster, added the deep timed search mode, refit the weights, and added the opening book and pondering. Results and details are in [docs/engine-performance.md](../docs/engine-performance.md):

| Measure | Before | After |
| --- | --- | --- |
| Positions reaching depth 20 within 5 s | 0 of 21 | 21 of 21 |
| Median completed depth at 5 s | 17 | 24 |
| Score against the original, 192 games at 250 ms | | 71.9% |

## How the network works

- **Size:** 122 inputs (own and opposing marble on each of the 61 cells, from the evaluating side's view), one hidden layer of 128 units with a clipped ReLU, and one output. That is 15,873 parameters, stored as `int16` in a 31,840-byte blob.
- **Use:** the output is added to the weighted evaluation (`score = weighted + network`), so the hand-weighted evaluation still does most of the work.
- **Arithmetic:** integers only. Native code uses SSE2, and Wasm uses plain C. Both give identical results, and the parity tests cover this.
- **Speed:** each side's partial hidden sums are cached by bitboard in the evaluation cache. One thread searches about 2.07M nodes/s with the network instead of 2.60M, but timed searches still finish deeper (14.5 against 13.4 plies at 1 s).
- **Which preset:** the blob stores the 9 weights it was trained with. A search uses the network only when its weights match exactly. Today that is `tournament-belgian-3` alone.
- **Feature bit:** `SEARCH_NNUE` = 4096. The default feature mask is now 7295, and 3199 is the same search without the network.

| File | Role |
| --- | --- |
| `abalone/ai/networks/tournament-belgian-3.bin` | Shipped blob (source of truth) |
| `abalone/_native_src/network.h` | Generated from the blob by `scripts/embed_network.py`; do not edit |
| `abalone/_native_src/eval.c` | Loader, cache and integer evaluation |
| `abalone/_native_src/module.c` | Python hooks `_set_nnue`, `_nnue_evaluate`, `network_fingerprint` |
| `abalone/ai/network.py` | Fingerprint helper used by the opening book and `agents.json` |
| `scripts/network_selfplay.py` | Self-play data generator |
| `scripts/train_network.py` | Trainer and blob writer (needs PyTorch, CPU is fine) |
| `tests/test_network.py` | Embedding, fingerprint, pure-Python reference and search checks |

The opening book (settings version 2) and every exported agent in `agents.json` record the network fingerprint. The browser uses a book only when the fingerprint matches, so a stale book is ignored.

- `tests/test_opening_book.py` treats a book with a missing or different network as stale.
- `tests/browser_search.mjs` checks that the browser skips such a book.

Earlier fingerprints were `f07a5fe200522aff` for generation 1 and `9de26ef9f2f861ea` for generation 2.

## Training data and training

- **Data:** self-play on all three layouts, one thread per process, 18 processes, 3.5 hours per run.
  - One move in ten is random, and those positions are not saved. Positions where a marble is ejected, or that follow an ejection, are skipped.
  - Each sample stores the board, side to move, captures, search score, plain weighted evaluation, ply and the final result.
- **Target:** `λ · sigmoid(search_score / K) + (1 − λ) · result`, with λ = 0.4 and K fitted (about 22,000 to 24,000).
- **Trainer settings:**
  - 16 epochs, batch 4096, learning rate 1e-3.
  - All 12 hexagon symmetries plus both points of view.
  - 2% holdout.
  - The last 2 epochs are quantization-aware, so the exported blob matches the float model exactly. The gap is 0.0 on 300 checked positions.
- **Cost:** training on 12.5M positions takes about 6 minutes on 18 threads.

| Run | Engine that played | Depth | Games | Positions | Network trained on |
| --- | --- | ---: | ---: | ---: | --- |
| Generation 1 | no network | 8 | 38,146 | 4,363,220 | run 1 |
| Generation 2 | generation 1 | 8 | 26,156 | 3,172,335 | runs 1 and 2 (7.54M) |
| Generation 3 | generation 2 | 8 | 25,041 | 3,053,261 | runs 1 to 3 (10.59M) |
| Generation 4 | generation 3 | 9 | 15,160 | 1,873,334 | runs 1 to 4 (12.46M), not adopted |

Holdout error of the plain evaluation was 0.0409. Generation 1 reduced it to 0.0315 and generation 3 to 0.0255.

The self-play data (about 140 MB of `.npz` chunks) and all candidate networks are **not in the repo**. They are on Abdullah's machine.

## Results

These tests were played with colors swapped on every opening (4 random plies), across all three layouts in rotation. Games reaching the 120-ply limit were scored by captures, and intervals are 95%. Fixed depth 7 measures the evaluation alone. Timed games at 1 s per move used 2 threads per side and measure real strength.

| Match | Games | W =D L | Elo |
| --- | ---: | --- | --- |
| 1.2M-position trial vs no network, depth 7 | 120 | +118 =2 −0 | +830 [+678, +1200] |
| 1.75M-position trial vs no network, 300 ms | 120 | +110 =7 −3 | +497 [+405, +677] |
| Gen 1 vs no network, 1 s | 80 | +76 =2 −2 | +564 [+436, +1200] |
| Gen 1 vs 1.75M-position trial, depth 7 | 200 | +68 =73 −59 | +16 [−23, +54] |
| Gen 2 vs gen 1, depth 7 | 200 | +89 =67 −44 | +80 [+41, +121] |
| Gen 2 vs gen 1, 1 s | 120 | +59 =43 −18 | +124 [+75, +178] |
| Gen 3 vs gen 2, depth 7 | 200 | +73 =76 −51 | +38 [+1, +77] |
| Gen 3 vs gen 2, 1 s (two batches) | 240 | +84 =91 −65 | +28 [−7, +63] |

Control matches (same setting on both sides) scored exactly 50%.

**By layout:**

- **Gen 1 vs no network, 1 s:** won all 52 Belgian Daisy and German Daisy games, and went +24 =2 −2 on standard. Average depth was 14.52 against 13.42.
- **Gen 2 vs gen 1, 1 s:** +228 Elo on Belgian Daisy, +108 on German Daisy and +53 on standard.
- **Gen 3 vs gen 2, 1 s:** two batches with different openings scored +43 =48 −29 (+41 [−7, +90]) and +41 =43 −36 (+14). The table shows them combined.

### Against other presets (overfitting check)

Generation 3, 300 ms per move, 2 threads each, 20 openings × 2 colors per opponent. The opponents never use the network because their weights differ.

| Opponent | With network | Without network |
| --- | --- | --- |
| `tournament-standard` | +36 =4 −0 | +20 =4 −16 |
| `tournament-german-3` | +40 =0 −0 | +26 =7 −7 |
| `tournament-belgian-2` | +38 =1 −1 | +27 =6 −7 |
| `kyle` | +34 =6 −0 | +25 =5 −10 |
| Total | +148 =11 −1 (96%) | +98 =22 −40 (68%) |

The gain carried over to opponents with different weights, so the network did not just learn to beat its own copies. The caveat is that these opponents share the same search engine and evaluation features.

### Opening book

The book has 179 positions searched to depth 25 with generation 3. It took 52 minutes at 240 s per position and searched 100.6 billion nodes. Black's book moves are:

| Layout | Move | Time |
| --- | --- | ---: |
| Standard | `3:a5d5` | 14.87 s |
| Belgian Daisy | `3:a1d4` | 8.26 s |
| German Daisy | `2:g7e7` | 23.20 s |

## Tried and ruled out (don't repeat)

| Idea | Result | Conclusion |
| --- | --- | --- |
| λ (search score vs result mix) | 0.5 beat 0.75 by about 80 Elo, 1.0 lost about 120 to 0.75, 0.25 tied 0.5 | λ = 0.4 |
| Train only on the newest run (gen 2 data alone) | +21 [−20, +63] vs gen 1, while all data gave +80 | Always train on every run |
| 256 hidden units instead of 128 (gen 3 data) | +38 [+1, +77] at depth 7, but +6 [−44, +56] at 1 s; about half a ply shallower (13.5 vs 14.2) | Keep 128 until the network is faster |
| Generation 4 (depth-9 data, all runs) | −17 [−53, +18] vs gen 3 at depth 7 | Not adopted |
| Generation 4 trained 28 epochs | 0 [−38, +38] | Not adopted |
| Generation 4 without gen-1 data | −51 [−89, −14] | The old, more varied data matters |
| Deep search settings, 8 single changes (RFP margin 0.18/0.34, futility 0.14/0.28, LMR divisor 1.10/1.45, LMP 5+1.2d² / 9+1.8d²), 400 games each at 300 ms | −17 to +14 Elo, none significant | Current settings stay |
| LMR divisor 1.10 + LMP 5+1.2d² combined, 1,200 games | −8 [−24, +7], though 0.3 plies deeper | Current settings stay |

Generation 4 most likely stalled because the self-play games grew too alike. The share of drawn self-play games rose with each generation: 11% in run 1, 25% in run 2, 30% in run 3 and 33% in run 4. Data from the weaker generation 1 engine was more varied, and dropping it cost 51 Elo.

Older experiments from the engine overhaul, such as profile-guided builds and transposition table sizes, are listed in [docs/engine-performance.md](../docs/engine-performance.md).

## How to test changes

- **Python hooks** for A/B matches, set per process before each search:
  - `_native._set_nnue(blob_bytes)` swaps the network.
  - `_native._set_search_features(mask)` sets features: 7295 is the default, 3199 has no network.
  - `_native._set_search_params(tuple)` changes the normal search settings.
- **Deep timed settings:** `g_deep_params` in `abalone/_native_src/tables.c` is `const` and has no hook. The retune above used a scratch build with an extra hook, which is not in the repo.
- **Match script:** the A/B script used for every result here (`match2.py`) is a local tool on Abdullah's machine, not in the repo. `python run.py duel` cannot switch networks per side.
- **Test machine:** Intel Core i7-13650HX (14 cores, 20 threads), Windows 11, Python 3.13.
  - Fixed-depth tests ran 18 processes × 1 thread.
  - 1 s tests ran 8 processes × 2 threads.
  - 200 games give roughly ±35 Elo and 1,200 games roughly ±16, so small changes need large samples.

## Changing the network

```bash
python scripts/network_selfplay.py runs/data_gN --depth 8 --hours 3.5 --jobs 18 --seed-base <new value>
python scripts/train_network.py runs/data_g1 ... runs/data_gN --out abalone/ai/networks/tournament-belgian-3.bin
python scripts/embed_network.py abalone/ai/networks/tournament-belgian-3.bin
python setup.py build_ext --inplace --force
python scripts/build_wasm.py
python scripts/build_opening_book.py --depth 25 --budget-ms 240000
python -m unittest discover -s tests -v
```

Train candidates to a separate path and test them against the shipped blob before replacing it.

## Gotchas

- **Changing the `tournament-belgian-3` weights silently detaches the network.** The search then runs without it until a network is retrained against the new weights.
- **The engine is compiled for at most 128 hidden units.** `NNUE_HIDDEN` in `abalone/_native_src/common.h` is 128, and the loader rejects larger blobs. A bigger network means raising it and rebuilding native and Wasm. The 256-unit test used a separate build.
- **Any new blob needs:**
  - `embed_network.py`;
  - a native build with `--force`, because `network.h` changes are not detected otherwise;
  - `build_wasm.py`, which also re-exports `agents.json`;
  - a rebuilt opening book, which the browser otherwise ignores because of the fingerprint check.
- **Book positions that miss depth 25:** rerun with `--resume` and a larger `--budget-ms`. This happened to one position in the generation 2 book at a 120 s budget. A rerun with 400 s fixed it, and the generation 3 book at 240 s had no misses.
- **`test_wasm_parity` deadline check:** with the `mt` engine, `tournament-standard` and 50 ms, it can fail while the machine is busy (2 of 5 runs under load, 4 of 4 when idle). It is unrelated to the network.
- **Separate seeds:** use a new `--seed-base` for every self-play run, so runs don't replay the same games.
