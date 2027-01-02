# Captures decide at the move limit, and separate match clocks

- **Branch:** `perf/stronger-eval`, on top of `d3577d0`
- **Code:** `limit_value` in `abalone/_native_src/search.c`, `scripts/benchmark_native.py`, `scripts/benchmark_stats.py`
- **Scope:** the last moves before a game's move limit. Searches that cannot reach the limit give the same moves, scores and node counts as before.

## Result

A game that reaches its move limit goes to the side with more captures. The search scored those final positions with the normal evaluation, so it could miss a win or a draw on the last moves. Now the capture lead comes first and the evaluation ranks positions with the same result.

Current version against `d3577d0`, one thread per side, both colors, all three layouts, 120-ply limit, depth cap 60, 95% intervals:

| Games | Per move | W / D / L | Elo |
| --- | ---: | --- | ---: |
| Full games | 1 s | 146 / 149 / 107 | +34 [+17, +50] |
| From ply 90 of 1,090 earlier games | 100 ms | 809 / 737 / 634 | +27 [+22, +31] |

- In the full games Belgian Daisy gained 55, German Daisy 21 and standard 26 Elo. 331 of the 402 games reached the limit.
- From ply 90 each board was played twice with colors reversed. The outcome improved on 167 boards, got worse on 12 and stayed the same on 911.
- **The gain belongs to games with a short limit.** The app's default limit is 500 plies, and there the fix only matters in the last moves.
- Depth did not change: 20.1 plies per move for both versions at one second.

## How the problem was found

On the same second machine as the table of ideas below, a replay of the last two turns of 288 short-clock games checked every legal move and every capture in reply. `d3577d0` missed five wins and six draws in 576 decisions, from nine games. With the fix it missed none. One example, White to move on the last ply at 1–1:

```text
b2b,c3b,c4b,c5b,d2b,d3b,d4b,d5b,e4b,e5w,e6w,e7w,f3b,f4b,f5b,f6w,f7w,f8w,g5w,g7w,g8w,h5w,h6w,h7w,h8w,i9b|1-1
```

The old engine played `3:e7e4` for a draw. `2:g7i9` ejects a marble and wins 2–1.

A first version gave every won position the same score and every lost one the same score. It beat `d3577d0` by 21 Elo [16, 25] from ply 90 and tied this version, 0 [−3, +3]. On the second machine it gained 23 [0, 47] and 29 [8, 50] in two sets of 402 full games at 2 ms. This one was chosen because it still looks for the better move when the result seems settled.

The app breaks equal captures by total time used. The engine does not know the clocks, so equal captures keep the normal evaluation.

## Separate clocks in `match`

`--baseline-budget-ms` gives the baseline its own time per move. The candidate keeps `--budget-ms`. Each row records both, and `benchmark_stats.py` refuses to mix files with different clocks. It now reports 95% and 97.5% intervals.

## Tried and left out

Measured on a second machine, a nine-thread AMD EPYC with GCC. Speeds and games use one thread per search, the plies use nine:

| Idea | Result |
| --- | --- |
| Add the network's bias once to the running sums | Same searches, 1.005× the speed [0.966, 1.045] |
| Cache the finished network score per position | Same searches, 0.950× the speed [0.904, 0.999] |
| Keep the old table move when a cutoff brings none | −4 Elo [−27, +18] over 402 games at 2 ms, and 24.1 against 26.7 plies at one second in a single run |

## Checks

- 166 tests pass, including two new ones in `tests/test_terminal_search.py` that fail on `d3577d0`, and native and Wasm parity in all three bundles.
- `check-core` verified 50,000 positions with assertions on, and `tests/browser_search.mjs` passes.
- `tests/browser_search.mjs` waits a fixed time for background searches, so it can fail while other programs keep the processor busy. Both this version and `d3577d0` failed some runs during a training job. On an idle computer it passes.
- Depth-10 searches with `tournament-belgian-3`, depth-9 searches with `kyle`, and depth-9 searches with 60 plies left gave the same moves, scores and node counts as `d3577d0` on the 21 positions.
- At depth 8 with exactly eight plies left, the same 21 positions take about five times the nodes. The matches above include that cost.
