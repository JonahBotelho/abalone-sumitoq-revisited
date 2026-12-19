# Shared C search measurements

**The engine now uses a faster evaluator with the existing search strategy.** At depth 10, `tournament-belgian-3` searched the same tree 1.21× as fast on native, 4.46× as fast on threaded Wasm and 4.17× as fast on single-threaded Wasm. Presets without the network stayed close to parity. At one second per move the faster engine scored 53.5% against the original over 144 games. The best of four strategy trials scored 51.9% against the optimized engine over 288 games. Both intervals included 50%.

These results compare a fresh build of `deafd1c` with the incremental evaluator in `610670a` on `perf/optimization-improvements`. The browser and Python still use the same rules, evaluation and search. The agent registry, nine weights, generation 3 network (`243daa978066abb5`) and opening book are unchanged. See [how the network is trained](evaluation-network.md) and the [earlier handoff](../handoff/2026-12-18-learned-eval.md).

## Fixed-depth searches

Each pair searched the same board once with each build, alternating the order. The two independent runs each covered the 21 positions in [the search fixture](../tests/fixtures/search_positions.jsonl) five times at depth 10. All 630 comparisons across native and the two SIMD bundles matched on move, score, completed depth and node count. Another 105 checked the portable build against the original single-threaded bundle. The worker count can change how the engine searches, so each comparison stays within one runtime.

| Runtime | Run 1 | Run 2 | Combined speedup (95% interval) | Median time, ms | Slowest 10% mean, ms | Million nodes/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, one thread | 1.208× | 1.203× | 1.206× (1.191–1.220) | 75.35 → 60.69 | 247.81 → 204.38 | 5.19 → 6.31 |
| Threaded Wasm | 4.512× | 4.410× | 4.461× (4.199–4.736) | 279.87 → 58.12 | 799.49 → 165.58 | 1.74 → 8.24 |
| Single-threaded Wasm | 4.194× | 4.141× | 4.167× (3.890–4.462) | 328.84 → 75.89 | 1,042.22 → 240.63 | 1.22 → 5.33 |
| Portable Wasm | 1.737× | — | 1.737× (1.641–1.835) | 334.76 → 178.10 | 1,044.34 → 573.78 | 1.20 → 2.18 |

Speedup is the geometric mean of baseline time divided by candidate time. The interval resamples positions within each layout, keeping repeats together. The bootstrap uses 20,000 draws and seed 7129. Median time and the slowest tenth summarize each build separately. Throughput divides total nodes by total elapsed time.

| Runtime | Standard | Belgian Daisy | German Daisy | Network off, all layouts |
| --- | ---: | ---: | ---: | ---: |
| Native | 1.181× | 1.209× | 1.227× | 1.014× |
| Threaded Wasm | 3.703× | 4.878× | 4.914× | 1.034× |
| Single-threaded Wasm | 3.604× | 4.458× | 4.504× | 1.050× |
| Portable Wasm | 1.560× | 1.861× | 1.804× | — |

The network-off column uses `tournament-standard` for three pairs on each position. Its native interval of 0.993–1.038 includes parity. The speedups in the other columns apply to `tournament-belgian-3`, the only preset that currently activates the network. Historical weight overrides disable it.

We measured the same binary against itself to estimate noise. Alternating entire batches produced apparent speedups of 1.006× native, 1.042× threaded Wasm and 1.110× single-threaded Wasm. We repeated the comparison with persistent processes pinned to the same CPUs and alternated the first build **for every position**. The following results use those paired calls. The earlier intervals describe position variation in the measured runs, so they do not include all the machine's timing drift.

| Warm comparison | Native | Threaded Wasm | Single-threaded Wasm |
| --- | ---: | ---: | ---: |
| Same executable on both sides, 84 pairs | 1.001× | 1.013× | 1.004× |
| `tournament-belgian-3`, 42 pairs | 1.202× | 4.470× | 4.231× |
| `tournament-standard`, 84 pairs | 1.005× | 1.006× | 1.026× |
| `kyle` at depth 9, 126 pairs | 1.011× | 1.007× | 1.012× |

The early two-pair-per-position test of `kyle` produced 0.90× native and 0.91× threaded Wasm. Neither repeated with closer alternation. The non-network results are close to parity. Additional depth-6 cases covered a push, an ejection and a late game from each side. Because native calls often lasted under 1 ms, we repeated them 25 times per process across four pairs. The mean of the slowest tenth fell from 1.59 to 1.38 ms on native, 5.22 to 2.64 ms on threaded Wasm and 3.26 to 1.79 ms on single-threaded Wasm.

In headless Chromium 140, the actual Web Worker searched all 21 boards at depth 9 in baseline, candidate, candidate, baseline order. Total search time fell by a factor of 4.79 with isolation and 4.42 without it. The moves, evaluations, scores, nodes and depths matched. The browser also completed a search after a timeout, applied a legal move and loaded the portable bundle when SIMD validation was forced to fail.

## Where the time went

A separately instrumented one-thread baseline spent about 55% of its measured cycles in evaluation at fixed depth and 58% at 300 ms. The score cache answered 859,681 of 10,031,522 evaluation calls at depth 10. Of the remaining 18,343,682 per-side network lookups, 11,953,169 missed. Only 3.35 input bits changed on average between a miss and the preceding evaluation of that side. On a second instrumented build the new evaluator updated an average of 6.14 rows across both sides, compared with 26.16 rows in a full rebuild. Evaluation accounted for 43% of instrumented cycles at depth 10 and 48% with the clock.

The evaluator now keeps the 128 unclipped input sums for the last position it evaluated. It removes rows for marbles that left and adds rows for arrivals, then applies the bias, clip and dot product. Each worker needs 272 bytes in place of two arrays of 1,024 entries of 264 bytes each, saving 540,400 bytes. Copying a search position requires no extra data. See [the network implementation](evaluation-network.md) for dispatch and arithmetic details.

- Early native comparisons with full input sums gained about 11% with AVX2 and 16% with AVX-512BW. Updating the sums incrementally also helped with SSE2 alone. The final binary checks CPU features and OS support for saving the vector registers before selecting an implementation.
- WebAssembly SIMD128 made the dots and additions cheaper. Enabling automatic loop vectorization at the same time slowed the network-off control to 0.76–0.84× on repeated trials. Disabling loop vectorization with `-fno-vectorize` restored the control while retaining explicit SIMD. Disabling only SLP vectorization left a slowdown.
- The original transposition table returned 1,295,875 hits on 10,667,745 probes at fixed depth. Lookup and storage took about 8% and 5% of instrumented cycles. Changing alignment, prefetching a second cache line, skipping stale entries earlier and tuning the evaluation cache sizes gave inconsistent or negligible end-to-end gains. Those experiments were dropped.
- Packing array indices into move keys, removing a previously tried move before ranking, and tracking a minimum while ranking failed to improve fixed-depth speed. Generating only pushes and required hints once quiet moves could be pruned initially measured 1.072×. With per-position alternation that fell to 1.016× native, 1.007× threaded Wasm and 1.003× single-threaded Wasm. The single-threaded timed run lost about 1% of throughput. We left the simpler generator in place.
- The Windows thread profiler measured 768–782 cycles per node before and 638–642 after on 10,680,892 nodes. No hardware branch or cache-miss counters were active. The lookup counts above come from the engine. Instrumentation adds overhead, so the speed tables use release builds without it.

## Time-limited searches

Each row includes every position twice per build (42 searches), including timeouts. The cap was 25. Native used four helpers, threaded Wasm its built-in pool of four and single-threaded Wasm none. Native timing includes the Python search adapter. The Wasm harness times the engine call inside Node. These are engine budgets. The game clients separately reserve 100 ms and subtract elapsed turn time.

| Budget | Runtime | Million nodes/s | Mean completed depth | Reached 20 | Reached 25 |
| --- | --- | ---: | ---: | ---: | ---: |
| 300 ms | Native | 19.94 → 24.46 | 15.29 → 15.62 | 1 → 1 | 0 → 0 |
| 300 ms | Threaded Wasm | 4.74 → 23.53 | 11.93 → 15.76 | 0 → 2 | 0 → 0 |
| 300 ms | Single-threaded Wasm | 1.37 → 5.64 | 10.74 → 14.24 | 0 → 0 | 0 → 0 |
| 1 s | Native | 19.15 → 23.03 | 17.43 → 18.10 | 4 → 13 | 0 → 0 |
| 1 s | Threaded Wasm | 4.63 → 23.03 | 14.64 → 18.05 | 0 → 10 | 0 → 0 |
| 1 s | Single-threaded Wasm | 1.37 → 5.85 | 13.52 → 16.21 | 0 → 2 | 0 → 0 |
| 5 s | Native | 18.46 → 22.45 | 21.02 → 21.43 | 33 → 36 | 1 → 3 |
| 5 s | Threaded Wasm | 4.37 → 21.79 | 18.29 → 21.48 | 14 → 37 | 0 → 3 |
| 5 s | Single-threaded Wasm | 1.29 → 5.12 | 16.29 → 18.48 | 2 → 9 | 0 → 0 |

One of the 378 optimized calls exceeded its budget by more than 1 ms. On German Daisy at ply 9, a threaded Wasm call lasted 5,051.73 ms. The next largest overrun was 0.30 ms. Repeating the outlier position in one persistent process per build produced no overrun above 1 ms in six five-second and twelve 300 ms searches per build. Each interruption was followed by both a normal and a forced-serial depth-5 search. Both matched fresh reference calls, including node count.

At the normal depth-11 cap and 300 ms, native finished 20 of 21 boards on both builds. Threaded Wasm went from 6 to 20, and single-threaded Wasm from 2 to 17. With the network off at cap 25, the 300 ms runs averaged 16.24 → 16.31, 16.71 → 16.90 and 15.43 → 15.36 plies respectively. A separate three-pair repeat gave 16.13 → 15.90, 16.03 → 16.35 and 14.56 → 14.56. There is no consistent depth gain without the network.

Some individual layouts varied even with the network on. At five seconds the original native engine averaged 21.93 plies on standard against 21.71 after the change, despite 20% higher throughput. A separate two-pair repeat on just those seven positions gave 21.64 → 22.71. These additional checks are excluded from the main estimates.

Native throughput at 300 ms scaled as follows on this machine. The one-worker setting runs the fast serial search. Larger values choose the number of helpers available to the coordinator. Parallel search can visit different nodes depending on scheduling.

| Worker setting | 1 | 2 | 4 | 5 | 8 | 11 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original million nodes/s | 6.03 | 12.01 | 19.18 | 21.24 | 31.64 | 34.80 |
| Optimized million nodes/s | 7.03 | 14.02 | 21.86 | 27.81 | 38.02 | 43.73 |
| Optimized mean depth | 14.67 | 14.90 | 15.43 | 15.62 | 16.14 | 15.76 |

### Timed searches in Chromium

A separate headless Chromium 140 run used the actual Web Worker on the ply-18 position of each layout, twice per build and budget in each mode. The table gives mean completed depth, original → optimized. These six calls per build in each cell are a browser check. The larger timed table above uses Node and all 21 positions.

| Worker | 300 ms | 1 s | 5 s |
| --- | ---: | ---: | ---: |
| Threaded with isolation | 11.50 → 16.17 | 14.67 → 16.67 | 17.00 → 20.00 |
| Single-threaded without isolation | 9.67 → 14.00 | 11.50 → 16.50 | 16.33 → 17.00 |

All 72 timed calls returned legal moves. We applied each move and checked that the worker could run a forced-serial depth-5 search on the original position immediately after the timed call. The follow-ups agreed on move, score and nodes across builds and modes. No call exceeded its engine budget by 1 ms.

## Playing strength

The [previous handoff](../handoff/2026-12-18-learned-eval.md#tried-and-ruled-out-dont-repeat) records eight unsuccessful changes to pruning settings. We left the weights and pruning margins alone and tried four separate changes to deep timed search. A deadline and a cap of at least 20 activate that policy. The match driver limits depth to the remaining plies, so the normal policy returns near the end of each game.

- **Eject** ranks ejections ahead of other pushes in full and tactical searches. It preserves existing priority hints, including the transposition move and any killer move.
- **Rescue** temporarily disables reverse futility, futility and late-move pruning on shallow positions where an opponent could eject a marble on its next turn. This allows the engine to consider quiet defensive moves.
- **Retain** reduces the effective depth of tactical table entries when choosing an entry to evict. Three plies of push-only search count like one full ply. Lookup still uses the exact stored depth and bound.
- **Reply** tries the last successful response to the previous move after a transposition hint and before the killer move. It checks legality on the current board and keeps replies local to a worker.

Each trial passed the 50,000-board invariant checks, the 960-position replay, parity tests on native and all three Wasm builds, and controls for the normal policy. The checks included a forced collision between four table entries, comparing ejection threats against actual legal moves, and comparing search order against real captures. A flat bonus in the first ejection prototype lost to a high history rank on board 623. The tested version assigns separate priorities to ejections and ordinary pushes. All 16 registered presets produced legal moves at a cap of 25 and 120 ms per move on each build.

A separate instrumented native build ran each policy on one thread twice over the 21 positions at 300 ms. The table gives the percentage of move cutoffs found on the first searched move in full search and push-only quiescence, and the percentage of successful transposition table probes. A high first-move rate can coincide with fewer completed plies.

| Policy | Full search | Quiescence | Table hits | Mean depth |
| --- | ---: | ---: | ---: | ---: |
| Speed build | 86.94% | 68.46% | 12.13% | 14.67 |
| Eject | 86.50% | 70.81% | 12.09% | 14.26 |
| Rescue | 89.92% | 68.91% | 10.30% | 13.24 |
| Retain | 87.65% | 69.00% | 12.54% | 14.00 |
| Reply | 84.09% | 68.27% | 10.82% | 13.62 |

Each scored game starts with three seeded moves and ends at six captures or 80 plies. Each opening gets both colors on native, threaded Wasm and single-threaded Wasm, with equal representation for the three layouts. Each game uses persistent processes, bypasses the book and pondering, and excludes the last move from repeated positions when possible. We replayed the saved moves and checked the openings, legality, captures, clocks and depth limits. An 18-game dry run against the same build at depth 5 and a 12-ply limit scored 4 wins, 11 draws and 3 losses. Seven reversed pairs followed identical lines, including all three single-threaded pairs.

Native and threaded Wasm took turns on five physical cores. Single-threaded Wasm ran on the sixth. Both competitors within a runtime had identical CPU affinity. Each reported score awards one point for a capture lead and half a point for a tie. Tiebreaks by time are separate. Small screens and longer-clock games are descriptive.

The four screens used seeds 81201–81202. We ranked the trials by total score. For ties we would compare their lowest score across runtimes, then net captures, then use the order above. We chose one finalist before opening the 1-second validation set (82301–82308). The primary rule allowed a second set (83301–83308) only for a lead with an interval spanning 50%. Each of the two possible looks uses a two-sided 97.5% bootstrap interval. Resampling retains all six games on an opening together, within layout. Elo is 400 log₁₀(score / (1 − score)). A policy change required a lower bound above 50%, no runtime with an interval wholly below 50%, and a score of at least half in the 5-second check on 84501–84502.

### 300 ms screens

Results are wins–draws–losses for the trial. The clock column counts capture ties in which the trial spent less or more total search time. After three unclocked opening moves, White has one more clocked turn in an 80-ply game. Swapping colors gives each engine that extra turn once per pair. Net captures sum the trial's capture lead over all games.

| Change | Native | Threaded Wasm | Single-threaded Wasm | Total | Score | Clock | Net captures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eject | 3–6–3 | 4–5–3 | 3–6–3 | 10–17–9 | 51.4% | 8–9 | +2 |
| Rescue | 2–7–3 | 3–5–4 | 4–5–3 | 9–17–10 | 48.6% | 13–4 | −4 |
| Retain | 3–5–4 | 0–9–3 | 4–5–3 | 7–19–10 | 45.8% | 9–10 | −3 |
| Reply | 3–6–3 | 3–6–3 | 2–6–4 | 8–18–10 | 47.2% | 11–7 | +1 |

Eject was the only trial to score above 50%. Its first-move cutoff rate improved in quiescence by 2.35 percentage points and fell in full search by 0.44 points. With only six openings per change, the size of any advantage remains uncertain.

### One-second validation

**Keep the existing search strategy.** Eject led by one game in the first batch, triggering the planned expansion. Across 48 new openings the combined score was 51.9%. The 97.5% interval includes 50%, so the data still allow a small loss in strength. The first two rows split the combined result by batch. The next two groups split the same 288 games by runtime and by layout. Mean depths compare the opponent with Eject across all searched plies.

| Sample | Games | W–D–L | Score | 97.5% interval | Elo (97.5% interval) | Clock | Mean depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First batch | 144 | 42–61–41 | 50.35% | 45.14%–55.21% | +2 (−34 to +36) | 34–27 | 15.79 → 15.71 |
| Second batch | 144 | 44–66–34 | 53.47% | 48.26%–58.33% | +24 (−12 to +58) | 28–38 | 15.83 → 15.75 |
| **Combined** | 288 | 86–127–75 | 51.9% | 48.3%–55.4% | +13 (−12 to +38) | 62–65 | 15.81 → 15.73 |
| Native | 96 | 31–41–24 | 53.6% | 47.9%–59.4% | +25 (−14 to +66) | 22–19 | 16.53 → 16.51 |
| Threaded Wasm | 96 | 31–40–25 | 53.1% | 45.3%–60.9% | +22 (−33 to +77) | 20–20 | 16.33 → 16.22 |
| Single-threaded Wasm | 96 | 24–46–26 | 49.0% | 41.7%–56.3% | −7 (−58 to +44) | 20–26 | 14.57 → 14.46 |
| Standard | 96 | 4–88–4 | 50.0% | 47.4%–52.6% | 0 (−18 to +18) | 42–46 | 16.62 → 16.59 |
| Belgian Daisy | 96 | 43–23–30 | 56.8% | 50.0%–63.5% | +47 (0 to +97) | 9–14 | 15.32 → 15.18 |
| German Daisy | 96 | 39–16–41 | 49.0% | 41.1%–56.8% | −7 (−62 to +47) | 11–5 | 15.49 → 15.42 |

Eject gained seven net captures over the 288 games. It searched about 2% fewer nodes per second in each runtime. Most of the score gain came on Belgian Daisy. On standard, 88 of 96 games finished level on captures. These layout splits are exploratory. No strategy passed the rule for adoption.

### Longer games and other presets

The 5-second check used six more openings. Eject scored 54.2% and finished with equal total captures. Its three-game margin came from Belgian Daisy. All twelve standard games were drawn on captures. Eject spent more time than its opponent in 17 of the 21 drawn games, so using a time tiebreak would reverse the result. With so few openings and no clear primary gain, this result leaves the decision unchanged.

| Trial | Native | Threaded Wasm | Single-threaded Wasm | Total | Score | Clock | Net captures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tournament-belgian-3`, 5 s | 3–7–2 | 3–7–2 | 3–7–2 | 9–21–6 | 54.2% | 4–17 | 0 |
| `tournament-standard`, 300 ms | 2–3–7 | 3–5–4 | 3–6–3 | 8–14–14 | 41.7% | 8–6 | −18 |
| `jonah`, 300 ms | 3–6–3 | 4–4–4 | 5–3–4 | 12–13–11 | 51.4% | 5–8 | +4 |

The two other presets used separate openings at 300 ms. With `tournament-standard` (seeds 84701–84702, quiescence cap 9), Eject scored 41.7% and gave up 18 net captures. The standard layout contributed +3 captures, Belgian Daisy −8 and German Daisy −13. The match replays showed a two-capture lead after 40 plies, a deficit of ten after 61 plies and another eight lost when both builds had returned to the normal policy. Mean depth differed by just 0.05 plies. With `jonah` (84801–84802, no quiescence), the trial finished one win ahead. These controls give no reason to change ordering across presets.

### Optimized evaluator against the original

This comparison isolates the evaluator speedup. Both engines use the same search policy and network. A faster evaluation lets more of the iterative search finish before the clock stops. The resulting move can change even when fixed-depth searches match exactly.

We used seeds 85101–85102 at 300 ms and 86101–86104 at one second. In the first 72 one-second games, threaded Wasm scored 4–10–10 (37.5%, interval 25–50%). To check for a repeatable drop we added a single exploratory replication of the same size on 87101–87104. This was a follow-up to the speed control, separate from the two planned looks at strategy. Threaded Wasm then scored 7–14–3. Native went from 5–11–8 to 5–14–5, and single-threaded Wasm from 8–15–1 to 10–12–2.

| Sample | Games | W–D–L | Score | 97.5% interval | Elo (97.5% interval) | Clock | Mean depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **300 ms** | 36 | 15–17–4 | 65.3% | 58.3%–72.2% | +110 (+58 to +166) | 8–9 | 10.57 → 12.54 |
| Native | 12 | 5–7–0 | 70.8% | 58.3%–83.3% | +154 (+58 to +280) | 1–6 | 12.95 → 13.54 |
| Threaded Wasm | 12 | 4–6–2 | 58.3% | 50.0%–66.7% | +58 (0 to +120) | 3–3 | 10.21 → 13.28 |
| Single-threaded Wasm | 12 | 6–4–2 | 66.7% | 50.0%–83.3% | +120 (0 to +280) | 4–0 | 8.54 → 10.81 |
| 1 s first set | 72 | 17–36–19 | 48.6% | 42.4%–53.5% | −10 (−53 to +24) | 25–11 | 13.14 → 15.15 |
| 1 s repeat | 72 | 22–40–10 | 58.3% | 53.5%–63.9% | +58 (+24 to +99) | 26–14 | 13.61 → 15.66 |
| **1 s combined** | 144 | 39–76–29 | 53.5% | 48.3%–58.3% | +24 (−12 to +58) | 51–25 | 13.37 → 15.41 |
| Native | 48 | 10–25–13 | 46.9% | 38.5%–54.2% | −22 (−81 to +29) | 13–12 | 15.56 → 16.07 |
| Threaded Wasm | 48 | 11–24–13 | 47.9% | 38.5%–56.3% | −14 (−81 to +44) | 23–1 | 13.21 → 16.36 |
| Single-threaded Wasm | 48 | 18–27–3 | 65.6% | 59.4%–71.9% | +112 (+66 to +163) | 15–12 | 11.34 → 13.79 |

Over the two one-second batches, the improvement in completed depth held across all three runtimes. The strongest evidence for better play was in single-threaded Wasm, which finished ahead in both sets. The combined scores for native (46.9%) and threaded Wasm (47.9%) both have intervals spanning 50%. These results do not establish a general increase in playing strength. The optimized engine used less total search time in 51 of 76 capture ties at one second. It finished with 11 more captures overall, split −7 native, −5 threaded Wasm and +23 single-threaded Wasm.

### Deadlines in match play

All 720 scored games and 18 driver checks passed replay. The scored games included 55,214 timed moves across both seats. Of those, 722 exceeded the search budget by more than 1 ms, 80 by more than 10 ms, one by more than 50 ms and none by more than 100 ms.

The largest overrun was 79.44 ms in the optimized native engine on Belgian Daisy (seed 84502, ply 35). We restored the four positions with the largest native overruns, including any repeated-move exclusions, and alternated both builds with the same CPU affinity and five-second budget. Eleven searches per build gave maximum overruns of 0.44 ms on the original and 0.26 ms on the optimized engine. Each was followed by a depth-5 search with no deadline. All 22 matched the corresponding fresh search on move, score, depth and node count. The large overruns did not recur. The client reserve also needs to cover other turn overhead, so these results cannot guarantee a deadline on a busy machine.

## Correctness and compatibility

- The 960-position replay had zero differences. It checks legal moves in public order, one-hot features and selected searches. It is separate from the 960 primary fixed and control comparisons.
- The C invariant suite checked 50,000 seeded boards, 5,256,794 legal moves, 141,564 pushes and 42,794 ejections. It ran under MSVC and Clang on Windows. Debug checks compare unclipped sums and dot products with fresh scalar calculations.
- Forcing SSE2, AVX2 and portable C on the same AVX-512-capable host passed the invariants, replay, network tests, native parity and a depth-10 comparison. The production dispatcher uses the OS and CPU capabilities.
- All 157 tests on the speed build passed, including the native and Wasm parity suites. Wasm tests check the shipped network for both players against the Python reference and repeat searches on a persistent worker pool. The Windows executable passed archive verification and its state smoke test. A terminal human-vs-AI session completed two live AI replies.
- The two SIMD binaries contain the signed vector dot product. The portable one contains no SIMD loads or dot products. All contain `i64.popcnt`, and only the threaded one contains atomics. Bundle sizes are 120,756, 99,920 and 96,837 bytes for threaded, single-threaded and portable respectively. The worker loads only the selected bundle under normal operation.

## Reproducing the comparison

The test machine had an AMD Ryzen 5 9600X with six cores and twelve logical processors on Windows x64. Builds used CPython 3.12.10 and MSVC 14.44 (`/O2 /GL`, link with `/LTCG`), Emscripten 7.0.3 (`-O3 -flto`), Node 24.11.1 and Chromium 140. Emscripten warned about Binaryen 134 versus expected 133 and JavaScript performance with pthread memory growth. The native and Wasm parity suites ran without skips. The original depth-12 timeout test could occasionally finish in 50 ms, so we changed it to depth 19 at 25 ms to exercise interruption under the normal policy. Depth 25 retained separate deep-timeout coverage. This run provides no measurements for Linux, macOS, ARM, phones or a physical CPU lacking AVX2.

To compare against the original, build it in a separate directory. This also leaves a runnable copy of the old engine for rollback. Use a new output directory for each run.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
git archive --format=zip --output=build/original.zip deafd1c
Expand-Archive build/original.zip build/original
Push-Location build/original
python setup.py build_ext --inplace --force
python scripts/build_wasm.py
Pop-Location
python setup.py build_ext --inplace --force
python scripts/build_wasm.py
python -m unittest tests.test_native_parity tests.test_wasm_parity -v
python scripts/benchmark_native.py check-core
python -m unittest discover -s tests -v
node tests/browser_search.mjs
```

Run the paired commands from the current checkout. The benchmark loads the extension or JS and Wasm pair from the selected directories. Never substitute the old weight fixture. For the Wasm runs change the mode to `st` for single-threaded timing. The original had no scalar-specific filename. To use `--wasm scalar` for both sides, copy the old `abalone_engine_st.js` and `.wasm` under the additional `abalone_engine_st_scalar` names in the old bundle directory and keep the originals alongside them.

```powershell
$positions = 'tests/fixtures/search_positions.jsonl'
$agent = 'tournament-belgian-3'
foreach ($batch in 1, 2) {
    python scripts/benchmark_native.py --engine . --workers 1 paired --baseline build/original --preset $agent --positions $positions --max-moves 80 --depths 10 --pairs 5 --batches 1 --output "build/native-$batch.jsonl"
    foreach ($mode in 'mt', 'st') {
        python scripts/benchmark_native.py --engine abalone/static/wasm paired --wasm $mode --baseline build/original/abalone/static/wasm --preset $agent --positions $positions --max-moves 80 --depths 10 --pairs 5 --batches 1 --output "build/$mode-$batch.jsonl"
    }
}
python scripts/benchmark_stats.py timings build/native-1.jsonl build/native-2.jsonl
python scripts/benchmark_native.py --engine . --workers 4 paired --baseline build/original --preset $agent --positions $positions --max-moves 80 --depths 25 --budget-ms 1000 --pairs 2 --batches 1 --output build/native-timed.jsonl
python scripts/benchmark_stats.py timings --budget-ms 1000 build/native-timed.jsonl
```

Change the clock and output filename for each timed run. Set `--preset tournament-standard` for the network-off control.

For a head-to-head comparison of the optimized and original engines, use the same build directories. This example plays the one-second speed control. Each invocation covers every layout and both colors. Use seed 87101 for the replication. For the shorter control, set seed 85101, two pairs and 300 ms. Give each run distinct filenames.

```powershell
$gameSettings = @('--preset', 'tournament-belgian-3', '--depth', '25', '--budget-ms', '1000', '--max-moves', '80', '--opening-plies', '3', '--seed', '86101', '--pairs', '4')
python scripts/benchmark_native.py --engine . --workers 4 match --baseline build/original @gameSettings --output build/games-native.jsonl
foreach ($mode in 'mt', 'st') {
    python scripts/benchmark_native.py --engine abalone/static/wasm match --wasm $mode --baseline build/original/abalone/static/wasm @gameSettings --output "build/games-$mode.jsonl"
}
python scripts/benchmark_stats.py games build/games-native.jsonl build/games-mt.jsonl build/games-st.jsonl
```

For the [strategy trials](benchmarking-and-tuning.md#measuring-playing-strength-across-builds), use a clean build of `610670a` as the opponent and a separate copy with one experimental change as the candidate. The local results archive (`build/perflab/search-results.zip`, outside Git) contains the trial patches, command logs and moves. Each 144-game set uses eight pairs per layout per runtime. Include all six output files from the two sets in one call to `benchmark_stats.py games` for the combined result. Opening seeds reproduce the starts. Timed moves also depend on scheduling.
