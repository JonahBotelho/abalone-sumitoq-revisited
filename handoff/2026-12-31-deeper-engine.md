# Bigger evaluation network and a table that carries over between turns

- **Branch:** `perf/stronger-eval`, on top of `94aef39`
- **Full write-ups:** [evaluation network](../docs/evaluation-network.md) and [engine performance](../docs/engine-performance.md#what-changed)
- **Preset:** only `tournament-belgian-3` has a network, so only it gets the new evaluation. The search changes apply to every preset in deep timed searches (a clock and a requested depth of 20 or more).

## Result

Against the previous version (`94aef39`) over all three layouts, complete games, paired openings with colors reversed, one thread per side and one second per move:

| Games | Wins | Draws | Losses | Elo | Average depth |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 402 | 205 | 126 | 71 | **+120 [+98, +144]** | 15.59 against 13.88 |

By layout: Belgian Daisy +142, German Daisy +161, standard +63.

With four threads per side and the same clock, 120 fresh games gave 53 wins, 44 draws and 23 losses, or +89 Elo [+53, +127], at average depth 17.48 against 15.38. By layout: Belgian Daisy +117, German Daisy +98, standard +53.

The search changes also helped presets without a network. Same setup at 50 ms per move, 300 games each:

| Preset | Wins | Draws | Losses | Elo |
| --- | ---: | ---: | ---: | ---: |
| `tournament-standard` | 140 | 85 | 75 | +76 [+47, +107] |
| `kyle` | 149 | 76 | 75 | +88 [+57, +119] |
| `jonah` | 162 | 37 | 101 | +72 [+34, +111] |

Finished depth with 19 helper threads on the 21 positions in `tests/fixtures/search_positions.jsonl`, i7-13650HX laptop, depth limit 30 for both:

| Time per move | Average | Median | Range | Reached 30 |
| --- | ---: | ---: | ---: | ---: |
| Previous version, 5 s | 21.67 | 22 | 17–25 | 0/21 |
| This version, 5 s | 23.81 | 24 | 19–28 | 0/21 |
| This version, 15 s | 26.48 | 26 | 22–30 | 1/21 |
| This version, 30 s | 27.33 | 28 | 24–30 | 4/21 |
| This version, 60 s | 28.95 | 30 | 23–30 | 14/21 |

In desktop Chrome with the threaded Wasm engine and five seconds, the first six plies on each layout averaged depth 20.6 against 18.9 (three runs of this version and two of the previous one).

With the same threads, a full depth-30 search of the starting position took 84 s on Belgian Daisy and 45 s on German Daisy. Standard took 353 s. This is selective search, as before: many lines are cut shorter than the stated depth.

## What changed

- **The network is now the whole evaluation.** It grew from 128 to 512 units, squares each clipped unit and has a separate output for each side to move: 64,002 parameters in a 128,100-byte blob (format version 3). It no longer adds to the weighted score. Fingerprint `573cbd16fc254b60`.
- **Training data has varied starts.** `scripts/network_selfplay.py` now scrambles openings, restarts from earlier positions and sometimes removes marbles. The new run gave 28,472 games and 2,849,401 positions, 19% draws. The network was trained on all five runs, 15,311,551 positions.
- **The transposition table survives between turns** in deep timed searches, for one thread and for many. Keys are mixed with the root player, weights, network and settings. The one-thread table grew from 6 to 24 MiB (12 MiB in the browser).
- **A better move from an unfinished iteration is played** when the clock runs out.
- **Only the first ply of the push search uses the table**, and the main thread starts from half of its last move history.
- **The highest depth you can ask for is 30** instead of 25.
- Fixed-depth searches still start with an empty table, and the other presets keep their weighted evaluation.

## Numbers behind each decision

Paired games with colors reversed. Interval is 95%. Search trials used Belgian Daisy and German Daisy, one thread per side unless noted.

| Change | Per move | Games | Elo |
| --- | ---: | ---: | ---: |
| Kept table with the unfinished-iteration move | 50 ms | 800 | +46 [+29, +63] |
| The same, fresh openings | 150 ms | 500 | +47 [+27, +67] |
| The same, 4 threads per side | 150 ms | 200 | +31 [+5, +58] |
| Push search table limit with kept history | 50 ms | 2,000 | +17 [+7, +27] |
| The same, fresh openings | 150 ms | 800 | +19 [+4, +33] |
| Network trained on all five runs vs the first four, 3 layouts | 50 ms | 1,000 | +10 [−2, +22] |

## Tried and left out

All with the new network. Matches of up to 800 games, stopped early once a gain was out of reach.

| Idea | Per move | Elo |
| --- | ---: | ---: |
| Reduce late moves at the root from move 5 | 50 ms | +12 [−3, +27] |
| The same, fresh openings | 150 ms | +2 [−13, +16] |
| The same on top of the final search | 150 ms | +3 [−10, +17] |
| Root reductions from move 3 | 50 ms | −15 [−32, +2] |
| Root reductions from move 8 | 50 ms | 0 [−15, +15] |
| Milder root reductions from move 5 | 50 ms | +5 [−10, +20] |
| Correction history | 50 ms | 0 [−15, +16] |
| History-based late move reductions | 50 ms | −9 [−26, +8] |
| Singular extensions | 150 ms | −2 [−20, +15] |
| Singular extensions with multi-cut | 150 ms | −7 [−26, +12] |
| Wider reverse futility margin when a marble can be ejected | 50 ms | −14 [−35, +7] |
| No null move when a marble can be ejected | 50 ms | −1 [−17, +15] |
| Reductions that depend on whether the position improves | 50 ms | −17 [−43, +8] |
| The same for the reverse futility margin | 50 ms | −4 [−20, +12] |
| Reduce more when the table move is a push | 50 ms | −19 [−43, +6] |
| Full reduction for late pushes that eject nothing | 50 ms | −19 [−44, +7] |
| Tighter reverse futility margin | 50 ms | −20 |
| Only ejections after 4 plies of push search | 50 ms | −6 |

- **Root reductions finish about half a ply deeper without playing better** (12.43 against 11.88 plies at 150 ms). Depth by itself is not strength, so they stayed out.
- A shallow search predicts a deep one well (standard deviation 0.11 marbles for depth 4 against 8), but probcut did not reduce the nodes needed for a given depth. It does with the later root windows, see [depth 30](2026-12-31-depth-30.md).
- A larger shared table (2^23 entries) reached less depth than 2^21.
- Training without the generation 1 data gave −2 [−14, +11].

## Checks

- 157 tests pass (1 skipped), including native and Wasm parity in all three bundles. `check-core` verified 50,000 positions with assertions on.
- The opening book was rebuilt with the new network, first at depth 25 (25 minutes and 54 billion nodes, where the previous book needed 52 minutes and 101 billion) and then at depth 30: 179 positions in 2 hours 35 minutes and 393 billion nodes. It now also covers searches that ask for depth 26 to 30.
- The depth-30 book changes 32 of the 179 moves. Both moves were played out from those positions, 768 games at 200 ms per move. The new moves scored 0.533 and the old ones 0.546, a gap of −0.013 [−0.040, +0.014], so the deeper book is not measurably stronger or weaker.

## Pitfalls

- Windows can move a background process to the efficiency cores. On this laptop that cut one depth measurement from 44 to 13 million nodes per second, so check the node rate before trusting a timing.
- Repeating a deep timed search on the same position in one process continues from the kept table. Time each pass in a new process.
- Anything that changes how a position is scored or searched must go into the salt in `shared_tt_begin`.
- The vector kernels need a hidden width that is a multiple of 256.
- A new blob needs `embed_network.py`, a forced native build, the Wasm build and a new opening book.
