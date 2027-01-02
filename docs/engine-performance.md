# Tournament Belgian Daisy 3 performance report

16 December 2026 · Standard, Belgian Daisy and German Daisy · Baseline `398f17a`

## Update of 31 December 2026

A larger [evaluation network](evaluation-network.md) and a table that is kept between turns made `tournament-belgian-3` both stronger and deeper. In 402 complete games at one second per move and one thread per side, it scored 205 wins, 126 draws and 71 losses against the previous version, or +120 Elo with a 95% interval from +98 to +144. With four threads per side, 120 more games gave +89 Elo, with an interval from +53 to +127. The search changes alone gave `tournament-standard`, `kyle` and `jonah`, which have no network, between +72 and +88 Elo over 300 games each at 50 ms per move. On the 21 positions below with 19 helpers and five seconds, average finished depth rose from 21.7 to 23.8 and the deepest from 25 to 28. With 60 seconds per position, 14 of the 21 finished depth 30. A second round the same day changed only the deep timed search. In 400 games at one second per move and one thread per side it scored 145 wins, 164 draws and 91 losses against the version above, or +47 Elo with an interval from +29 to +66. With four threads per side, 120 games gave +47, from +16 to +77. On the 21 positions with 19 helpers and five seconds, average finished depth rose from 23.1 (one run) to 29.5 (five runs), and 87 of the 105 searches finished depth 30. In nine games at five seconds per move, 343 of 360 turns did. Belgian Daisy and German Daisy reached it almost every time. The standard layout is harder: its opening position stopped at 26. The [depth 30 note](../handoff/2026-12-31-depth-30.md) has the details.

The older sections describe the first round of this work and were measured before the network existed. The [handoff note](../handoff/2026-12-31-deeper-engine.md) lists each change with its match and the ideas that did not help.

## Findings

**The native engine reached depth 20 or higher in 21 of 21 sampled positions with a five-second search budget.** The original reached it in zero. Median completed depth rose from 17 to 24, and mean elapsed time changed from 4.07 to 4.03 seconds. Five positions reached depth 25. All these measurements used live search with the opening book disabled.

**The updated agent scored 71.9% against the original in 192 timed games**, with 110 wins, 56 draws and 26 losses. It led on each layout. These matches tested playing strength at 250 ms per move. The five-second measurements above tested speed.

The improvement came from three sources. The shared C engine processes the same search tree faster. A new timed search policy spends more of the clock on promising lines. Two rounds of self-play changed how `tournament-belgian-3` judges positions. Fixed-depth games with only the weights changed scored 162 wins, 121 draws and 69 losses over every legal first move, with the clearest improvement on German Daisy.

**The result is an observed range on this machine.** Depth 25 on every turn remains an open goal. The depth is the last completed iteration of selective alpha-beta. Individual branches can be shorter, and tactical pushes can extend the search by up to nine plies. A reported depth of 25 does not mean that every legal sequence was searched for 25 moves.

## Live search measurements

The test machine ran 64-bit Windows on a Ryzen 5 9600X with six cores and twelve logical processors. The native engine used CPython 3.12 and MSVC. Node 24 ran the WebAssembly timing tests. Position setup, browser loading and opening lookups were outside the clock.

### Native search with five seconds per position

Both engines searched [the same 21 positions](../tests/fixtures/search_positions.jsonl) with 11 helpers, a cap of 25 and an 80-ply game limit. Each layout contributed positions at plies 0, 1, 9, 18, 31, 46 and 53. The baseline used the original engine and weights. The updated search used the second fit described below.

| Layout | Original median depth | Updated median depth | Updated range | Reached 20+ | Reached 25 | Mean search time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 18 | 24 | 22–25 | 7/7 | 3/7 | 3.98 s |
| Belgian Daisy | 17 | 23 | 21–25 | 7/7 | 1/7 | 3.93 s |
| German Daisy | 16 | 23 | 21–25 | 7/7 | 1/7 | 4.19 s |
| **All layouts** | **17** | **24** | **21–25** | **21/21** | **5/21** | **4.03 s** |

Aggregate throughput rose from 28.6 to 42.0 million nodes per second. The slowest measured call took 5.006 seconds. These were development measurements with one run per position, taken before the last move-ordering and cache refinements. Parallel scheduling can change the result. A larger repeat on the final build is the first follow-up.

### Browser engines and single-threaded play

The threaded Wasm engine completed depth 20 in **23 of 24 searches** within five seconds in Node. This was a separate test capped at 20, with two passes over four positions per layout. Standard and German Daisy each completed 8 of 8. Belgian Daisy completed 7 of 8, with the other search reaching 19. Mean search time was 1.40 seconds. Six helpers also completed 23 of 24 and eight completed 21 of 24, so the browser keeps four.

On one native thread with three seconds and a cap of 25, the smaller table reached depth 20 on 7 of 12 positions. Standard reached it on 3 of 4 and German Daisy on 4 of 4. Belgian Daisy reached depths 17–19 in those four trials. This is a useful target for further work on constrained devices. The single-threaded Wasm fallback was tested for correctness and fixed-depth speed separately.

### Speed with the same search tree

These earlier measurements isolated the shared C changes by freezing the original weights and requiring equal moves, scores, node counts and completed depths. Each pair used the same position from a separate set of 21 boards. Speedup is the geometric mean of paired time ratios.

| Engine | Depth | Pairs | Standard | Belgian Daisy | German Daisy | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, one thread | 10 | 63 | 1.43× | 1.44× | 1.45× | **1.44×** |
| Threaded Wasm | 9 | 84 | 1.50× | 1.66× | 1.66× | **1.61×** |
| Single-threaded Wasm | 9 | 84 | 1.79× | 1.71× | 1.70× | **1.73×** |

All 231 pairs matched on all four checks. These results measure processing speed before the final refinements. They cannot be multiplied by the later evaluation or timed-search gains.

## Playing strength under the same clock

The original and updated engines used their respective `tournament-belgian-3` weights. Each pair used the same three random opening plies with colors reversed, a cap of 25, nine plies of push quiescence and a limit of 80 plies. Neither side used the opening book or background thinking. A win earns one point and an equal capture score earns half a point. This keeps time tiebreaks separate.

### Threaded native search

The benchmark ran one game at a time, with 11 helpers and 250 ms available per turn. The 32 seeds from 5401 through 5432 produced 32 pairs on each layout. The benchmark ran the two builds in separate processes. Every move and the final capture scores were checked by replay.

| Layout | Wins | Draws | Losses | Score | Original mean depth | Updated mean depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 30 | 29 | 5 | 69.5% | 11.10 | 14.95 |
| Belgian Daisy | 39 | 18 | 7 | 75.0% | 10.69 | 14.12 |
| German Daisy | 41 | 9 | 14 | 71.1% | 10.32 | 13.82 |
| **All layouts** | **110** | **56** | **26** | **71.9%** | **10.70** | **14.30** |

The original used 186.2 ms per searched move on average and the updated agent used 188.1 ms. The updated agent captured 454 marbles to the original's 313. It used less time in 24 of the 56 drawn games, so applying the clock tiebreak gives it 134 wins in 192 games (69.8%). The depth averages include turns near the end when the remaining moves limit the search.

Treating each of the 96 opening pairs as one observation gives an approximate 95% interval of 67.1–76.6% for the score at this clock. This estimate describes variation between these openings. It cannot predict performance against humans or guarantee the same result at a longer time limit.

### Single-threaded native search

Each game used one search thread per side and 140 ms per turn. Six games ran at a time. The seeds ran from 9201 through 9224. This separate check used the selected 6 MiB table and the same baseline as the threaded games.

| Layout | Wins | Draws | Losses | Score | Original mean depth | Updated mean depth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 19 | 25 | 4 | 65.6% | 9.10 | 11.92 |
| Belgian Daisy | 28 | 14 | 6 | 72.9% | 8.75 | 11.33 |
| German Daisy | 30 | 10 | 8 | 72.9% | 8.54 | 11.26 |
| **All layouts** | **77** | **49** | **18** | **70.5%** | **8.80** | **11.51** |

Both agents averaged about 108 ms per searched move. The update won 26 of the 49 draws on time, for 103 wins in 144 games with that tiebreak. Both timed comparisons used direct native search. The subsequent Python adapter change was checked separately.

## How to play with a five-second clock

Use `tournament-belgian-3` for Standard, Belgian Daisy or German Daisy. For an interactive terminal game with the human moving first, run

```bash
python run.py cli --mode hva --human-side black --white-ai tournament-belgian-3 --layout belgian_daisy --depth 25 --move-time-s 5
```

The other layout names are `standard` and `german_daisy`. For local analysis in the Post Mortem adapter, use `python run.py postmortem --model tournament-belgian-3 --depth 25 --time-limit 5`. In the browser, choose **Human vs AI**, select **Tournament: Belgian Daisy 3**, set the AI depth to **25** and its time per turn to **5** seconds.

The preset default stays at 11, and the highest depth you can ask for is 60. No search gets there, so with a clock it means as deep as the time allows. A depth of 25 with a clock is an upper bound on live search. Removing the clock can make a high depth impractical. The browser and CLI show the depth the engine actually completed. They reserve 100 ms of the per-turn limit for applying the move and subtract any elapsed turn time. The direct benchmarks give the entire stated budget to search.

## What changed

The Python extension and both Wasm builds use the same C implementation.

- Two bitboards represent the playable cells. A move updates the affected bit masks, hash, scores and positional totals. Flat cell arrays are reconstructed for API calls.
- The engine computes legal inline and broadside groups using masks for each direction. It tries a validated hint before generating the full list and ranks the remaining moves on demand. The public legal-move order stays the same.
- Evaluation caches each color's contacts and connected groups separately. A quiet move leaves the opposing formation intact, so the engine can reuse it.
- Timed searches with a requested depth of 20 or greater use a more selective search. A root challenger first needs to beat the current best score in a narrow window. A lower bound triggers a wider search. Late moves can receive less depth, with a full-depth retry when they improve the bound. Captures receive no late-move reduction. Push quiescence remains at nine plies for this model.
- Since 31 December 2026 these searches also go two plies at a time from depth 8, open their root windows step by step, settle nodes early with a search six plies shallower (probcut) and round network scores to a sixty-fourth of a marble. Threads work on the same depth, put off moves another thread is searching and drop work another thread has finished.
- Parallel searches share completed iterations. A helper that finishes just before the deadline can supply the final result. Searches near the game limit keep the remaining move count in the position key. At the limit itself the capture lead decides, as in the game, and the evaluation ranks positions with the same lead. When an earlier move is excluded to prevent repetition, the engine keeps that turn's score separate from unrestricted visits to the same position.
- Deep timed searches on one thread use one table with four entries per bucket. This avoids resizing and rehashing mid-search. Fixed-depth work keeps its original table. If the allocation fails, the engine can still start with a small table. The table began at 6 MiB and is now 24 MiB native and 12 MiB in the browser, because it keeps its entries between turns.
- Deep timed searches keep their table between turns, for one thread and for many. Two plies later much of the tree has already been searched. Every key is mixed with the root player, weights, network and search settings, so a search only finds entries that it would have scored the same way. Older entries are replaced first. The main thread also starts from half of its previous move history.
- When the clock runs out during an iteration, a later move that already beat the previous choice at the new depth is played.
- Only the first ply of the push search uses the table in deep timed searches. Later push replies rarely repeat and pushed out more useful entries.
- The Python adapter reuses immutable move objects and calls the same immediate-win check as the browser. On 700 endgame comparisons, moves, values and candidate lists matched the previous Python implementation. Median time for the 118 immediate wins fell from 0.50 to 0.03 ms. Generating and decoding 65,574 legal moves across 960 boards took 19 ms with a warm cache, down from 370 ms.

In the original three-second single-thread comparison, before the table was kept between turns, switching to 6 MiB raised median depth from 18 to 20. In 96 color-swapped games at 220 ms per turn the smaller table scored 35 wins, 34 draws and 27 losses against the growing table. A 12 MiB alternative scored 30 wins, 31 draws and 35 losses in its own 96 games.

Three profile-guided Windows builds were also tested. The better variants gained roughly 1–2% at fixed depth with four workers. The slowest lost about 19%. The project retains the standard compiler settings.

## Fitting the evaluation

The nine existing features already include edge exposure, adjacent friendly marbles, the size of the largest connected group and supported marbles. Both fits used these features directly from the engine. This avoids adding work to every leaf.

1. Thirty depth-11 games produced 2,010 samples across all three layouts. The fit targets the average of two consecutive search scores from Black's perspective. A robust loss and regularization limit the effect of outliers. After normalizing the material value, the first update blended in 25% of the change.
2. The first 154 games of a timed search comparison provided 10,215 further samples. The engines used the first update with different search settings, a depth cap of 25 and 200 ms per move. There were 56 Standard, 50 Belgian Daisy and 48 German Daisy games. The sampled turns had a median completed depth of 13 and a range of 8–20. The second fit used the original weights for regularization and blended 40% of the normalized fit into the first update. The material value stayed fixed at 42,225.031 throughout.

| Feature | Original | First update | Second update |
| --- | ---: | ---: | ---: |
| Center | 699.233 | 683 | 685 |
| Cohesion | 132.311 | 395 | 468 |
| Cluster | 38.211 | 169 | 681 |
| Edge pressure | 95.931 | 149 | 164 |
| Formation | 155.230 | 128 | 82 |
| Push | 87.055 | 241 | 466 |
| Mobility | 15.263 | 179 | 281 |
| Stability | 39.914 | 63 | 163 |

### Checks during tuning

Each opening was played from both sides. The game limit was 80 plies. Equal captures count as a draw, independent of clock tiebreaks. The early trials below were used to choose the weights, so the independent comparisons matter more.

| Candidate against reference | Search per move | Wins | Draws | Losses |
| --- | --- | ---: | ---: | ---: |
| First update against original | Fixed depth 11 | 93 | 51 | 48 |
| First update against original | 110 ms, depth cap 25 | 69 | 32 | 43 |
| Second update against first | 130 ms, depth cap 11 | 43 | 27 | 26 |
| Second update against first | Fixed depth 11 | 69 | 73 | 50 |
| Second update against original | Fixed depth 11 | 78 | 68 | 46 |

The second update used 69% of the first update's aggregate search time at fixed depth. Its largest gain came on German Daisy. On Belgian Daisy the second update scored 21 wins, 19 draws and 24 losses against the first at fixed depth. This is one reason to test the full engine against the original on each layout.

The last row isolates the weights on the same optimized engine, with 32 distinct first moves per layout. The update used 53% of the original weights' aggregate search time. Standard scored 11 wins, 39 draws and 14 losses. The follow-up included every legal opening to check whether that small deficit persisted.

### Fixed depth across every first move

Each of the 176 legal first moves was played twice, switching the model's color. Both sides used one search thread, a depth cap of 11, nine plies of push quiescence and the same 80-ply game limit. Depth was capped by the moves remaining. These results include the 192 games above and cover some of the openings used in tuning.

| Layout | Wins | Draws | Losses | Score with half a point per draw | Draws won on time | Search time relative to original weights |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 19 | 52 | 17 | 51.1% | 45 | 61.3% |
| Belgian Daisy | 48 | 32 | 24 | 61.5% | 32 | 52.9% |
| German Daisy | 95 | 37 | 28 | 70.9% | 35 | 47.4% |
| All layouts | 162 | 121 | 69 | 63.2% | 112 | 51.4% |

Standard was close on captures. The clearest improvement there was time. The evaluator uses the same nine features throughout. The new weights reduce search time mainly by changing which lines the engine pursues. Counting the faster side as the winner of each equal-capture game gives the update 274 wins in 352 games.

See [benchmarking and tuning](benchmarking-and-tuning.md#testing-a-search-change-on-all-three-layouts) for cross-build timing, matches and the first fit. To collect fresh examples with a deeper clocked search, try

```bash
python scripts/fit_selfplay.py --agent tournament-belgian-3 --depth 25 --move-time-s 5 --workers 11 --jobs 1 --games-per-layout 10 --validation-pairs 8 --sample-dir build/training
```

This is an offline experiment that can take several hours. The script saves each completed training game for reuse and prints a candidate without changing the game. Timed training varies with hardware and scheduling. Use one worker and zero seconds for a repeatable fixed-depth experiment at a lower depth.

## Opening book

The published book contains 349 positions searched with the [evaluation network](evaluation-network.md). These cover the first move as Black, a response as White to each of the 176 legal Black openings across all layouts, and Black's second turn after each of the 170 replies to its own book opening. All 260 on Belgian Daisy and German Daisy are searched to depth 40, and so is the first move on the standard layout. Of the other 88 standard positions, 81 reached depth 36, five 34 and two 32.

The book was first built at depth 30 on a Core i7-13650HX laptop, in about 2 hours 45 minutes. Searching on from there took another 2 hours 40 minutes, with up to 500 seconds per position and four at a time. The deeper search picks another move in 65 of the 261 positions that are left when turned and mirrored ones count once. Playing both moves out at 200 ms per move, 1,560 games in total, showed no measurable difference, a gap of −0.005 with a 95% interval from −0.026 to +0.016. The [depth 40 book note](../handoff/2027-01-01-depth-40-book.md) has the details.

The next two comparisons were made with the depth-30 book. Black's second turn matters most on the standard layout. Searched live for five seconds with 20 threads, 1 of its 44 positions finished depth 30 and the average was 26.1. All 126 on the other two layouts finished it. The live move and the book move differ in 44 of the 170 positions. Playing both out at 200 ms per move, 1,056 games in total, gave the same score, a gap of 0.000 with a 95% interval from −0.020 to +0.020. So these entries save time and add depth, but are not a measured gain in strength.

Going from depth 25 to 30 picked a different move in 32 of the first 179 positions. Playing both moves out from those 32 at 200 ms per move, 768 games in total, showed no measurable difference: the new moves scored 0.533 and the old ones 0.546, a gap of −0.013 with a 95% interval from −0.040 to +0.014.

| Layout | Black's book move | Possible first moves covered as White | Time from depth 30 to 40 for Black's first move |
| --- | --- | ---: | ---: |
| Standard | `3:a1d4` | 44 | 313 s |
| Belgian Daisy | `3:i9f6` | 52 | 24 s |
| German Daisy | `2:c3e3` | 80 | 28 s |

The book stores the exact side to move, scores and board. A lookup checks the agent, weights, network fingerprint, tie break, quiescence settings and legality. A search with a clock can use an entry whatever depth it asks for. A search without one only uses entries that are at least as deep as the request. An approaching game limit, a repeated move to avoid, a seeded opening or an analysis request for root alternatives skips the book. The human-play clients use it automatically for compatible searches. AI matches and direct engine timing bypass it.

A book entry reports the **offline** completed depth and zero live search nodes. It can exceed the requested depth. Missing, stale or malformed entries fall back to the usual move selection.

Build the published positions with

```bash
python scripts/build_opening_book.py --depth 30 --budget-ms 1200000 --jobs 4 --extend-black --output build/opening-book.json
python scripts/build_opening_book.py --deepen --depth 40 --budget-ms 500000 --jobs 4 --output build/opening-book.json
```

To continue after a timeout, repeat with `--resume` and a larger budget. Leave out `--extend-black` to skip Black's second turn. Use `--roots-only` for a quick run. With `--jobs 4` four positions share the available CPU threads. Positions are saved individually and only after a complete search at the requested depth. Parallel runs can choose different legal moves. `--deepen` takes a finished book and searches each position on to `--depth`, two plies at a time, with up to `--budget-ms` per position. The first moves go first, because a new one changes which replies are needed, then the shallowest entries. An entry searched past the common depth stores its own `depth`. The game reads `abalone/static/opening-book.json`.

## Thinking during a human turn

During a visible, timed **Human vs AI** game, the browser thinks for up to 30 seconds on the human turn. It first gives every legal human move a 4 ms look at the answer. The worse a move is for the AI, the likelier the human is to play it. Each answer then gets time in proportion to that chance, two plies deeper at a time. Clear **Let the AI think during my turn** to disable it.

With shared memory this runs on the same engine and threads as the real search, so the next search starts from a table that already holds the answers. A flag in shared memory ends the search when the human moves, which takes about a millisecond. Without shared memory, a separate single-threaded worker does the same for up to 15 seconds.

An answer is played at once if it finished the requested depth, or if it already had as much time as a whole turn. Otherwise the engine takes its normal turn, and the prepared answer is used only if it is deeper. A different position, score, side, agent, remaining move count, depth or repeat restriction invalidates the prediction. Pause, undo, reset, configuration changes, resignation and hiding the page stop the background work. The history labels book and pondered moves separately.

The tests cover prepared and unprepared moves, interrupted searches and cancellation with both engines. How often the likely moves are right against actual human players remains unknown.

## Verification at the stopping point

- Rebuilt the Python extension, both Wasm bundles and the agent registry. All 147 tests passed, including all 11 native and Wasm parity checks. Both the threaded and fallback engines executed.
- Replayed 960 reference positions with zero differences in legal move lists, individual feature values and the sampled reference searches.
- Checked 50,000 generated boards from both sides with assertions enabled. The independent checks covered 5,256,794 legal moves, 141,564 pushes and 42,794 captures. They compared direct move hints, move ordering and incremental board updates with the corresponding full calculations.
- Verified every book entry in Python and through the browser worker. Local Chromium checks ran on all three layouts with and without cross-origin isolation.
- Recomputed both evaluation fits from 12,225 saved examples. Both reproduced the adopted weights exactly. A saved training game can be reused when trying a different blend.

Emscripten reported two nonfatal warnings during the final build. The installed Binaryen version was 134 while the compiler expected 133, and enabling memory growth with pthreads can slow JavaScript outside Wasm. The parity checks passed with these builds.

## Remaining work, in priority order

1. **Repeat the speed tests on more positions.** Run the final binaries at both three and five seconds on the 96 extra positions sampled from the timed matches, followed by tactical endgames. Break out the median, the slowest 10% and the proportion reaching 20 and 25 on each layout. Include both browser engines on a laptop or phone. Single-threaded Belgian Daisy is the clearest weak spot in the current timing data.
2. **Check strength at the target clock.** Play color-swapped one- to five-second games against the baseline and several other presets. Give both engines the same updated weights in a second run to isolate the search policy. Check captures and time tiebreaks separately. Short-clock wins are encouraging, but cannot prove that more selective search is harmless on every tactical position.
3. **Fit at the new playing depth.** The second training set had median depth 13. Collect fresh depth-20–25 examples using the saved-game option above. Try a feature that distinguishes a marble in immediate ejection danger from a safe edge marble. Compare the cost per evaluated position and require a win in independent games before adopting it. Rebuild the book after any weight change.
