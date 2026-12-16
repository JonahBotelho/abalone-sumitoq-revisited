# Timed search with Tournament Belgian Daisy 3

Use `tournament-belgian-3` for Standard, Belgian Daisy or German Daisy. For an interactive terminal game with the human moving first, run

```bash
python run.py cli --mode hva --human-side black --white-ai tournament-belgian-3 --layout belgian_daisy --depth 25 --move-time-s 5
```

The other layout names are `standard` and `german_daisy`. For local analysis in the Post Mortem adapter, use `python run.py postmortem --model tournament-belgian-3 --depth 25 --time-limit 5`. In the browser, choose **Human vs AI**, select **Tournament: Belgian Daisy 3**, set the AI depth to **25** and its time per turn to **5** seconds.

The preset default stays at 11. A depth of 25 with a clock is an upper bound on live search. Removing the clock can make a high depth impractical. The browser and CLI show the depth the engine actually completed. They reserve 100 ms of the per-turn limit for applying the move and subtract any elapsed turn time. The direct benchmarks give the entire stated budget to search.

## What changed

The Python extension and both Wasm builds use the same C implementation.

- Two bitboards represent the playable cells. A move updates the affected bit masks, hash, scores and positional totals. Flat cell arrays are reconstructed for API calls.
- The engine computes legal inline and broadside groups using masks for each direction. It tries a validated hint before generating the full list and ranks the remaining moves on demand. The public legal-move order stays the same.
- Evaluation caches each color's contacts and connected groups separately. A quiet move leaves the opposing formation intact, so the engine can reuse it.
- Timed searches with a requested depth of 20 or greater use a more selective search. A root challenger first needs to beat the current best score in a narrow window. A lower bound triggers a wider search. Late moves can receive less depth, with a full-depth retry when they improve the bound. Captures receive no late-move reduction. Push quiescence remains at nine plies for this model.
- Parallel searches share completed iterations. A helper that finishes just before the deadline can supply the final result. Searches near the game limit keep the remaining move count in the position key. When an earlier move is excluded to prevent repetition, the engine keeps that turn's score separate from unrestricted visits to the same position.
- Deep timed searches on one thread use a 6 MiB table with four entries per bucket. This avoids resizing and rehashing mid-search. Fixed-depth work keeps its original table. If the 6 MiB allocation fails, the engine can still start with a small table.

Depth describes the completed iteration of a selective alpha-beta search. Different branches can receive different amounts of work. A deeper number alone does not establish better play. Fixed-depth parity, elapsed time and game results are measured separately.

In a one-thread comparison with the same weights and a three-second budget, switching to the 6 MiB table raised median depth from 18 to 20. Seven of 12 positions reached depth 20, up from three. In 96 color-swapped games at 220 ms per turn the smaller table scored 35 wins, 34 draws and 27 losses against the growing table. A 12 MiB alternative scored 30 wins, 31 draws and 35 losses in its own 96 games.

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

The published book contains 179 positions searched to depth 25. These cover the first move as Black and all legal replies as White on each layout.

| Layout | Black's book move | Possible first moves covered as White | Offline time for Black's first move |
| --- | --- | ---: | ---: |
| Standard | `3:a1d4` | 44 | 2.39 s |
| Belgian Daisy | `3:i9f6` | 52 | 8.78 s |
| German Daisy | `2:c3e3` | 80 | 16.02 s |

The book stores the exact side to move, scores and board. A lookup checks the agent, weights, tie break, quiescence settings, requested depth and legality. An approaching game limit, a repeated move to avoid, a seeded opening or an analysis request for root alternatives skips the book. The human-play clients use it automatically for compatible searches. AI matches and direct engine timing bypass it.

A book entry reports the **offline** completed depth and zero live search nodes. It can exceed the requested depth. Missing, stale or malformed entries fall back to the usual move selection.

Build the three roots and all replies to a legal first move with

```bash
python scripts/build_opening_book.py --depth 25 --budget-ms 120000 --output build/opening-book.json
```

To continue after a timeout, repeat with `--resume` and a larger budget. Add `--extend-black` to search Black's next turn after each reply to the chosen book opening. Use `--roots-only` for a quick run. With `--jobs 2` two positions share the available CPU threads. Positions are saved individually and only after a complete search at the requested depth. Parallel runs can choose different legal moves. The game reads `abalone/static/opening-book.json`.

## Thinking during a human turn

During a visible, timed **Human vs AI** game, the browser can use one separate single-threaded worker for up to 15 seconds on the human turn. It predicts a move, searches the response and can try a second prediction if the first response finishes. Clear **Let the AI think during my turn** to disable it.

A full-depth hit can play immediately. On an interrupted hit, the engine still gets its normal turn. The saved iteration is used only if the foreground search times out at a lower depth. A different position, score, side, agent, remaining move count, depth or repeat restriction invalidates the prediction. Pause, undo, reset, configuration changes, resignation and hiding the page cancel background work. The history labels book and pondered moves separately.
