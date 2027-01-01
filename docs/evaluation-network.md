# Evaluation network

`tournament-belgian-3` scores positions with a small learned network. It was trained on self-play positions searched by the engine itself, and it runs inside the same shared C engine in the native extension and all Wasm bundles.

## Results

All matches below paired every random opening with colors reversed and spread the openings over the three layouts. Unless noted, every game used `tournament-belgian-3` with the same search and settings on both sides and differed only in the network. A win scores one point, and games that reach the 120-ply limit are scored by captures. Elo intervals are 95%. The test machine was a laptop with an Intel Core i7-13650HX (14 cores, 20 threads) running Windows 11 and CPython 3.13.

### The current network

Generations 1–4 added a 128-unit correction to the weighted evaluation. The current network, generation 5, replaces that evaluation. It has 512 units, squares each clipped unit and has a separate output for each side to move.

The first three rows trained new designs on the same four runs of self-play as generation 4 and played generation 3 on Belgian Daisy and German Daisy. Those matches stopped as soon as the lead was clear, so their Elo is likely too high. Games in this table ended at a three-capture lead. The last two rows compare networks of the new design over all three layouts with a fixed number of games.

| Match, 50 ms per move, 1 thread each | Games | Wins | Draws | Losses | Elo |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 units vs generation 3 | 201 | 115 | 18 | 68 | +81 [+48, +117] |
| 512 units vs generation 3 | 205 | 116 | 32 | 57 | +96 [+61, +134] |
| 512 squared units vs generation 3 | 205 | 121 | 26 | 58 | +108 [+75, +142] |
| **Generation 5** vs 512 squared units above | 1,000 | 330 | 369 | 301 | +10 [−2, +22] |
| Trained without generation 1 data vs 512 squared units above | 1,000 | 308 | 379 | 313 | −2 [−14, +11] |

Dropping the weighted evaluation pays for much of the wider network. In the third match the new design searched 16% fewer nodes per second than generation 3 (1.90 against 2.27 million) but finished about one ply deeper (9.46 against 8.40), because its scores order and prune moves better.

Generation 5 was trained on 15,311,551 positions from 132,975 games. The newest 2,849,401 came from a three-hour run with varied starting positions (see Training data). Its interval against the same design without that run still includes zero, so most of the gain comes from the design rather than the extra data.

### Earlier networks

| Match | Games | Wins | Draws | Losses | Elo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generation 4 vs generation 3, fixed depth 7 | 200 | 50 | 90 | 60 | −17 [−53, +18] |
| Generation 4 trained 28 epochs vs generation 3, fixed depth 7 | 200 | 61 | 78 | 61 | 0 [−38, +38] |
| Generation 4 without generation 1 data vs generation 3, fixed depth 7 | 200 | 46 | 79 | 75 | −51 [−89, −14] |
| Generation 3 vs generation 2, 1 s per move, 2 threads each | 240 | 84 | 91 | 65 | +28 [−7, +63] |
| Generation 3 vs generation 2, fixed depth 7 | 200 | 73 | 76 | 51 | +38 [+1, +77] |
| Generation 2 vs generation 1, 1 s per move, 2 threads each | 120 | 59 | 43 | 18 | +124 [+75, +178] |
| Generation 2 vs generation 1, fixed depth 7 | 200 | 89 | 67 | 44 | +80 [+41, +121] |
| Generation 1 vs no network, 1 s per move, 2 threads each | 80 | 76 | 2 | 2 | +564 [+436, +1200] |
| 1.75M-position trial vs no network, 300 ms per move, 1 thread each | 120 | 110 | 7 | 3 | +497 [+405, +677] |
| 1.2M-position trial vs no network, fixed depth 7 | 120 | 118 | 2 | 0 | +830 [+678, +1200] |
| Generation 1 vs 1.75M-position trial, fixed depth 7 | 200 | 68 | 73 | 59 | +16 [−23, +54] |
| Generation 2 data only vs generation 1, fixed depth 7 | 200 | 79 | 54 | 67 | +21 [−20, +63] |
| 256 vs 128 hidden units on generation 3 data, 1 s per move | 120 | 39 | 44 | 37 | +6 [−44, +56] |
| 256 vs 128 hidden units on generation 3 data, fixed depth 7 | 200 | 72 | 78 | 50 | +38 [+1, +77] |

**Generation 1** was trained on 4,363,220 positions from 38,146 self-play games, generated in 3.5 hours on 18 processes at depth 8 without a network. It cut the holdout error of the plain evaluation from 0.0409 to 0.0315. At one second per move it won all 52 Belgian Daisy and German Daisy games against the same preset without a network, and scored 24 wins, 2 draws and 2 losses on the standard layout. It also completed deeper searches on average (14.5 against 13.4 plies). Each evaluation costs more, and one thread searches about 2.07 million nodes per second instead of 2.60 million. The searches still finished deeper at both time limits, which suggests that the better scores order and prune moves more effectively. The trial networks used the first 1.2 and 1.75 million positions of the same run.

**Generation 2** came from a second 3.5-hour run that used the generation 1 engine and produced 3,172,335 positions from 26,156 games. Training on both runs together (7,535,555 positions) beat generation 1 at fixed depth and at one second per move, where it led on every layout: +228 Elo on Belgian Daisy, +108 on German Daisy and +53 on the standard layout. The same training on the second run alone was not significantly better, so later generations keep the earlier data.

**Generation 3** shipped until generation 5. A third run with the generation 2 engine produced 3,053,261 positions from 25,041 games, and the network was trained on all three runs (10,588,816 positions). It beat generation 2 by 38 Elo at fixed depth. At one second per move, two batches of 120 games with different openings scored +43 =48 −29 and +41 =43 −36, together +28 Elo. That interval still includes zero, but both tests favor generation 3. Each generation gained less than the one before.

**A fourth generation did not help.** A run with the generation 3 engine searched one ply deeper (depth 9) and produced 1,873,334 positions from 15,160 games in 3.5 hours. Trained on all four runs (12,462,150 positions), it lost to generation 3 by 17 Elo at fixed depth. Training for 28 epochs instead of 16 tied, and leaving out the generation 1 data lost by 51 Elo. More of the same self-play no longer paid with this design.

The search settings were tuned before the network existed, so they were checked again with generation 3. Eight single changes to the deep clocked settings each played the current settings over 400 Belgian Daisy and German Daisy games at 300 ms per move. The changes moved the RFP margin, the futility margin, the LMR divisor and the LMP move counts, each up and down. None was significant (−17 to +14 Elo). The two best together (LMR divisor 1.10, LMP keeping 5 + 1.2 d² moves) searched 0.3 plies deeper but scored −8 Elo [−24, +7] over 1,200 games on all three layouts, so the settings stay.

A 256-unit network trained on the generation 3 data won at fixed depth but completed about half a ply less at one second per move (13.5 against 14.2) and tied the 128-unit network, so that design stayed at 128 units.

### Generation 3 against other presets

Self-play can teach a network to beat only its own copies. To check this, `tournament-belgian-3` played four other presets with and without generation 3, using the same 20 random openings per opponent, colors reversed and 300 ms per move with two threads each. The opponents never use the network, because their weights differ.

| Opponent | With network | Without network |
| --- | ---: | ---: |
| `tournament-standard` | +36 =4 −0 | +20 =4 −16 |
| `tournament-german-3` | +40 =0 −0 | +26 =7 −7 |
| `tournament-belgian-2` | +38 =1 −1 | +27 =6 −7 |
| `kyle` | +34 =6 −0 | +25 =5 −10 |
| **Total (160 games)** | **+148 =11 −1 (96%)** | **+98 =22 −40 (68%)** |

With the network, the only loss came on the standard layout, and every Belgian Daisy and German Daisy game was won. Without it, the preset lost 40 games, half of them on the standard layout.

Fixed-depth games measure the evaluation alone. Control matches with the same setting on both sides scored exactly 50% (15–10–15 without the network and 14–12–14 with it), which confirms that colors and openings were balanced.

## How the engine uses it

For `tournament-belgian-3` the network is the whole evaluation. It looks at the 61 cells from one player's view and returns that player's score. The nine weights stay in the blob as the key that ties it to the preset, and the marble weight still sets the size of the pruning margins.

The network has 122 inputs (own and opposing marble on each cell), one hidden layer of 512 units and two outputs. A hidden unit is clipped to 0..1 and then squared. One output scores positions where the evaluated player is to move, the other positions where the opponent is. All engine arithmetic is integer:

| Part | Storage | Scale |
| --- | --- | --- |
| Input weights and hidden bias | `int16` | 127 per unit |
| Hidden activation | clipped to 0..127, then squared | 127² per unit |
| Output weights | `int16` | 512 per unit |
| Output biases | `int32` | 127² × 512 per unit |
| Final score | output × `scale` | one marble = 42225.031 score units |

The loader rejects a blob whose output could overflow 32 bits.

Each search worker stores two running sums of the input rows, one for the last position evaluated with each side to move. Two bitboards per sum identify which marbles contributed to it from the root player's perspective. An evaluation starts from the sum that needs fewer changed rows, subtracts removed marbles and adds new ones. This also handles pushes, ejections, cache hits that skip intermediate positions and returns to a different branch. The vector kernels apply every changed row to a block of eight registers before moving to the next block, and compute the output in the same pass. Clipping and squaring apply only to temporary values. The masks and sums take about 2 KB per worker.

On x86-64 the engine selects AVX-512F with BW, AVX2 or SSE2 at load time, depending on CPU and operating system support. The browser uses the SSE2 operations compiled to WebAssembly SIMD128 when available. Portable C covers other targets. Debug builds check the running sums and output against a fresh scalar evaluation. The vector kernels need a hidden width that is a multiple of 256.

A search uses the network only when its own weights equal the nine values in the blob, which today means `tournament-belgian-3` alone. Every other preset searches exactly as before. The `SEARCH_NNUE` feature bit (4096) turns the network on or off for all searches. With it off, the preset falls back to its weighted evaluation.

`evaluate_weighted` reports the score the search uses when the evaluated player is to move, so analysis and tests see the network too.

## Files

| Path | Role |
| --- | --- |
| `abalone/ai/networks/tournament-belgian-3.bin` | Source blob |
| `abalone/_native_src/network.h` | Generated C array compiled into every build |
| `abalone/_native_src/eval.c`, `nnue_simd.h` | Loader, incremental integer evaluation and vector kernels |
| `abalone/ai/network.py` | `network_fingerprint(weights)`, used by the opening book and `agents.json` |
| `scripts/network_selfplay.py` | Self-play data generator |
| `scripts/train_network.py` | Trainer and blob writer (needs PyTorch) |
| `scripts/embed_network.py` | Writes `network.h` from a blob |
| `tests/test_network.py` | Embedding, fingerprint, pure-Python reference and search checks |

The fingerprint is a 64-bit FNV-1a hash of the blob. The opening book and each exported agent record it, and the browser uses a book only when its fingerprint matches the agent's, so a new network never plays from a book searched with an older one.

## Blob format (version 3)

All values are little-endian.

| Field | Type |
| --- | --- |
| Magic `ABNN` | 4 bytes |
| Version (3), hidden size | 2 × `u32` |
| Scale | `f64` |
| Paired weights in `FEATURE_ORDER` | 9 × `f64` |
| Input weights `[side][cell][hidden]`, side 0 own, side 1 opposing, cells in `ORDERED_VALID_POSITIONS` order | `int16` |
| Hidden bias | `hidden` × `int16` |
| Output weights, evaluated player to move first, then opponent to move | 2 × `hidden` × `int16` |
| Output biases in the same order | 2 × `i32` |

## Training data

`scripts/network_selfplay.py` plays complete games on all three layouts. Each worker uses one thread and a fixed depth (8 by default).

Games between equal copies of a strong engine drift toward draws, which teach little, so the starts vary. Half of the games play 2–14 random moves from one of the three layouts. With `--starts`, the other half begin at a position from an earlier run and play 2–6 random moves. In 40% of those, one side first loses one or two marbles. A start that the engine scores more than 2.5 marbles from equal is drawn again. After that one move in ten is random up to ply 24 and one in 25 up to ply 60. Random moves are not saved. Positions where the chosen move ejects a marble, or that follow an ejection, are skipped because their score depends on the capture rather than the shape.

Each saved sample holds the 61 cells, the side to move, the capture counts, the search score, the ply and, once the game ends, the mover's result (1, ½ or 0).

## Training

`scripts/train_network.py` fits the network's score in marbles to

```text
target = λ · sigmoid(search_score / K) + (1 − λ) · result
```

where `K` is fitted to the data. The trainer uses all 12 symmetries of the hexagon and both points of view. One file in forty is held out whole, so no game is on both sides of the split. The last two epochs round every parameter as the engine rounds it, and the written blob therefore reproduces the trained network exactly.

Earlier experiments chose the settings. With depth 7 searches and only λ changed, λ = 0.5 beat λ = 0.75 by about 80 Elo, λ = 1.0 lost 120 Elo to λ = 0.75, and λ = 0.25 tied λ = 0.5. λ = 0.4 is the default.

## Retraining

```bash
python scripts/network_selfplay.py runs/data_g6 --depth 8 --hours 3 --jobs 18 --seed-base 600000000 --starts runs/data_g3 runs/data_g5
python scripts/train_network.py runs/data_g1 runs/data_g2 runs/data_g3 runs/data_g4 runs/data_g5 runs/data_g6 --out abalone/ai/networks/tournament-belgian-3.bin
python scripts/embed_network.py abalone/ai/networks/tournament-belgian-3.bin
python setup.py build_ext --inplace --force
python scripts/build_wasm.py
python scripts/build_opening_book.py --depth 30 --budget-ms 1200000 --jobs 4 --extend-black
python scripts/build_opening_book.py --deepen --depth 40 --budget-ms 500000 --jobs 4
python -m unittest discover -s tests -v
```

Data from a network-enabled engine (the default) trains the next generation. Pass every generation's data directory to the trainer, because leaving the oldest run out never helped. `--no-network` searches with the weighted evaluation alone. Changing the `tournament-belgian-3` weights detaches the network until it is retrained against the new weights.
