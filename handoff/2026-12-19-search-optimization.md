# Shared C search speed and strategy trials

On `perf/optimization-improvements`, `7fc4b0e` adds the paired native and Wasm measurement tools. `610670a` replaces the two per-side network caches with a single incremental sum per worker and selects a safe vector kernel at runtime. We compared against a source rebuild of `deafd1c`.

Read [the measurements and commands](../docs/search-optimization.md) and the [generation 3 handoff](2026-12-18-learned-eval.md). The only preset with a network is still `tournament-belgian-3` with fingerprint `243daa978066abb5`. Its weights, network and book are unchanged.

## Speed

- On a Ryzen 5 9600X running Windows, the combined depth-10 speedups were 1.206× native, 4.461× threaded Wasm and 4.167× single-threaded Wasm. A separate portable Wasm run gave 1.737×. All 960 fixed and control comparisons matched in move, score, depth and nodes. The separate 960-position replay also matched.
- At a one-second engine deadline and depth cap 25, average completed depth rose from 17.43 to 18.10 native, 14.64 to 18.05 threaded Wasm and 13.52 to 16.21 single-threaded Wasm. The non-network controls were close to parity. Do not expect the large SIMD gain on the other presets.
- We dropped changes to table alignment, prefetching, cache sizes, move ranking and selective generation after repeat tests. The apparent 7% benefit from skipping quiet move generation shrank to 0–2% with per-position alternation. Automatic Wasm loop vectorization hurt the network-off control, so leave `-fno-vectorize` in the SIMD builds.

## Playing strength

The generation 3 handoff already covered eight pruning retunes. We tested four different ideas, one per build. With 36 games each at 300 ms, ejection ordering scored 51.4%, quiet rescues 48.6%, tactical table replacement 45.8% and reply ordering 47.2%. We chose ejection ordering before validation.

The first 144 games at one second scored 50.35%, triggering the planned 144 extra games. Over 48 openings with both colors across all three runtimes, ejection ordering scored 86 wins, 127 draws and 75 losses. That gives 51.9% or +13 Elo with a 97.5% interval from −12 to +38. The lower limit on the score was 48.3%, below the required 50%. The trial searched about 2% fewer nodes per second in every runtime. Keep the existing policy.

The 36 games at five seconds ended 9–21–6 (+29 Elo, 0 to +58) with a net capture margin of zero. Of those 21 ties, the trial spent more total search time in 17. At 300 ms the other presets scored 8–14–14 with `tournament-standard` (−58 Elo, −99 to −19) and 12–13–11 with `jonah` (+10, −58 to +79). These three checks had only six openings each. Treat their intervals as descriptive.

## What faster search did for play

With the original engine as the opponent, the optimized evaluator scored 15–17–4 in 36 games at 300 ms (+110 Elo, +58 to +166). That check had six openings. Threaded Wasm then scored 4–10–10 in the one-second comparison, which prompted a separate replication on fresh openings. The replication finished 7–14–3. Across the two sets at one second the faster engine scored 39–76–29 in 144 games (+24 Elo, −12 to +58). Single-threaded Wasm showed the clearest improvement at 18–27–3. The one-second results for native and threaded Wasm both allow a loss or a gain.

All 720 scored games and 18 driver checks passed replay. Each opening was played twice per runtime, once per color. Scores count equal captures as draws. The 97.5% bootstrap intervals keep both colors and all runtimes of a given opening together. None of the 55,214 scored moves ran more than 100 ms over budget. The worst overrun, 79.44 ms, did not repeat.

## Rebuild and pitfalls

- The local `build/perflab/search-results.zip` holds raw timings, moves, trial patches, checksums and an audit script. Git ignores this file. The report gives commands to collect new measurements.
- Follow the [rebuild and comparison instructions](../docs/search-optimization.md#reproducing-the-comparison). Use `--force` to rebuild after header edits. Rebuild all Wasm variants and run both parity suites with Node installed. The Windows package and the single-threaded release must include the new `abalone_engine_st_scalar` JS and Wasm files as well as the SIMD versions.
- Benchmark `--preset tournament-belgian-3` without a weights override. Changing even one weight disconnects the network. The integer kernels assume the compiled hidden width is a multiple of 32. Smaller blobs are zero-padded by the loader.
- The normal policy and deep timed policy differ. Use a real deadline and cap 25 for deep-policy trials. The match driver caps depth to plies remaining. Engine budgets exclude the clients' 100 ms reserve.
- The debug C checks compare rolling sums to fresh sums at every network call. The tests cover unrelated positions, pushes, ejections, siblings and backtracking. Preserve that check when changing the update logic.
