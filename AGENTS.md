# Abalone Project AGENTS Guide

## Mission

Maintain playable Abalone in the terminal and browser, with a shared local minimax engine and reproducible tools for comparing and tuning heuristic strategies.

## Non-Goals

- No external AI services or model APIs.
- No OpenAI/LLM-based move generation.
- No separate native and Wasm game engines.

## Current Status

- CLI and browser play support Human vs Human, Human vs AI, and AI vs AI.
- The browser runs the game locally with a Wasm engine in a Web Worker. Static deployment is configured for Vercel, and the Python server also serves the UI and retains the JSON API.
- The Python tools support state-space inspection, seeded matches, duels, gauntlets, and adaptive tuning with checkpoints.
- Regression tests cover rules, search, runtime behavior, and parity across the native, threaded Wasm, and single-threaded Wasm builds.

## Engine & Heuristic Sync Policy (Native C + WebAssembly)

**Single C source of truth.** Keep engine rules, move generation, evaluation, and search in `abalone/_native_src/` (`common.h`, `tables.c`, `movegen.c`, `eval.c`, `search.c`). Never duplicate or fork that logic between native C and WebAssembly. Wire new engine capabilities into `module.c` and `wasm_api.c` as appropriate for their callers.

**Mandatory rebuild and parity checklist.** Complete all three steps whenever `abalone/_native_src/*`, `abalone/ai/heuristics.py`, `abalone/ai/presets.py`, `abalone/ai/registry.py` or `abalone/ai/networks/*` changes. After replacing a network blob, first run `python scripts/embed_network.py abalone/ai/networks/tournament-belgian-3.bin`.

1. Rebuild the native CPython extension with `python setup.py build_ext --inplace --force`. Headers such as `network.h` do not trigger a rebuild on their own.
2. Rebuild both Wasm bundles and re-export `agents.json` with `python scripts/build_wasm.py`.
3. Run both parity suites with `python -m unittest tests.test_native_parity tests.test_wasm_parity -v`. Use an environment where both Wasm engines execute.

**Evaluation network.** `network.h` compiles one small network into every build. The network replaces the weighted evaluation when a search's weights equal the nine weights stored in the blob, which are currently those of `tournament-belgian-3`. Changing those weights detaches the network until it is retrained. A new blob also needs a new opening book, because the book records the network fingerprint. See [docs/evaluation-network.md](docs/evaluation-network.md).

**Hosting and threading.** The multi-threaded `abalone_engine.wasm` requires cross-origin isolation through `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`. Both `vercel.json` and `abalone/game/server.py` set these headers. `engine-worker.js` falls back to `abalone_engine_st.wasm` when `SharedArrayBuffer` is unavailable.

Preserve these constraints when working on the engine and hosting.

- Keep `SearchContext` and large candidate buffers heap-allocated for Wasm stack safety.
- Keep `popcount_bits` on the hardware population-count path, including the Wasm `i64.popcnt` intrinsic.
- Keep the transposition table bounded by `ABALONE_TT_MAX_ENTRIES` to fit within the Wasm memory budget.
- Keep threaded code behind the `ABALONE_SINGLE_THREADED` guard so the fallback builds without pthreads.
- Reset per-search worker state across searches that share the persistent Emscripten pthread pool, including after a timeout.
- Deep timed searches keep their transposition table between turns. Mix anything that changes how a position is scored or searched into the salt in `shared_tt_begin`, or old entries will be read as if they still applied.

## Source of Truth

- The shared C core implements engine move generation, move application, weighted evaluation, and search. `module.c` and `wasm_api.c` bind that core to their respective runtimes.
- `abalone/native.py` exposes native legal move generation, evaluation, and search to Python.
- `abalone/game/board.py` defines the Python board and move model and validates and applies Python game moves. `abalone/game/validator.py` validates move input from the CLI and API.
- `abalone/eval/` owns shared benchmark execution in `runner.py`, the match and duel commands in `match.py` and `duel.py`, and gauntlet execution and tuning in `gauntlet.py`.
- `abalone/state_space.py` expands and verifies position lists and handles their file I/O. The fixtures live in `tests/fixtures/state_space/`.
- `abalone/ai/heuristics.py` defines feature order. `abalone/ai/presets.py` defines the team and tournament presets and their weights. `abalone/ai/registry.py` registers the selectable agents. `abalone/static/agents.json` is generated from the registry.
- `abalone/game/session.py` owns Python session state. `abalone/static/session.js` owns browser session state and delegates engine operations to `engine-worker.js`.

## Current Architecture

| Path | Responsibility |
| --- | --- |
| `abalone/_native_src/` | Shared C core in `common.h`, `tables.c`, `movegen.c`, `eval.c`, and `search.c`, with the generated `network.h` |
| `abalone/_native_src/module.c` | CPython binding for `abalone._native`, used by the CLI, `state`, `match`, `duel`, adaptive tuning, and Python tests |
| `abalone/_native_src/wasm_api.c` | WebAssembly binding for `abalone/static/wasm/abalone_engine.wasm` (primary, built with `-pthread`) and `abalone/static/wasm/abalone_engine_st.wasm` (single-threaded fallback) |
| `abalone/native.py` | Python interface for native legal move generation, evaluation, and search |
| `abalone/ai/` | Agent entry points, search adapters, heuristic weights and features, preset definitions and registry, and configuration types |
| `abalone/eval/` | Shared execution and scheduling in `runner.py`, benchmark commands in `match.py` and `duel.py`, and gauntlets, telemetry, checkpointing, and adaptive tuning in `gauntlet.py` |
| `abalone/game/` | Python board, move input validation, session and mode config, terminal gameplay, and HTTP server with static assets and JSON routes |
| `abalone/state_space.py` | Position-list expansion, verification, and file I/O with fixtures in `tests/fixtures/state_space/` |
| `abalone/static/` | UI in `index.html`, `script.js`, and `style.css`, browser session in `session.js`, Web Worker in `engine-worker.js`, exported presets in `agents.json`, and the two engines under `wasm/` |
| `abalone/ai/networks/` | Source blob of the compiled-in evaluation network |
| `scripts/` | `build_wasm.py` builds both Wasm engines, `build_exe.py` packages and verifies `dist/SumitoQ.exe`, `export_agents.py` serializes the Python registry, `benchmark_native.py` compares native builds, and `network_selfplay.py`, `train_network.py` and `embed_network.py` produce the evaluation network |
| `vercel.json` | Serves `abalone/static` with isolation headers and the Wasm MIME type |

## Build & Artifact Packaging

- WebAssembly bundles use `python scripts/build_wasm.py`. The build writes to `abalone/static/wasm/` and refreshes `abalone/static/agents.json`.
- The Windows executable uses `python scripts/build_exe.py` (which builds `abalone._native`, refreshes `agents.json`, runs `PyInstaller --noconfirm --clean SumitoQ.spec`, and verifies the packaged archive). Git ignores the output at `dist/SumitoQ.exe`.
- `.github/workflows/build-artifacts.yml` builds and verifies both Wasm bundles and `SumitoQ.exe` in CI on `main`, manual dispatch, and `v*` release tags.

## Implemented API Surface

- `GET /api/state`
- `POST /api/move`
- `POST /api/agent-move`
- `POST /api/config`
- `POST /api/undo`
- `POST /api/reset`
- `POST /api/pause`
- `POST /api/resign`

## Implemented CLI State-Space Options

- `python run.py state`
  - Print legal state-space summaries for the initial board (both players).
- `python run.py state --state-depth-one --state-player black|white --state-child-index N`
  - Print root summary plus one selected depth-1 child node.
  - To inspect additional children, rerun with a different `N`.

## Definition of Done

- Human can play against AI via CLI and web UI.
- AI only generates legal moves.
- At least two heuristic strategies can be benchmarked head-to-head.
- Evaluation runs are reproducible with fixed seeds.
- Test suite covers rules, search correctness, mode control, evaluation, and native/Wasm parity.
