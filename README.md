# Abalone

A playable [Abalone](https://en.wikipedia.org/wiki/Abalone_(board_game)) board game with a client-side WebAssembly browser UI, terminal UI, state-space inspection, local AI benchmarking, and adaptive heuristic tuning.

A single C core in `abalone/_native_src/` powers both the Python C extension (`abalone._native`) and the browser WebAssembly engines (`abalone/static/wasm/`).

## Native Setup

Python uses the compiled `abalone._native` extension for move generation, heuristic evaluation, and minimax search. Build it once before running `run.py`, using the same Python interpreter for build and runtime (`python`, `python3`, or `py -3` depending on your environment).

### Windows

Install Visual Studio Build Tools with the C++ workload, then build:

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools"
python -m ensurepip --upgrade
python -m pip install --upgrade pip setuptools wheel
python setup.py build_ext --inplace
```

If the compiler is not detected, retry inside **Developer PowerShell for VS 2022**.

### macOS

```bash
xcode-select --install
python3 -m ensurepip --upgrade
python3 -m pip install --upgrade pip setuptools wheel
python3 setup.py build_ext --inplace
```

## Quick Start

```bash
# Web UI at http://localhost:8080 (auto-selects a nearby port if busy)
python run.py
python run.py web 9090

# Terminal UI (Human vs Human, Human vs AI, AI vs AI)
python run.py cli
python run.py cli --mode hva --human-side white --depth 2 --black-ai default
python run.py cli --mode hva --human-side black --white-ai tournament-belgian-3 --layout belgian_daisy --depth 25 --move-time-s 5
python run.py cli --mode ava --depth 2 --black-ai kyle --white-ai cole

# AI benchmarking, gauntlets, and adaptive tuning
python run.py match --black-ai default --white-ai cole --rounds 3 --depth 2 --seed 7
python run.py duel --black-ai default --white-ai cole --depth 2
python run.py duel --agent jonah --all-opponents --depth 2
python run.py duel --agent jonah --all-opponents --tune --iterations 20 --depth 2 --jobs 4

# State-space inspection & fixture verification
python run.py state
python run.py state --state-depth-one --state-player black --state-child-index 0
python run.py state --state-input-file tests/fixtures/state_space/state_space_inputs/Test1.input --state-verify

# Deterministic search profiler
python run.py profile --depth 4 --max-moves 4

# Full test suite
python -m unittest discover -s tests -v
```

## Play against AbalonePostMortem

After [native setup](#native-setup), install the optional Playwright dependency and Chromium once:

```bash
python -m pip install playwright
python -m playwright install chromium
```

```bash
python run.py postmortem --model kyle --depth 8 --time-limit 2.5
python run.py postmortem --model tournament-belgian-3 --depth 25 --time-limit 5
```

In the [game window](https://jonotopo.github.io/AbalonePostMortem/), set **You play** to **Black** or **White** for the local model. Choose the layout, opposing AI, its thinking time and the move limit. Click **New game** to start. The model ignores the board shown on page load and waits for the site's opening move when playing White. **Both sides** and **Neither** leave the local model idle.

`--time-limit` is the local search budget in seconds per move (default 1). `--depth` accepts 1–60 plies and defaults to the model's preset. A matching opening can be played from the local book. Otherwise the model searches from its first turn and may finish at a lower depth when time runs out. The terminal prints each local move, completed depth and search time. Use `python run.py postmortem --help` to list model IDs.

Click **New game** again to restart with the current page settings. Close the browser or press Ctrl+C to stop.

## Build Artifacts & Hosting

### WebAssembly Bundles & Vercel Static Hosting

The browser runs the game locally. `abalone/static/session.js` manages game state and sends engine requests to `abalone/static/engine-worker.js`. The worker checks WebAssembly SIMD support before loading any engine.

| Browser capabilities | Engine |
| --- | --- |
| SIMD and cross-origin isolation with `SharedArrayBuffer` | `abalone_engine.wasm` with pthreads |
| SIMD without shared memory, or threads disabled | `abalone_engine_st.wasm` |
| No SIMD | `abalone_engine_st_scalar.wasm` in portable single-threaded mode |

Install and activate the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) (`emsdk_env.sh` on macOS/Linux or `emsdk_env.bat` on Windows), then run the following command to build all bundles and refresh `abalone/static/agents.json`.

```bash
python scripts/build_wasm.py
```

To refresh `abalone/static/agents.json` alone after preset changes (when C sources have not changed):

```bash
python scripts/export_agents.py
```

**Vercel deployment:** Import the repository root with the **Other** framework preset. [vercel.json](vercel.json) publishes `abalone/static` directly with `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, `Cross-Origin-Resource-Policy: same-origin`, and `application/wasm` headers.

### Windows Executable (`SumitoQ.exe`)

Build and verify the standalone executable in one command (rebuilds `abalone._native`, refreshes `agents.json`, runs PyInstaller with [SumitoQ.spec](SumitoQ.spec), and smoke-tests the output):

```powershell
python scripts/build_exe.py
```

This produces `dist/SumitoQ.exe` (ignored by Git), bundling `abalone._native` and the complete `abalone/static` directory (including all three `.wasm` bundles and `agents.json`). End users do not need Python or C build tools installed.

- Pass `--skip-native`, `--skip-agents`, or `--skip-verify` if you want to skip individual stages.
- If the packaged app exits with `Native engine not built for this branch.`, ensure `setup.py build_ext --inplace` and `PyInstaller` ran under the same Python version and check `build/SumitoQ/warn-SumitoQ.txt` to confirm `abalone._native` is not missing.

### GitHub Actions Artifacts & Releases

[.github/workflows/build-artifacts.yml](.github/workflows/build-artifacts.yml) builds and tests the three `.wasm` bundles (`ubuntu-latest`) and `SumitoQ.exe` (`windows-latest`) on every push to `master`/`main`, on `v*` tags, or manually via **Actions → Build Artifacts → Run workflow**:

- **Workflow artifacts (every run):** `sumitoq-wasm-multithreaded`, `sumitoq-wasm-singlethreaded` (SIMD and portable), and `sumitoq-windows-exe`.
- **GitHub Releases (on `v*` tags, e.g. `git tag v1.0.0 && git push origin v1.0.0`):** Automatically attaches `SumitoQ.exe`, `SumitoQ-wasm-multithreaded.zip`, `SumitoQ-wasm-singlethreaded.zip`, `abalone_engine.wasm`, `abalone_engine_st.wasm`, `abalone_engine_st_scalar.wasm`, and `SHA256SUMS.txt`.

## AI Presets & CLI Modes

Use these preset IDs with `--black-ai`, `--white-ai`, and `--agent`:

| Preset ID | Owner | Defined In |
|-----------|-------|------------|
| `default` | Shared | `abalone/ai/defaults.py` + `abalone/ai/heuristics.py` |
| `kyle` | Kyle | `abalone/ai/presets.py` |
| `abdullah` | Abdullah | `abalone/ai/presets.py` |
| `cole` | Cole | `abalone/ai/presets.py` |
| `jonah` | Jonah | `abalone/ai/presets.py` |
| `tournament-standard` | Tournament | `abalone/ai/presets.py` |
| `tournament-belgian-1` .. `-3` | Tournament | `abalone/ai/presets.py` |
| `tournament-german-1` .. `-3` | Tournament | `abalone/ai/presets.py` |

- Each preset carries its own independent heuristic weight vector, default depth, tie-break mode, and quiescence depth (`max_quiescence_depth`: `0` disables quiescence, `2–3` is lightweight, higher values extend tactical push/contact search).
- Adaptive tuning runs never mutate source files; tuned weights are saved to checkpoints under `abalone/eval_runs/`.
- Example preset entry in `abalone/ai/presets.py`:

```python
_build_preset(
    id="kyle",
    label="Kyle",
    owner="Kyle",
    default_depth=10,
    tie_break="lexicographic",
    max_quiescence_depth=9,
    weights={...},
)
```

### Key CLI Flags (`run.py cli`)

| Flag | Meaning |
|------|---------|
| `--mode` | `hvh`, `hva`, or `ava` |
| `--human-side` | Human color in `hva` mode (`black` or `white`) |
| `--depth` | Maximum search depth for both players (`1–60`). Omit to use each preset's `default_depth`. |
| `--layout` | Starting board (`standard`, `belgian_daisy` or `german_daisy`). |
| `--move-time-s` | AI time limit per turn in whole seconds. The default is 30. Zero removes the limit. |
| `--black-ai` / `--white-ai` | Preset ID for each AI-controlled side |

### Search Behavior

- For a deep timed game, choose **Tournament: Belgian Daisy 3** on any layout, set the AI's depth to **60** and give it **5 seconds per turn**, so the clock decides how deep it gets. The preset still defaults to depth 11. Give high caps a time limit because completing an untimed search can take much longer.
- `tournament-belgian-3` scores positions with a small learned network in both the native and browser engines. At one second per move the current version scored 205 wins, 126 draws and 71 losses against the release before it (+120 Elo). See [evaluation network](docs/evaluation-network.md).
- Unseeded human games can use the local opening book for `tournament-belgian-3` at depth 11 or higher. The engine checks the exact position, settings and move legality. AI matches keep their random Black opening, seeded via `--seed` in benchmarks.
- During timed human games in the browser, the AI thinks during your turn. It looks at every move you could make, then goes deeper on the likely ones, and its next search continues from there. The setup dialog lets you switch this off. The move history shows the depth reached and identifies book and pondered moves.
- Live turns use iterative deepening with selective alpha-beta search and bounded quiescence. The depth is a cap. The engine reports its last completed iteration and may return sooner if time runs out. See [engine performance](docs/engine-performance.md) for measurements and limitations.
- Native root search defaults to one fewer worker than the logical CPU count, up to 32 workers. Set `ABALONE_NATIVE_ROOT_THREADS=1` for a single search thread. Browser builds use one helper per spare logical CPU, up to 15, with a single-threaded fallback. `--jobs` controls simultaneous games in `match` and `duel`.

## How to Play

Each player starts with 14 marbles on a hexagonal board. Push **6** opponent marbles off the board to win.

- **Move** 1, 2, or 3 aligned marbles per turn: **inline** along the line (can push opponent marbles if outnumbering 2v1, 3v1, or 3v2) or **broadside** perpendicular to the line (no pushing).
- **Game-over conditions:** 6 captures (score win), combined game clock expiry (most captures wins, then least total time used), move limit reached (default 500), or resignation.
- **Starting layouts:** `standard`, `belgian_daisy`, `german_daisy`.
- **Web controls:** Pick a mode and AI preset(s) in the setup modal, click 1–3 marbles to select (blue glow), and click a highlighted destination dot to move. Use **New Game** to reconfigure.

### Coordinate System & Move Notation

```text
         i5 i6 i7 i8 i9           I
        h4 h5 h6 h7 h8 h9         H
       g3 g4 g5 g6 g7 g8 g9       G
      f2 f3 f4 f5 f6 f7 f8 f9     F
     e1 e2 e3 e4 e5 e6 e7 e8 e9   E
      d1 d2 d3 d4 d5 d6 d7 d8     D
       c1 c2 c3 c4 c5 c6 c7       C
        b1 b2 b3 b4 b5 b6         B
         a1 a2 a3 a4 a5           A
```

| Type | Format | Example | Meaning |
|------|--------|---------|---------|
| Single | `1:{from}{to}` | `1:e5e6` | Move marble from e5 to e6 |
| Inline | `{n}:{trailing}{goal}` | `3:h7e7` | Move 3 marbles h7,g7,f7 toward e7 |
| Broadside | `{n}:{end1}-{end2}>{DIR}` | `3:c3-c5>NW` | Move 3 marbles c3–c5 together NW |
| Push | `*` suffix | `3:e3e6*` | Inline move pushed opponent marble(s) |

## Architecture

```text
Browser UI -> session.js -> engine-worker.js -> Wasm (threaded or single-threaded)
Python CLI, benchmarks, tuning, and local HTTP API -> abalone._native
Both engine targets compile from the shared C core in abalone/_native_src/.
```

```text
abalone/
  _native_src/          # Shared C core (common.h, tables.c, movegen.c, eval.c, search.c) + module.c, wasm_api.c
  native.py             # Python bridge for native legal move generation, evaluation, and search
  state_space.py        # Compact position-list parsing, expansion, verification, and file I/O
  ai/
    agent.py            # Opening rule + choose_move(...) interface
    defaults.py         # Shared default AI preset
    heuristics.py       # Feature order, weight normalization, native-backed evaluators
    minimax.py          # Native search adapter
    presets.py          # Built-in team & tournament presets and weights
    registry.py         # Preset lookup, metadata export, runtime weight overrides
    types.py            # AgentDefinition + AgentConfig
  eval/
    runner.py           # Shared GameSession loop, bounded ProcessPoolExecutor, progress helpers
    match.py            # Side-swapped AI-vs-AI benchmark rounds
    duel.py             # Single duel, one-vs-all gauntlet, and adaptive tuning CLI
    gauntlet.py         # Telemetry analysis, checkpointing, and adaptive weight tuning
  game/
    board.py            # Board, Move, coordinates, move application, ASCII display
    cli.py              # Interactive terminal UI
    config.py           # Mode, layout, depth, and timer configuration
    main.py             # CLI & state-space argument parsing
    server.py           # Local HTTP server with COOP/COEP headers + JSON API
    session.py          # Python GameSession (timers, clocks, history, telemetry)
    validator.py        # Move payload & legality validation
  static/               # Static browser app (index.html, script.js, session.js, engine-worker.js, agents.json, wasm/)
docs/
  benchmarking-and-tuning.md  # Match, duel, gauntlet, adaptive tuning, and native benchmark guide
  search-optimization.md      # Shared C search measurements and reproduction steps
  evaluation-network.md       # Learned evaluation: design, results, and retraining
  state-space-and-api.md      # Position-list formats, Python Board API, and HTTP /api/* reference
scripts/
  build_exe.py          # Build and verify standalone SumitoQ.exe via SumitoQ.spec
  build_wasm.py         # Compile threaded, single-threaded and portable Wasm and refresh agents.json
  export_agents.py      # Export registry metadata and weights to abalone/static/agents.json
  benchmark_native.py   # Replay positions, time searches and match native or Wasm builds
  benchmark_stats.py    # Compare paired timings and color-swapped games
  network_selfplay.py   # Self-play data for the evaluation network
  train_network.py      # Train the network and write its blob (needs PyTorch)
  embed_network.py      # Compile a network blob into the shared engine
tests/
  fixtures/state_space/ # Ordered Test1..Test8 .input, .board, and .move fixtures
  test_*.py             # Rules, search, session, tuning, runtime imports, and parity tests
  wasm_parity.mjs       # Node.js runner exercising all Wasm builds against native
run.py                  # Unified launcher (web / cli / state / match / duel / profile)
setup.py                # Builds abalone._native
SumitoQ.spec            # PyInstaller spec for Windows executable packaging
vercel.json             # Static deployment root & COOP/COEP/Wasm headers
```

## Testing & Parity Verification

After changing the shared C engine (`abalone/_native_src/*`), heuristic feature definitions (`abalone/ai/heuristics.py`), presets (`abalone/ai/presets.py`), registry (`abalone/ai/registry.py`), or network (`abalone/ai/networks/*`), rebuild both targets and run the parity suites (Node.js 22.7+ required for Wasm parity):

```bash
python setup.py build_ext --inplace --force
python scripts/build_wasm.py
python -m unittest tests.test_native_parity tests.test_wasm_parity -v
python -m unittest discover -s tests -v
```

## Reference Guides

- [Shared C Search Measurements](docs/search-optimization.md) — fixed-depth and timed results for native and browser play.
- [Benchmarking & Adaptive Tuning](docs/benchmarking-and-tuning.md) — `run.py match`, `run.py duel`, gauntlets, checkpointed tuning, `run.py profile`, and `scripts/benchmark_native.py`.
- [Evaluation Network](docs/evaluation-network.md) — architecture, training data, match results, and how to retrain the learned evaluation.
- [State-Space Tooling & Local API](docs/state-space-and-api.md) — `.input`/`.board`/`.move` formats, Python `Board` / `generate_legal_moves` usage, and `/api/*` endpoint specification.
- [AGENTS.md](AGENTS.md) — Engine invariants, native/Wasm sync policy, and contributor constraints.
