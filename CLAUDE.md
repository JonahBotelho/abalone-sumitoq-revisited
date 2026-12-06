# Abalone — Project Guide

## What Is This?

A fully playable Abalone board game with browser and terminal play, AI benchmarking, and adaptive heuristic tuning. A shared C core provides move generation, evaluation, and search through `abalone._native` for Python and WebAssembly for the browser.

## Quick Start

Build the native extension first, then run:

```bash
python3 setup.py build_ext --inplace   # Build native extension
python3 run.py                          # Web UI (opens browser)
python3 run.py cli                      # Terminal UI
python3 run.py state                    # State-space analysis
python3 run.py match                    # Benchmark two presets
python3 run.py duel                     # Single duel, gauntlet, or tuning
```

## Dual-Target Engine Sync

Keep `abalone._native` for the CLI, `state`, `match`, `duel`, adaptive tuning, and Python tests. The browser runs threaded Wasm in a Web Worker and automatically falls back to single-threaded Wasm when needed. `vercel.json` serves `abalone/static` with COOP/COEP isolation headers and the Wasm MIME type.

Every change to `abalone/_native_src/*`, `abalone/ai/heuristics.py`, `abalone/players/registry.py`, or `abalone/players/teams/*` requires both builds and both parity suites. Keep engine rules, evaluation, and search in the shared C files. After activating Emscripten, run the following with Node.js available for the parity tests.

```bash
python setup.py build_ext --inplace
python scripts/build_wasm.py
python -m unittest tests/test_native_parity.py tests/test_wasm_parity.py -v
```

`scripts/build_wasm.py` rebuilds the `-pthread` module and single-threaded fallback and regenerates `abalone/static/agents.json`. To refresh the preset export by itself, run `python scripts/export_agents.py`. See `AGENTS.md` for the shared engine constraints.

## Project Structure

```
run.py                  # Entry point — routes to web/cli/state/match/duel mode
abalone/
  _native_src/          # Shared C core, Python binding, and Wasm binding
  ai/                   # Native-backed search, heuristics, agent types
  eval/                 # Reusable gauntlet runners + adaptive tuning
  game/                 # Board, CLI, server, session, config, duel orchestration
  players/              # Preset registry + team-owned AI configs
    teams/              # Kyle / Abdullah / Cole / Jonah + tournament agents
  state_space.py        # Python wrapper over native legal move generation
  static/               # Browser UI, session, engine worker, agents.json, and Wasm bundles
scripts/                # Build Wasm and export the agent registry
vercel.json             # Static output directory, isolation headers, and Wasm MIME type
tests/                  # Unit and integration tests
dist/                   # Packaged executable (SumitoQ.exe)
```

## Key Conventions

- **Coordinate system**: rows `a`–`i` (0–8), columns `1`–`9`. Position = `(row, col)` tuple.
- **Player constants**: `BLACK = 1`, `WHITE = 2`, `EMPTY = 0`.
- **Directions**: 6 hex directions as `(dr, dc)` tuples — E, W, NW, SE, NE, SW.
- **Move dataclass**: `Move(marbles, direction)` is frozen/immutable for hashability.
- The native extension and both Wasm builds use the same C implementation for move generation, evaluation, and search.
- **Type hints**: used throughout with `typing` module aliases (`Position`, `Direction`).

## Local Python API Endpoints

| Method | Path             | Description                                      |
|--------|------------------|--------------------------------------------------|
| GET    | `/api/state`     | Full game state as JSON                          |
| POST   | `/api/move`      | Apply a move `{marbles: ["e5"], direction: [0,1]}` |
| POST   | `/api/agent-move`| Apply one AI move for current AI-controlled turn |
| POST   | `/api/config`    | Set game config (mode, layout, timers, AI presets) |
| POST   | `/api/undo`      | Undo last move                                   |
| POST   | `/api/reset`     | New game                                         |
| POST   | `/api/pause`     | Toggle pause/resume                              |
| POST   | `/api/resign`    | Current player resigns                           |

## Common Tasks

- **Add a new API endpoint**: edit `abalone/game/server.py`.
- Change engine rules in the shared C core and keep the Python board behavior aligned.
- **Modify UI**: edit files in `abalone/static/`.
- **Change AI heuristics**: edit team files in `abalone/players/teams/<name>/heuristic.py`.
- **Change move generation**: edit native C source in `abalone/_native_src/movegen.c`.
- **Modify search**: edit `abalone/_native_src/search.c` or `abalone/ai/minimax.py`.

## Testing

```bash
python3 -m unittest discover -s tests    # Run all tests
python -m unittest tests.test_wasm_parity -v  # Test browser engine parity and static hosting
python3 run.py state                     # Should show 44 legal moves from starting position
python3 run.py cli                       # Interactive play — type "help" for commands
python3 run.py                           # Web UI — click marbles and test moves
```

## Packaging

Build the executable with PyInstaller using `SumitoQ.spec`:

```bash
python3 setup.py build_ext --inplace
python3 -m PyInstaller --noconfirm --clean SumitoQ.spec
```

Produces `dist/SumitoQ.exe`. End users don't need Python or build tools.
