# Abalone Project Guide

[AGENTS.md](AGENTS.md) is the source of truth for the architecture, HTTP API, shared C engine, and native/Wasm rebuild policy.

## Quick Start

Build the native extension, then choose a mode.

```bash
python setup.py build_ext --inplace
python run.py         # Browser UI
python run.py cli     # Terminal UI
python run.py state   # State-space inspection
python run.py match   # Benchmark AI presets
python run.py duel    # Run duels, gauntlets, or tuning
```

## Key Conventions

- Board positions are `(row, col)` tuples. Notation uses rows `a` through `i` (row indices 0 through 8) and columns `1` through `9`.
- Player and cell constants are `BLACK = 1`, `WHITE = 2`, and `EMPTY = 0`.
- Directions are `(dr, dc)` tuples for E, W, NW, SE, NE, and SW.
- `Move(marbles, direction)` is a frozen dataclass. `marbles` is a tuple of positions.
- Use type hints and the existing `Position` and `Direction` aliases from `abalone/game/board.py`.

## Testing

```bash
python -m unittest discover -s tests -v
python -m unittest tests.test_native_parity tests.test_wasm_parity -v
```

Use Node.js and both compiled Wasm bundles for browser engine parity. Follow the rebuild checklist in [AGENTS.md](AGENTS.md) after changing the shared engine or presets.

## Packaging

Build the native extension before packaging the Windows executable.

```bash
python -m PyInstaller --noconfirm --clean SumitoQ.spec
```
