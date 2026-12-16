# State-Space Tooling & Local Python API

This guide covers position-list expansion/verification (`run.py state`), the Python `Board` and native legal-move interface, and the local Python HTTP `/api/*` endpoints.

## State-Space CLI (`run.py state`)

### Quick Commands

```bash
# Legal-move breakdown for both sides on the standard starting board (44 moves each)
python run.py state

# Root summary + one depth-1 child selected by legal move index
python run.py state --state-depth-one --state-player black --state-child-index 0

# Expand a compact .input file into paired .board and .move files
python run.py state \
  --state-input-file tests/fixtures/state_space/state_space_inputs/Test1.input \
  --state-output-file Test1.board

# Verify generated child states against the sibling expected .board file
python run.py state \
  --state-input-file tests/fixtures/state_space/state_space_inputs/Test1.input \
  --state-verify
```

When `--state-output-file` is provided, a matching `.move` file (same directory and stem) is written alongside the `.board` file in identical line order: line *N* of `.move` produces line *N* of `.board`.

When `--state-verify` is used without `--state-expected-file`, the tool infers `../state_space_outputs/<stem>.board` from any input inside a `state_space_inputs/` directory.

### File Formats

**`.input` file** — Line 1 is `b` or `w` (side to move); line 2+ is comma-separated `<Row><Col><color>` tokens:

```text
b
C5b,D5b,E4b,E5b,E6b,F5b,F6b,F7b,F8b,G6b,H6b,C3w,C4w,D3w,D4w,D6w,E7w,F4w,G5w,G7w,G8w,G9w,H7w,H8w,H9w
```

**`.board` file** — one resulting child board state per line in compact token format:

```text
C6b,D5b,E4b,E5b,E6b,F5b,F6b,F7b,F8b,G6b,H6b,C3w,C4w,D3w,D4w,D6w,E7w,F4w,G5w,G7w,G8w,G9w,H7w,H8w,H9w
B5b,D5b,E4b,E5b,E6b,F5b,F6b,F7b,F8b,G6b,H6b,C3w,C4w,D3w,D4w,D6w,E7w,F4w,G5w,G7w,G8w,G9w,H7w,H8w,H9w
...
```

**`.move` file** — one move notation per line (matching `.board` line order):

```text
1:c5c6
1:c5b5
1:c5b4
3:d5g8
...
```

### Starting Position Breakdown (44 Legal Moves per Side)

| Category | Count |
|----------|-------|
| Single inline | 14 |
| Double inline | 12 |
| Double broadside | 8 |
| Triple inline | 8 |
| Triple broadside | 2 |
| **Total** | **44** |

---

## Python Board & Legal-Move API

```python
from abalone.game.board import BLACK, WHITE, Board, Move
from abalone.native import generate_legal_moves

board = Board()
board.setup_standard()

# All unique legal moves via the compiled native engine
legal = generate_legal_moves(board, BLACK)
len(legal)  # 44 from starting position

for move in legal:
    move.marbles        # tuple of (row, col) positions
    move.direction      # (dr, dc)
    move.count          # 1, 2, or 3
    move.is_inline      # True / False
    move.to_notation()  # e.g. "3:h7e7"

# Apply a move
snapshot = board.copy()
result = board.apply_move(legal[0], BLACK)
# result = {'pushed': [...], 'pushoff': False}

# Restore snapshot
board = snapshot
```

Position-list parsing, expansion, verification, and file I/O helpers live in `abalone/state_space.py`. Ordered regression fixtures (`Test1`–`Test8`) live under `tests/fixtures/state_space/`.

---

## Local Python HTTP API (`abalone/game/server.py`)

When running `python run.py`, the local Python server serves the client-side Wasm UI from `abalone/static/` (with COOP/COEP headers) and also exposes a separate Python `GameSession` over JSON:

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/state` | Current board, score, timers, legal moves, history, and available AI presets |
| `POST` | `/api/move` | Apply a human move `{marbles: ["e5"], direction: [0, 1]}` |
| `POST` | `/api/agent-move` | Apply one AI move for the current AI-controlled turn |
| `POST` | `/api/config` | Update session configuration (partial JSON payload; fields below) |
| `POST` | `/api/undo` | Undo the last move |
| `POST` | `/api/reset` | Start a new game with current configuration |
| `POST` | `/api/pause` | Toggle pause/resume |
| `POST` | `/api/resign` | Current player resigns; opponent wins |

### `/api/config` Fields

All fields are optional — send only the keys you want to update:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `mode` | string | `"hvh"` | `"hvh"`, `"hva"`, or `"ava"` |
| `human_side` | string / int | `"black"` | Human side in `"hva"` mode (`"black"` / `1` or `"white"` / `2`) |
| `ai_depth` | int / null | `null` | Optional global search-depth override (`1–25`). `null` uses the preset default. |
| `black_ai_depth` | int / null | `null` | Optional per-side search-depth override for Black (`0` or positive int) |
| `white_ai_depth` | int / null | `null` | Optional per-side search-depth override for White (`0` or positive int) |
| `black_ai_id` | string | `"default"` | AI preset ID for Black |
| `white_ai_id` | string | `"default"` | AI preset ID for White |
| `board_layout` | string | `"standard"` | `"standard"`, `"belgian_daisy"`, or `"german_daisy"` |
| `game_time_ms` | int | `1800000` | Shared game clock in ms (`0` = unlimited) |
| `max_moves` | int | `500` | Move limit before tiebreak/draw (`0` = unlimited) |
| `player1_time_per_turn_s` | int | `30` | Black's per-turn time limit in seconds (`0` = unlimited) |
| `player2_time_per_turn_s` | int | `30` | White's per-turn time limit in seconds (`0` = unlimited) |
