"""Play a registered native agent in the human seat on AbalonePostMortem."""

import argparse

from ..ai.agent import choose_move_with_info
from ..ai.registry import AGENTS_BY_ID, get_agent
from ..ai.types import AgentConfig
from ..native import preflight_or_exit
from .board import BLACK, EMPTY, WHITE, Board, Move, NAME_TO_DIR
from .config import MAX_SEARCH_DEPTH

URL = "https://jonotopo.github.io/AbalonePostMortem/"
COLORS = {"b": BLACK, "w": WHITE}
MOVE_ROW = "{:>4}  {:<5}  {:<10}  {:>5}  {:>15}  {:>10}"
MOVE_HEADER = MOVE_ROW.format("Turn", "Side", "Move", "Depth", "Nodes", "Time (ms)")
# The site numbers directions clockwise, beginning at one o'clock.
DIRECTIONS = [NAME_TO_DIR[name] for name in ("NE", "E", "SE", "SW", "W", "NW")]

# The page also calls newGame() on load. Only arm on a button click. The
# document listener runs after the button increments gameId but before the
# worker returns the new board, so ignore the current state object.
ARM_ON_CLICK = f"if (location.href.split(/[?#]/)[0] === '{URL}')" + """
document.addEventListener("click", event => {
    if (event.isTrusted && event.target.closest("#new-game") && typeof gameId !== "undefined") {
        window.sumitoq = {id: gameId, last: state};
    }
});
"""

NEXT_TURN = """
() => {
    const game = window.sumitoq;
    if (!game || game.id !== gameId || !state || state === game.last) return false;
    if (!["b", "w"].includes(settings.human)) {
        window.sumitoq = null;
        return {message: "Select Black or White under 'You play', then click New game."};
    }
    if (state.over) {
        window.sumitoq = null;
        return {message: document.querySelector("#status").textContent + ". Click New game to play again."};
    }
    if (!canInteract() || state.side !== settings.human) return false;
    game.last = state;
    const {turn, side, cells, moveLimit} = state;
    // The site records the side and board together at each ply, including after Undo.
    const previous = positions.slice(0, -1).lastIndexOf(positions[turn - 1]);
    return {gameId, turn, side, cells, moveLimit, avoid: history[previous]?.move};
}
"""

# Recheck and submit in one browser task. A new game, undo or manual move
# during search invalidates the result, even if the turn number matches.
SUBMIT = """
({id, dir, marbles}) => {
    const game = window.sumitoq;
    if (!game || game.id !== id || gameId !== id || game.last !== state || !canInteract())
        return null;
    const move = state.moves.find(m => m.dir === dir && m.marbles.length === marbles.length &&
        marbles.every(([r,c]) => m.marbles.some(([x,y]) => x === r && y === c)));
    if (!move) throw new Error("Local move missing from the site's legal moves.");
    const input = document.querySelector("#move-text");
    input.value = move.text;
    document.querySelector("#move-form").requestSubmit();
    if (input.value) throw new Error(document.querySelector("#move-message").textContent);
    return move.text;
}
"""


def read_board(cells):
    """Translate the site's zero-based, top-down grid to the local board."""
    board = Board()
    for row, col, color in cells:
        pos = (8 - row, col + 1)
        if board.get(pos) != EMPTY or color not in COLORS:
            raise ValueError("Unexpected cell on the site's board.")
        board.cells[pos] = COLORS[color]
    board.score[BLACK] = 14 - board.marble_count(WHITE)
    board.score[WHITE] = 14 - board.marble_count(BLACK)
    return board


def play_turn(page, turn, agent, depth, budget_ms):
    limit = turn["moveLimit"]
    previous = turn.get("avoid")
    avoid = None
    if previous:
        avoid = Move(
            tuple((8 - row, col + 1) for row, col in previous["marbles"]),
            DIRECTIONS[previous["dir"]],
        )
    config = AgentConfig(
        depth=depth,
        time_budget_ms=budget_ms,
        avoid_move=avoid,
        remaining_game_moves=limit - turn["turn"] + 1 if limit > 0 else None,
        use_opening_book=turn["turn"] <= 3,
    )
    result = choose_move_with_info(
        read_board(turn["cells"]), COLORS[turn["side"]], config=config, agent=agent
    )
    move = result.move
    if move is None:
        raise RuntimeError("No local move for an active turn.")
    text = page.evaluate(SUBMIT, {
        "id": turn["gameId"],
        "dir": DIRECTIONS.index(move.direction),
        "marbles": [[8 - row, col - 1] for row, col in move.marbles],
    })
    if text:
        side = "Black" if turn["side"] == "b" else "White"
        print(MOVE_ROW.format(turn["turn"], side, text, result.completed_depth,
                              f"{result.nodes:,}", f"{result.elapsed_ms:,.0f}"), flush=True)


def run(page, agent, depth, budget_ms):
    page.add_init_script(ARM_ON_CLICK)
    page.goto(URL, wait_until="domcontentloaded")
    print(f"{agent.id}, depth {depth}, {budget_ms} ms per move. "
          "Choose Black or White under 'You play' and click New game.", flush=True)
    game_id = None
    while not page.is_closed():
        handle = page.wait_for_function(NEXT_TURN, polling=100, timeout=0)
        turn = handle.json_value()
        handle.dispose()
        if "message" in turn:
            print(turn["message"], flush=True)
        else:
            if turn["gameId"] != game_id:
                game_id = turn["gameId"]
                print(f"\n{MOVE_HEADER}", flush=True)
            play_turn(page, turn, agent, depth, budget_ms)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python run.py postmortem",
        description="Play the 'You play' side on AbalonePostMortem after you click New game.",
    )
    parser.add_argument("--model", choices=sorted(AGENTS_BY_ID), default="default")
    parser.add_argument("--depth", type=int, choices=range(1, MAX_SEARCH_DEPTH + 1), metavar=f"1-{MAX_SEARCH_DEPTH}",
                        help="Max depth (default: preset).")
    parser.add_argument("--time-limit", type=float, default=1, metavar="SECONDS",
                        help="Local search budget per move in seconds (default: 1).")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.time_limit * 1000 <= 2**31 - 1:
        parser.error("--time-limit must be at least 0.001 seconds and fit in signed 32-bit milliseconds")
    agent = get_agent(args.model)
    preflight_or_exit("python setup.py build_ext --inplace")
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError:
        parser.error("Run 'python -m pip install playwright' and 'python -m playwright install chromium'.")

    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=False)
            page = browser.new_page(no_viewport=True)
            try:
                run(page, agent, args.depth or agent.default_depth, round(args.time_limit * 1000))
            except Error:
                if not page.is_closed():
                    raise
            finally:
                browser.close()
    except KeyboardInterrupt:
        pass
    except (Error, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
