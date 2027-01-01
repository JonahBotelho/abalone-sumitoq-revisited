/* Flat board, move, and search interfaces for the WebAssembly modules. */
#include "common.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

typedef struct {
    double score;
    double nodes;
    int32_t completed_depth;
    int32_t timed_out;
    int32_t avoidance_applied;
    int32_t root_candidate_count;
    uint8_t move_count;
    uint8_t move_dir_idx;
    uint8_t move_is_inline;
    uint8_t move_marbles[3];
    uint8_t _pad[2];
} WasmSearchResult;

typedef struct {
    double score;
    int32_t depth;
    uint8_t move_count;
    uint8_t move_dir_idx;
    uint8_t move_is_inline;
    uint8_t move_marbles[3];
    uint8_t _pad[2];
} WasmRootCandidate;

_Static_assert(sizeof(WasmSearchResult) == 40, "Unexpected Wasm search result layout");
_Static_assert(sizeof(WasmRootCandidate) == 24, "Unexpected Wasm root candidate layout");

#if defined(__EMSCRIPTEN__) && defined(ABALONE_SINGLE_THREADED)
/* Copy the finished iteration while the stack-backed root move is valid.
 * The worker installs this listener only for speculative reply searches. */
EM_JS(void, publish_iteration, (int count, int dir, int in_line, const uint8_t *cells,
                                double score, double nodes, int depth), {
    const listener = Module['onIteration'];
    if (listener) listener({
        move: { count, dirIdx: dir, isInline: Boolean(in_line),
                marbles: Array.from(HEAPU8.subarray(cells, cells + count)) },
        score, nodes, completedDepth: depth,
    });
});

void
wasm_publish_iteration(const NativeMove *move, double score, uint64_t nodes, int depth)
{
    publish_iteration(move->count, move->dir_idx, move->is_inline, move->marbles,
                      score, (double) nodes, depth);
}
#endif

static int
build_input_move(const uint8_t *marbles, int count, uint8_t dir_idx, NativeMove *move)
{
    uint8_t canonical[3];
    int index;

    if (marbles == NULL || count < 1 || count > 3 || dir_idx >= DIR_COUNT) {
        return 0;
    }
    for (index = 0; index < count; ++index) {
        if (marbles[index] >= CELL_COUNT) {
            return 0;
        }
        canonical[index] = marbles[index];
    }
    canonicalize_indices(canonical, count);
    build_move(canonical, count, dir_idx, move);
    return 1;
}

static uint16_t
lookup_catalog_move_id(const uint8_t *canonical_marbles, int count, uint8_t dir_idx)
{
    NativeMove move;
    uint16_t id = 0;

    if (!build_input_move(canonical_marbles, count, dir_idx, &move)) {
        return 0;
    }
    if (move.is_inline) {
        id = g_inline_ids[dir_idx][count - 1][g_bit_index[move.trailing]];
    } else if (count >= 2) {
        const uint8_t *canonical = move.marbles;
        int line_dir = dir_index_from_delta(
            g_rows[canonical[1]] - g_rows[canonical[0]],
            g_cols[canonical[1]] - g_cols[canonical[0]]
        );
        int axis;

        for (axis = 0; axis < 3; ++axis) {
            if (POSITIVE_DIRS[axis] == line_dir) {
                id = g_broadside_ids[axis][dir_idx][count - 2][g_bit_index[canonical[0]]];
                break;
            }
        }
    }
    return id != 0 && move_equal(&g_move_catalog[id].move, &move) ? id : 0;
}

static void
write_move_marbles(uint8_t *out_marbles, const NativeMove *move)
{
    memset(out_marbles, INVALID_INDEX, 3);
    memcpy(out_marbles, move->marbles, move->count);
}

EMSCRIPTEN_KEEPALIVE void
wasm_init(void)
{
    init_tables();
}

EMSCRIPTEN_KEEPALIVE int
wasm_is_threaded(void)
{
#ifdef __EMSCRIPTEN_PTHREADS__
    return 1;
#else
    return 0;
#endif
}

/* With shared memory the page can end a search early by writing here. */
EMSCRIPTEN_KEEPALIVE volatile int32_t *
wasm_cancel_flag(void)
{
    return &g_cancel_search;
}

EMSCRIPTEN_KEEPALIVE void
wasm_set_max_threads(int count)
{
    set_native_root_threads_override(count);
}

EMSCRIPTEN_KEEPALIVE int
wasm_generate_legal_moves(const uint8_t *cells, int player, uint8_t *out_moves)
{
    BoardState board;
    NativeMove moves[MAX_MOVES];
    int move_count;
    int index;

    init_tables();
    if (cells == NULL || out_moves == NULL || (player != BLACK && player != WHITE) ||
            !board_init(&board, cells, 0, 0)) {
        return -1;
    }
    move_count = generate_legal_moves_native(&board, player, moves);
    for (index = 0; index < move_count; ++index) {
        const NativeMove *move = &moves[index];
        uint8_t *out_move = out_moves + index * 6;
        out_move[0] = move->count;
        out_move[1] = move->dir_idx;
        out_move[2] = move->is_inline;
        write_move_marbles(out_move + 3, move);
    }
    return move_count;
}

EMSCRIPTEN_KEEPALIVE int
wasm_apply_move(
    uint8_t *cells, int32_t *scores, int player, const uint8_t *marbles, int count,
    int dir_idx, uint8_t *out_pushed, int32_t *out_pushed_count, int32_t *out_pushoff
)
{
    BoardState board;
    uint16_t move_id;
    const NativeMove *move;
    uint8_t pushed[2];
    int pushed_count;
    int pushoff;

    init_tables();
    if (cells == NULL || scores == NULL || (player != BLACK && player != WHITE) ||
            dir_idx < 0 || dir_idx >= DIR_COUNT || !board_init(&board, cells, scores[0], scores[1])) {
        return 0;
    }
    move_id = lookup_catalog_move_id(marbles, count, (uint8_t) dir_idx);
    if (move_id == 0) {
        return 0;
    }
    move = &g_move_catalog[move_id].move;
    if (!is_catalog_move_legal(&board, player, move)) {
        return 0;
    }

    apply_move_with_info_native(&board, move, player, pushed, &pushed_count, &pushoff);
    board_cells(&board, cells);
    scores[0] = board.scores[BLACK];
    scores[1] = board.scores[WHITE];
    if (out_pushed != NULL) {
        memcpy(out_pushed, pushed, (size_t) pushed_count);
    }
    if (out_pushed_count != NULL) {
        *out_pushed_count = pushed_count;
    }
    if (out_pushoff != NULL) {
        *out_pushoff = pushoff;
    }
    return 1;
}

EMSCRIPTEN_KEEPALIVE double
wasm_evaluate_weighted(
    const uint8_t *cells, int black_score, int white_score, int player, const double *weights
)
{
    BoardState board;

    init_tables();
    if (cells == NULL || weights == NULL || (player != BLACK && player != WHITE) ||
            !board_init(&board, cells, black_score, white_score)) {
        return NAN;
    }
    return evaluate_weighted_native(&board, player, weights);
}

EMSCRIPTEN_KEEPALIVE int
wasm_search_result_size(void)
{
    return sizeof(WasmSearchResult);
}

EMSCRIPTEN_KEEPALIVE int
wasm_root_candidate_size(void)
{
    return sizeof(WasmRootCandidate);
}

EMSCRIPTEN_KEEPALIVE int
wasm_search_weighted(
    const uint8_t *cells,
    int black_score,
    int white_score,
    int player,
    const double *weights,
    int requested_depth,
    int max_quiescence_depth,
    int has_deadline,
    int time_budget_ms,
    int has_remaining_game_moves,
    int remaining_game_moves,
    int tie_break_lexicographic,
    const uint8_t *avoid_move_bytes,
    int root_candidate_limit,
    int check_immediate_win,
    int force_serial,
    WasmSearchResult *out_result,
    WasmRootCandidate *out_candidates
)
{
    BoardState board;
    NativeMove avoid_move;
    const NativeMove *avoid = NULL;
    SearchResultNative *native_res;
    int candidate_count;

    init_tables();
    if (cells == NULL || weights == NULL || out_result == NULL ||
            (player != BLACK && player != WHITE) || !board_init(&board, cells, black_score, white_score)) {
        return -1;
    }
    if (avoid_move_bytes != NULL && avoid_move_bytes[0] > 0) {
        if (!build_input_move(avoid_move_bytes + 3, avoid_move_bytes[0], avoid_move_bytes[1], &avoid_move)) {
            return -1;
        }
        avoid = &avoid_move;
    }

    native_res = calloc(1, sizeof(*native_res));
    if (native_res == NULL) {
        return -1;
    }
    if (!check_immediate_win || !find_immediate_terminal_win_native(
            &board, player, tie_break_lexicographic, root_candidate_limit, native_res)) {
        int status = (force_serial ? search_weighted_native_serial_for_testing : search_weighted_native)(
            &board, player, weights, requested_depth, max_quiescence_depth, has_deadline,
            time_budget_ms, has_remaining_game_moves, remaining_game_moves, tie_break_lexicographic,
            avoid, root_candidate_limit, native_res
        );
        if (status < 0) {
            free(native_res);
            return -1;
        }
    }

    /* Native serial search can report every root candidate when diagnostics are enabled. */
    candidate_count = native_res->root_candidate_count;
    if (root_candidate_limit <= 0) {
        candidate_count = 0;
    } else if (candidate_count > root_candidate_limit) {
        candidate_count = root_candidate_limit;
    }

    memset(out_result, 0, sizeof(*out_result));
    out_result->score = native_res->score;
    out_result->nodes = (double) native_res->nodes;
    out_result->completed_depth = native_res->completed_depth;
    out_result->timed_out = native_res->timed_out;
    out_result->avoidance_applied = native_res->avoidance_applied;
    out_result->root_candidate_count = candidate_count;
    out_result->move_count = native_res->move.count;
    out_result->move_dir_idx = native_res->move.dir_idx;
    out_result->move_is_inline = native_res->move.is_inline;
    write_move_marbles(out_result->move_marbles, &native_res->move);

    if (out_candidates != NULL) {
        int index;
        for (index = 0; index < candidate_count; ++index) {
            const RootCandidate *candidate = &native_res->root_candidates[index];
            WasmRootCandidate *out_candidate = &out_candidates[index];
            memset(out_candidate, 0, sizeof(*out_candidate));
            out_candidate->score = candidate->score;
            out_candidate->depth = candidate->depth;
            out_candidate->move_count = candidate->move.count;
            out_candidate->move_dir_idx = candidate->move.dir_idx;
            out_candidate->move_is_inline = candidate->move.is_inline;
            write_move_marbles(out_candidate->move_marbles, &candidate->move);
        }
    }
    free(native_res);
    return 0;
}
