/* Generates legal moves using a geometry-only catalog. */
#include "common.h"

/* A friendly group may push a shorter opposing group with an open exit. */
static int
can_move_inline(const BoardState *board, const NativeMove *move, int opponent)
{
    uint8_t ahead = g_neighbors[move->leading][move->dir_idx];
    int pushed = 0;
    while (ahead != INVALID_INDEX && board->cells[ahead] == opponent) {
        if (++pushed >= move->count) {
            return 0;
        }
        ahead = g_neighbors[ahead][move->dir_idx];
    }
    return ahead == INVALID_INDEX || board->cells[ahead] == EMPTY;
}

static int
list_marbles(const BoardState *board, int player, uint8_t *marbles)
{
    int cell;
    int count = 0;
    for (cell = 0; cell < CELL_COUNT; ++cell) {
        if (board->cells[cell] == player) {
            marbles[count++] = (uint8_t) cell;
        }
    }
    return count;
}

static int
append_move(const NativeMove *move, NativeMove *moves, int *count)
{
    if (*count == MAX_MOVES) {
        return 0;
    }
    moves[(*count)++] = *move;
    return 1;
}

int
generate_legal_moves_native(const BoardState *board, int player, NativeMove *moves)
{
    uint8_t marbles[CELL_COUNT];
    int marble_count = list_marbles(board, player, marbles);
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t friendly = board->bits[player];
    uint64_t occupied = friendly | board->bits[opponent];
    int move_count = 0;
    int index;
    for (index = 0; index < marble_count; ++index) {
        uint8_t start = marbles[index];
        int direction;
        for (direction = 0; direction < DIR_COUNT; ++direction) {
            uint8_t dir = REFERENCE_DIRS[direction];
            int length;
            for (length = 0; length < 3; ++length) {
                uint16_t id = g_inline_ids[start][dir][length];
                const MoveEffect *effect = &g_move_catalog[id];
                if (id == 0 || (effect->sources & friendly) != effect->sources) {
                    break;
                }
                if (can_move_inline(board, &effect->move, opponent) &&
                        !append_move(&effect->move, moves, &move_count)) {
                    return -1;
                }
            }
        }
    }
    for (index = 0; index < marble_count; ++index) {
        uint8_t start = marbles[index];
        int axis;
        for (axis = 0; axis < 3; ++axis) {
            uint8_t axis_dir = POSITIVE_DIRS[axis];
            uint8_t end = start;
            int length;
            for (length = 0; length < 2; ++length) {
                int direction;
                end = g_neighbors[end][axis_dir];
                if (end == INVALID_INDEX || board->cells[end] != player) {
                    break;
                }
                for (direction = 0; direction < DIR_COUNT; ++direction) {
                    uint8_t dir = REFERENCE_DIRS[direction];
                    uint16_t id = g_broadside_ids[start][axis][length][dir];
                    const MoveEffect *effect = &g_move_catalog[id];
                    if (id != 0 && (effect->destinations & occupied) == 0 &&
                            !append_move(&effect->move, moves, &move_count)) {
                        return -1;
                    }
                }
            }
        }
    }
    return move_count;
}

#define BOARD_BITS ((1ULL << CELL_COUNT) - 1ULL)

static int
emit_moves(uint64_t starts, const uint16_t *ids, size_t stride, NativeMove *moves, int count)
{
    while (starts != 0) {
        uint8_t cell = g_cell_index[first_set_bit(starts)];
        starts &= starts - 1;
        if (count == MAX_MOVES) {
            return -1;
        }
        moves[count++] = g_move_catalog[ids[(size_t) cell * stride]].move;
    }
    return count;
}

/* The same moves as generate_legal_moves_native, found with whole-board masks per direction
 * and length. The list order differs; search ranks moves by unique keys, so it does not care.
 * A mask bit marks a group's first marble; r(x) moves each bit one step against the move. */
int
generate_search_moves_native(const BoardState *board, int player, NativeMove *moves)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t friendly = board->bits[player];
    uint64_t enemy = board->bits[opponent];
    uint64_t occupied = friendly | enemy;
    uint64_t empty = ~occupied & BOARD_BITS;
    int count = 0;
    uint8_t dir;
    int axis;

    for (dir = 0; dir < DIR_COUNT; ++dir) {
        uint8_t back = OPPOSITE_DIR[dir];
        /* fK, eK, oK, cK: the cell K steps ahead is friendly, empty, enemy, occupied. */
        uint64_t f1 = shift_bits(friendly, back);
        uint64_t f2 = shift_bits(f1, back);
        uint64_t e1 = shift_bits(empty, back);
        uint64_t e2 = shift_bits(e1, back);
        uint64_t e3 = shift_bits(e2, back);
        uint64_t o1 = shift_bits(enemy, back);
        uint64_t o2 = shift_bits(o1, back);
        uint64_t o3 = shift_bits(o2, back);
        uint64_t o4 = shift_bits(o3, back);
        uint64_t c3 = shift_bits(shift_bits(shift_bits(occupied, back), back), back);
        uint64_t c4 = shift_bits(c3, back);
        uint64_t c5 = shift_bits(c4, back);
        uint64_t pairs = friendly & f1;
        uint64_t triples = pairs & f2;
        /* An off-board cell is never occupied, so ~cK also admits a push off the edge. */
        uint64_t singles = friendly & e1;
        uint64_t doubles = pairs & (e2 | (o2 & ~c3));
        uint64_t trebles = triples & (e3 | (o3 & ~c4) | (o3 & o4 & ~c5));
        const uint16_t *ids = &g_inline_ids[0][dir][0];
        size_t stride = DIR_COUNT * 3;
        if ((count = emit_moves(singles, ids, stride, moves, count)) < 0 ||
                (count = emit_moves(doubles, ids + 1, stride, moves, count)) < 0 ||
                (count = emit_moves(trebles, ids + 2, stride, moves, count)) < 0) {
            return -1;
        }
    }

    for (axis = 0; axis < 3; ++axis) {
        uint8_t along = POSITIVE_DIRS[axis];
        uint8_t along_back = OPPOSITE_DIR[along];
        uint64_t pairs = friendly & shift_bits(friendly, along_back);
        for (dir = 0; dir < DIR_COUNT; ++dir) {
            uint64_t clear;
            uint64_t pair_moves;
            uint64_t triple_moves;
            const uint16_t *ids = &g_broadside_ids[0][axis][0][dir];
            size_t stride = 3 * 2 * DIR_COUNT;
            if (dir == along || dir == along_back) {
                continue;
            }
            clear = shift_bits(empty, OPPOSITE_DIR[dir]);
            pair_moves = pairs & clear & shift_bits(clear, along_back);
            triple_moves = pair_moves & shift_bits(pair_moves, along_back);
            if ((count = emit_moves(pair_moves, ids, stride, moves, count)) < 0 ||
                    (count = emit_moves(triple_moves, ids + DIR_COUNT, stride, moves, count)) < 0) {
                return -1;
            }
        }
    }
    return count;
}

/* Legal inline pushes, found with the same masks as generate_search_moves_native. Quiescence
 * ranks them by unique keys, so the list order does not matter. */
int
generate_push_moves_native(const BoardState *board, int player, NativeMove *moves)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t friendly = board->bits[player];
    uint64_t enemy = board->bits[opponent];
    uint64_t occupied = friendly | enemy;
    int count = 0;
    uint8_t dir;
    for (dir = 0; dir < DIR_COUNT; ++dir) {
        uint8_t back = OPPOSITE_DIR[dir];
        uint64_t pairs = friendly & shift_bits(friendly, back);
        uint64_t o2;
        uint64_t o3;
        uint64_t c3;
        uint64_t c4;
        uint64_t doubles;
        uint64_t trebles;
        const uint16_t *ids;
        if (pairs == 0) {
            continue;
        }
        o2 = shift_bits(shift_bits(enemy, back), back);
        if (o2 == 0) {
            continue;
        }
        o3 = shift_bits(o2, back);
        c3 = shift_bits(shift_bits(shift_bits(occupied, back), back), back);
        c4 = shift_bits(c3, back);
        doubles = pairs & o2 & ~c3;
        trebles = pairs & shift_bits(pairs, back) & o3 &
            (~c4 | (shift_bits(o3, back) & ~shift_bits(c4, back)));
        ids = &g_inline_ids[0][dir][0];
        if ((count = emit_moves(doubles, ids + 1, DIR_COUNT * 3, moves, count)) < 0 ||
                (count = emit_moves(trebles, ids + 2, DIR_COUNT * 3, moves, count)) < 0) {
            return -1;
        }
    }
    return count;
}

/* Reports whether a move begins by pushing an opposing marble inline. */
static int
is_push_move(const BoardState *board, int player, const NativeMove *move)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    uint8_t ahead;
    if (!move->is_inline || move->count < 2) {
        return 0;
    }
    ahead = g_neighbors[move->leading][move->dir_idx];
    return ahead != INVALID_INDEX && board->cells[ahead] == (uint8_t) opponent;
}

/* Validates a cached catalog move without enumerating the other legal moves. */
int
is_catalog_move_legal(const BoardState *board, int player, const NativeMove *move)
{
    const MoveEffect *effect = &g_move_catalog[move->id];
    uint64_t friendly = board->bits[player];
    int opponent = player == BLACK ? WHITE : BLACK;

    if (move->id == 0 || (effect->sources & friendly) != effect->sources) {
        return 0;
    }
    if (move->is_inline) {
        return can_move_inline(board, move, opponent);
    }
    return (effect->destinations & (friendly | board->bits[opponent])) == 0;
}

static int
compare_order_keys(const void *left, const void *right)
{
    uint64_t a = *(const uint64_t *) left;
    uint64_t b = *(const uint64_t *) right;
    return (a > b) - (a < b);
}

/* Builds unique sort keys: priority, history rank, stable move order, then list index. */
static void
build_order_keys(
    const BoardState *board,
    int player,
    const NativeMove *moves,
    int count,
    const NativeMove *tt_move,
    const NativeMove *killer_move,
    const int16_t *history,
    uint64_t *keys
)
{
    int index;
    for (index = 0; index < count; ++index) {
        const NativeMove *move = &moves[index];
        unsigned int priority;
        int rank = 0;
        uint64_t key;

        if (tt_move->id != 0 && move->id == tt_move->id) {
            priority = 0;
        } else if (killer_move->id != 0 && move->id == killer_move->id) {
            priority = 1;
        } else {
            priority = is_push_move(board, player, move) ? 2 : 3;
        }
        if (history != NULL) {
            rank = history[move->id] + 24 * g_move_catalog[move->id].center_gain;
        }
        key = (uint64_t) priority;
        key = (key << 13) | (unsigned int) (4096 - rank);
        key = (key << 2) | (3U - move->count);
        key = (key << 8) | move->order_pos1;
        key = (key << 1) | move->order_inline_flag;
        key = (key << 8) | move->order_pos2;
        key = (key << 3) | move->order_dir_rank;
        keys[index] = (key << 8) | (unsigned int) index;
    }
}

/* Sorts using the stable move order and an optional history rank. */
void
order_moves(
    const BoardState *board,
    int player,
    NativeMove *moves,
    int count,
    const NativeMove *tt_move,
    const NativeMove *killer_move,
    const int16_t *history
)
{
    uint64_t keys[MAX_MOVES];
    NativeMove ordered[MAX_MOVES];
    int index;
    build_order_keys(board, player, moves, count, tt_move, killer_move, history, keys);
    qsort(keys, (size_t) count, sizeof(keys[0]), compare_order_keys);
    for (index = 0; index < count; ++index) {
        ordered[index] = moves[keys[index] & 255];
    }
    memcpy(moves, ordered, sizeof(*moves) * (size_t) count);
}

void
move_order_init(
    MoveOrder *order,
    const BoardState *board,
    int player,
    const NativeMove *moves,
    int count,
    const NativeMove *tt_move,
    const NativeMove *killer_move,
    const int16_t *history
)
{
    build_order_keys(board, player, moves, count, tt_move, killer_move, history, order->keys);
    order->count = count;
    order->next = 0;
    order->sorted = 0;
}

/* Keys are unique, so picking minimums and sorting the tail give the order_moves sequence. */
int
move_order_next(MoveOrder *order)
{
    if (order->next >= order->count) {
        return -1;
    }
    if (!order->sorted) {
        if (order->next < MOVE_ORDER_PICKS) {
            int best = order->next;
            int index;
            uint64_t key;
            for (index = order->next + 1; index < order->count; ++index) {
                if (order->keys[index] < order->keys[best]) {
                    best = index;
                }
            }
            key = order->keys[best];
            order->keys[best] = order->keys[order->next];
            order->keys[order->next] = key;
        } else {
            /* Tails are short; an inlined insertion sort beats qsort and its callbacks. */
            uint64_t *keys = order->keys;
            int index;
            for (index = order->next + 1; index < order->count; ++index) {
                uint64_t key = keys[index];
                int slot = index;
                while (slot > order->next && keys[slot - 1] > key) {
                    keys[slot] = keys[slot - 1];
                    --slot;
                }
                keys[slot] = key;
            }
            order->sorted = 1;
        }
    }
    return (int) (order->keys[order->next++] & 255);
}
