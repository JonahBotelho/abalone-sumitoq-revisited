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

/* Enumerates potential push leads by direction before checking the exact push rule. */
int
generate_push_moves_native(const BoardState *board, int player, NativeMove *moves)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t friendly = board->bits[player];
    int move_count = 0;
    uint8_t dir;
    for (dir = 0; dir < DIR_COUNT; ++dir) {
        uint8_t reverse = OPPOSITE_DIR[dir];
        uint64_t leads = friendly & shift_bits(friendly, dir) & shift_bits(board->bits[opponent], reverse);
        while (leads != 0) {
            uint8_t tail = g_cell_index[first_set_bit(leads)];
            int count;
            leads &= leads - 1;
            for (count = 2; count <= 3; ++count) {
                uint16_t id;
                tail = g_neighbors[tail][reverse];
                if (tail == INVALID_INDEX || board->cells[tail] != player) {
                    break;
                }
                id = g_inline_ids[tail][dir][count - 1];
                if (id != 0 && can_move_inline(board, &g_move_catalog[id].move, opponent) &&
                        !append_move(&g_move_catalog[id].move, moves, &move_count)) {
                    return -1;
                }
            }
        }
    }
    return move_count;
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
            qsort(order->keys + order->next, (size_t) (order->count - order->next),
                  sizeof(order->keys[0]), compare_order_keys);
            order->sorted = 1;
        }
    }
    return (int) (order->keys[order->next++] & 255);
}
