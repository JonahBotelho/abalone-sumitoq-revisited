/* Generates legal moves using a geometry-only catalog. */
#include "common.h"

/* A friendly group may push a shorter opposing group with an open exit. */
static int
can_move_inline(const BoardState *board, const NativeMove *move, int opponent)
{
    uint8_t ahead = g_neighbors[move->leading][move->dir_idx];
    int pushed = 0;
    while (ahead != INVALID_INDEX && has_marble(board, opponent, ahead)) {
        if (++pushed >= move->count) {
            return 0;
        }
        ahead = g_neighbors[ahead][move->dir_idx];
    }
    return ahead == INVALID_INDEX || ((board->bits[BLACK] | board->bits[WHITE]) & bit_for(ahead)) == 0;
}

static int
list_marbles(const BoardState *board, int player, uint8_t *marbles)
{
    int cell;
    int count = 0;
    for (cell = 0; cell < CELL_COUNT; ++cell) {
        if (has_marble(board, player, (uint8_t) cell)) {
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
                uint16_t id = g_inline_ids[dir][length][g_bit_index[start]];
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
                if (end == INVALID_INDEX || !has_marble(board, player, end)) {
                    break;
                }
                for (direction = 0; direction < DIR_COUNT; ++direction) {
                    uint8_t dir = REFERENCE_DIRS[direction];
                    uint16_t id = g_broadside_ids[axis][dir][length][g_bit_index[start]];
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
emit_moves(uint64_t starts, const uint16_t *ids, uint64_t *moves, int count)
{
    while (starts != 0) {
        unsigned int bit = first_set_bit(starts);
        starts &= starts - 1;
        if (count == MAX_MOVES) {
            return -1;
        }
        moves[count++] = g_order_template[ids[bit]];
    }
    return count;
}

/* Work backwards from a free exit. For a push the exit may be off the board.
 * Extending a legal pair by one marble also covers all one-enemy triple pushes.
 * Only a triple can push a second enemy. */
static HOT_INLINE int
emit_inline_moves(uint64_t friendly, uint64_t enemy, uint64_t singles, uint8_t dir,
                  uint64_t *moves, int count)
{
    uint8_t back = dir ^ 1;
    uint64_t exposed = enemy & ~shift_bits(friendly | enemy, back);
    uint64_t one = shift_bits(exposed, back);
    uint64_t two = shift_bits(enemy & one, back);
    uint64_t doubles = friendly & shift_bits(singles | (friendly & one), back);
    uint64_t pair_behind_two = friendly & shift_bits(friendly & two, back);
    uint64_t trebles = friendly & shift_bits(doubles | pair_behind_two, back);
    if ((count = emit_moves(singles, g_inline_ids[dir][0], moves, count)) < 0 ||
            (count = emit_moves(doubles, g_inline_ids[dir][1], moves, count)) < 0) {
        return -1;
    }
    return emit_moves(trebles, g_inline_ids[dir][2], moves, count);
}

/* The same moves as generate_legal_moves_native, found with whole-board masks per direction
 * and length. The list order differs; search ranks moves by unique keys, so it does not care.
 * A mask bit marks the first marble of the moving group. */
int
generate_search_moves_native(const BoardState *board, int player, uint64_t *moves)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t friendly = board->bits[player];
    uint64_t enemy = board->bits[opponent];
    uint64_t occupied = friendly | enemy;
    uint64_t empty = ~occupied & BOARD_BITS;
    int count = 0;
    uint8_t dir;
    int axis;
    uint64_t singles[DIR_COUNT];

    for (dir = 0; dir < DIR_COUNT; ++dir) {
        singles[dir] = friendly & shift_bits(empty, dir ^ 1);
        count = emit_inline_moves(friendly, enemy, singles[dir], dir, moves, count);
        if (count < 0) {
            return -1;
        }
    }

    for (axis = 0; axis < 3; ++axis) {
        uint8_t along = POSITIVE_DIRS[axis];
        uint8_t along_back = OPPOSITE_DIR[along];
        for (dir = 0; dir < DIR_COUNT; ++dir) {
            uint64_t pair_moves;
            uint64_t triple_moves;
            if (dir == along || dir == along_back) {
                continue;
            }
            pair_moves = singles[dir] & shift_bits(singles[dir], along_back);
            triple_moves = pair_moves & shift_bits(pair_moves, along_back);
            if ((count = emit_moves(pair_moves, g_broadside_ids[axis][dir][0], moves, count)) < 0 ||
                    (count = emit_moves(triple_moves, g_broadside_ids[axis][dir][1], moves, count)) < 0) {
                return -1;
            }
        }
    }
    return count;
}

/* Legal inline pushes, found with the same masks as generate_search_moves_native. Quiescence
 * ranks them by unique keys, so the list order does not matter. */
int
generate_push_moves_native(const BoardState *board, int player, uint64_t *moves)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    uint64_t friendly = board->bits[player];
    uint64_t enemy = board->bits[opponent];
    int count = 0;
    /* Constant directions let both native and Wasm builds fold the bit shifts. */
    if ((count = emit_inline_moves(friendly, enemy, 0, 0, moves, count)) < 0 ||
            (count = emit_inline_moves(friendly, enemy, 0, 1, moves, count)) < 0 ||
            (count = emit_inline_moves(friendly, enemy, 0, 2, moves, count)) < 0 ||
            (count = emit_inline_moves(friendly, enemy, 0, 3, moves, count)) < 0 ||
            (count = emit_inline_moves(friendly, enemy, 0, 4, moves, count)) < 0 ||
            (count = emit_inline_moves(friendly, enemy, 0, 5, moves, count)) < 0) {
        return -1;
    }
    return count;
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

/* Rank legal moves by hint, killer, push, then quiet. Only a legal inline
 * push can have an enemy in its destination mask. Preserve this grouping:
 * minimax may stop at the first pruned quiet move. */
static inline uint64_t
ranked_key(uint64_t base, uint64_t enemy, uint16_t hint, uint16_t killer, const int16_t *history)
{
    uint16_t id = (uint16_t) (base & MOVE_ID_MASK);
    uint64_t priority = id == hint ? 0 : id == killer ? 1 :
        3 - ((enemy >> (base >> ORDER_PRIORITY_SHIFT)) & 1);
    /* History is bounded to +/-1024 and the rank is biased by 4096.
     * Unsigned arithmetic also covers a negative history adjustment. */
    uint64_t key = history == NULL ? (base & ORDER_TAIL_MASK) :
        (base & ORDER_RANK_MASK) - ((uint64_t) history[id] << MOVE_KEY_BITS);
    return (priority << ORDER_PRIORITY_SHIFT) | key;
}

/* Root searches need the entire ordered list. */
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
    uint64_t enemy = board->bits[player == BLACK ? WHITE : BLACK];
    int index;
    for (index = 0; index < count; ++index) {
        keys[index] = ranked_key(g_order_template[moves[index].id], enemy, tt_move->id, killer_move->id, history);
    }
    qsort(keys, (size_t) count, sizeof(keys[0]), compare_order_keys);
    for (index = 0; index < count; ++index) {
        moves[index] = g_move_catalog[keys[index] & MOVE_ID_MASK].move;
    }
}

void
move_order_init(MoveOrder *order, const BoardState *board, int player, int count,
                const NativeMove *tt_move, const NativeMove *killer_move, const int16_t *history)
{
    uint64_t enemy = board->bits[player == BLACK ? WHITE : BLACK];
    int index;
    for (index = 0; index < count; ++index) {
        order->keys[index] = ranked_key(order->keys[index], enemy, tt_move->id, killer_move->id, history);
    }
    order->count = count;
    order->next = 0;
}

/* All tactical moves have equal priority except a possible table hint.
 * A bare ID sorts before every full key (the two positions always differ). */
void
push_order_init(MoveOrder *order, int count, uint16_t hint)
{
    int index;
    for (index = 0; index < count; ++index) {
        uint64_t key = order->keys[index] & ORDER_TAIL_MASK;
        order->keys[index] = (key & MOVE_ID_MASK) == hint ? hint : key;
    }
    order->count = count;
    order->next = 0;
}

/* Pick only as many moves as the search actually visits. */
const NativeMove *
move_order_next(MoveOrder *order)
{
    int best = order->next;
    uint64_t key = order->keys[best];
    int index;
    for (index = best + 1; index < order->count; ++index) {
        uint64_t next = order->keys[index];
        best = next < key ? index : best;
        key = next < key ? next : key;
    }
    order->keys[best] = order->keys[order->next++];
    return &g_move_catalog[key & MOVE_ID_MASK].move;
}
