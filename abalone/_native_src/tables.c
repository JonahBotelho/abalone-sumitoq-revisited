/* Initializes shared lookup tables, hashing data, and move-ordering helpers. */
#include "common.h"

#ifdef _WIN32
#include <windows.h>
#else
#ifndef ABALONE_SINGLE_THREADED
#include <pthread.h>
#endif
#include <time.h>
#endif

const int8_t DIR_DR[DIR_COUNT] = {0, 0, 1, -1, 1, -1};
const int8_t DIR_DC[DIR_COUNT] = {1, -1, 0, 0, 1, -1};
const uint8_t OPPOSITE_DIR[DIR_COUNT] = {1, 0, 3, 2, 5, 4};
const uint8_t REFERENCE_DIRS[DIR_COUNT] = {4, 0, 3, 5, 1, 2};
const uint8_t POSITIVE_DIRS[3] = {0, 2, 4};
const uint8_t DIR_NAME_RANK[DIR_COUNT] = {0, 5, 2, 3, 1, 4};

int8_t g_pos_index[9][10];
uint8_t g_rows[CELL_COUNT];
uint8_t g_cols[CELL_COUNT];
uint8_t g_neighbors[CELL_COUNT][DIR_COUNT];
uint8_t g_bit_index[CELL_COUNT];
uint64_t g_adj_masks[CELL_COUNT];
uint8_t g_edge_risk[CELL_COUNT];
uint8_t g_edge_pressure[CELL_COUNT];
int8_t g_lmr_reductions[LMR_DEPTHS][LMR_MOVES];
int8_t g_deep_lmr_reductions[LMR_DEPTHS][LMR_MOVES];
/* LMR divisor 1.75 with one more ply in null-window probes, plus IIR from depth 5: depth 20
 * in 8-90 s on 20 threads instead of an estimated 9-11 minutes, and +38 Elo [+4, +73] over
 * 300 games at 0.3 s per move against the old rules. */
/* Frontier pruning to depth 6 (RFP), 3 (futility) and 6 (LMP keeps 10 + 2 d^2 quiet moves):
 * +18 Elo [-9, +45] over 480 timed games and depth 18 1.24x sooner on 20 threads. */
SearchParams g_search_params = {1.75, 3, 1, 2, 0, 6, 0.30, 3, 0.25, 6, 10.0, 2.0, 5};
/* Deep clocked searches reduce late moves earlier and scale the null-move
 * reduction with depth. The full quiescence budget stays in force. */
const SearchParams g_deep_params = {1.25, 2, 2, 2, 4, 7, 0.25, 4, 0.20, 6, 7.0, 1.5, 4};

/* With the default divisor no table entry sits within 4e-5 of a rounding edge, far above any
 * libm difference, so native and Wasm agree. Call only between searches. */
static void
init_reductions(int8_t reductions[LMR_DEPTHS][LMR_MOVES], double divisor)
{
    int depth;
    int moves;
    for (depth = 1; depth < LMR_DEPTHS; ++depth) {
        for (moves = 1; moves < LMR_MOVES; ++moves) {
            reductions[depth][moves] =
                (int8_t) (0.5 + log((double) depth) * log((double) moves) / divisor);
        }
    }
}

void
set_search_params(const SearchParams *params)
{
    g_search_params = *params;
    init_reductions(g_lmr_reductions, params->lmr_divisor);
}

uint64_t g_zobrist[CELL_COUNT][3];
uint64_t g_side_zobrist[3];
uint64_t g_budget_hash[BUDGET_HASH_SIZE];
uint32_t g_cell_features[CELL_COUNT];
uint64_t g_order_template[MOVE_CATALOG_CAPACITY];
#ifdef _MSC_VER
__declspec(align(64))
#else
_Alignas(64)
#endif
MoveEffect g_move_catalog[MOVE_CATALOG_CAPACITY];
uint16_t g_inline_ids[DIR_COUNT][3][CELL_COUNT];
uint16_t g_broadside_ids[3][DIR_COUNT][2][CELL_COUNT];

#if defined(ABALONE_SINGLE_THREADED)
static int g_tables_initialized = 0;
#elif defined(_WIN32)
static INIT_ONCE g_tables_once = INIT_ONCE_STATIC_INIT;
#else
static pthread_once_t g_tables_once = PTHREAD_ONCE_INIT;
#endif

#ifdef _WIN32
static LARGE_INTEGER g_timer_frequency;
#if defined(_MSC_VER) && defined(_M_X64)
int g_has_popcnt;
#endif
#endif

/* Advances the SplitMix64 generator used for deterministic Zobrist seeds. */
static uint64_t
next_splitmix64(uint64_t *generator_state)
{
    uint64_t mixed = (*generator_state += 0x9E3779B97F4A7C15ULL);
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBULL;
    return mixed ^ (mixed >> 31);
}

/* Registers a move whose source group and destinations depend only on geometry. */
static uint16_t
catalog_move(uint16_t id, const uint8_t *group, int count, uint8_t dir)
{
    MoveEffect *effect = &g_move_catalog[id];
    uint8_t canonical[3];
    int center_gain = 0;
    int index;
    for (index = 0; index < count; ++index) {
        uint8_t source = group[index];
        uint8_t destination = g_neighbors[source][dir];
        if (destination == INVALID_INDEX) {
            return 0;
        }
        canonical[index] = source;
    }
    canonicalize_indices(canonical, count);
    build_move(canonical, count, dir, &effect->move);
    effect->move.id = id;
    effect->front = g_neighbors[effect->move.leading][dir];
    /* Descending length, then the same fields as compare_ordering_key_tail. */
    g_order_template[id] = ((((3U - count) << 16) |
        ((uint32_t) effect->move.order_pos1 << 10) |
        ((uint32_t) effect->move.order_inline_flag << 9) |
        ((uint32_t) effect->move.order_pos2 << 3) | effect->move.order_dir_rank) << MOVE_ID_BITS) | id;
    for (index = 0; index < count; ++index) {
        uint8_t source = canonical[index];
        uint8_t destination = g_neighbors[source][dir];
        effect->sources |= bit_for(source);
        effect->destinations |= bit_for(destination);
        effect->hash_delta[BLACK - 1] ^= g_zobrist[source][BLACK] ^ g_zobrist[destination][BLACK];
        effect->hash_delta[WHITE - 1] ^= g_zobrist[source][WHITE] ^ g_zobrist[destination][WHITE];
        effect->feature_delta += g_cell_features[destination] - g_cell_features[source];
        center_gain += (int) (g_cell_features[source] >> FEATURE_CENTER_SHIFT) -
            (int) (g_cell_features[destination] >> FEATURE_CENTER_SHIFT);
    }
    g_order_template[id] |= ((uint64_t) (4096 - 24 * center_gain) << MOVE_KEY_BITS) |
        ((uint64_t) g_bit_index[effect->front] << ORDER_PRIORITY_SHIFT);
    return id;
}

static void
init_move_catalog(void)
{
    uint16_t next_id = 1;
    int cell;
    for (cell = 0; cell < CELL_COUNT; ++cell) {
        uint8_t dir;
        int axis;
        for (dir = 0; dir < DIR_COUNT; ++dir) {
            uint8_t group[3] = {(uint8_t) cell};
            int count;
            for (count = 1; count <= 3; ++count) {
                uint8_t next = g_neighbors[group[count - 1]][dir];
                if (next == INVALID_INDEX) {
                    break;
                }
                g_inline_ids[dir][count - 1][g_bit_index[cell]] = catalog_move(next_id++, group, count, dir);
                if (count < 3) {
                    group[count] = next;
                }
            }
        }
        for (axis = 0; axis < 3; ++axis) {
            uint8_t group[3] = {(uint8_t) cell};
            int count;
            for (count = 2; count <= 3; ++count) {
                group[count - 1] = g_neighbors[group[count - 2]][POSITIVE_DIRS[axis]];
                if (group[count - 1] == INVALID_INDEX) {
                    break;
                }
                for (dir = 0; dir < DIR_COUNT; ++dir) {
                    uint16_t id;
                    if (dir == POSITIVE_DIRS[axis] || dir == OPPOSITE_DIR[POSITIVE_DIRS[axis]]) {
                        continue;
                    }
                    id = catalog_move(next_id, group, count, dir);
                    g_broadside_ids[axis][dir][count - 2][g_bit_index[cell]] = id;
                    next_id += id != 0;
                }
            }
        }
    }
}

/* Builds board-coordinate tables, adjacency caches, edge metrics, and Zobrist keys. */
static void
init_tables_impl(void)
{
    int board_row;
    int board_col;
    int cell_idx;
    uint64_t seed;
    uint64_t shift_sources[DIR_COUNT][2] = {{0}};

    memset(g_pos_index, -1, sizeof(g_pos_index));
    cell_idx = 0;
    for (board_row = 0; board_row < 9; ++board_row) {
        int start_col = board_row <= 4 ? 1 : board_row - 3;
        int end_col = board_row <= 4 ? 5 + board_row : 9;
        for (board_col = start_col; board_col <= end_col; ++board_col) {
            /* Rotate by one row so east/west moves never wrap at bit 60. */
            uint8_t bit_index = (uint8_t) ((13 * board_row + board_col + 13) % CELL_COUNT);
            g_bit_index[cell_idx] = bit_index;
            g_rows[cell_idx] = (uint8_t) board_row;
            g_cols[cell_idx] = (uint8_t) board_col;
            g_pos_index[board_row][board_col] = (int8_t) cell_idx;
            cell_idx += 1;
        }
    }

    for (cell_idx = 0; cell_idx < CELL_COUNT; ++cell_idx) {
        int direction_idx;
        uint64_t mask = 0;
        uint8_t edge_risk = 2;
        uint8_t edge_pressure = 0;
        unsigned int degree = 0;
        int row_delta = (int) g_rows[cell_idx] - 4;
        int col_delta = (int) g_cols[cell_idx] - 5;
        int distance = (abs(row_delta) + abs(col_delta) + abs(row_delta - col_delta)) / 2;
        for (direction_idx = 0; direction_idx < DIR_COUNT; ++direction_idx) {
            int next_row = (int) g_rows[cell_idx] + DIR_DR[direction_idx];
            int next_col = (int) g_cols[cell_idx] + DIR_DC[direction_idx];
            uint8_t neighbor = INVALID_INDEX;
            if (next_row >= 0 && next_row < 9 && next_col >= 0 && next_col < 10) {
                int8_t mapped_index = g_pos_index[next_row][next_col];
                if (mapped_index >= 0) {
                    neighbor = (uint8_t) mapped_index;
                    mask |= bit_for(neighbor);
                    shift_sources[direction_idx][g_bit_index[cell_idx] > g_bit_index[neighbor]]
                        |= bit_for((uint8_t) cell_idx);
                    degree += 1;
                }
            }
            g_neighbors[cell_idx][direction_idx] = neighbor;
        }
        g_adj_masks[g_bit_index[cell_idx]] = mask;

        for (direction_idx = 0; direction_idx < DIR_COUNT; ++direction_idx) {
            uint8_t neighbor = g_neighbors[cell_idx][direction_idx];
            if (neighbor == INVALID_INDEX) {
                edge_risk = 0;
                break;
            }
            if (g_neighbors[neighbor][direction_idx] == INVALID_INDEX && edge_risk > 1) {
                edge_risk = 1;
            }
        }
        if (edge_risk == 0 || edge_risk == 1) {
            edge_pressure = 1;
        }
        g_edge_risk[cell_idx] = edge_risk == 0 ? 2 : (edge_risk == 1 ? 1 : 0);
        g_edge_pressure[cell_idx] = edge_pressure;
        g_cell_features[cell_idx] = degree |
            ((uint32_t) (g_edge_risk[cell_idx] + edge_pressure) << FEATURE_EDGE_SHIFT) |
            ((uint32_t) (distance * distance) << FEATURE_CENTER_SHIFT);
    }

    seed = 0xABA10EULL;
    for (cell_idx = 0; cell_idx < CELL_COUNT; ++cell_idx) {
        g_zobrist[cell_idx][BLACK] = next_splitmix64(&seed);
        g_zobrist[cell_idx][WHITE] = next_splitmix64(&seed);
    }
    g_side_zobrist[BLACK] = next_splitmix64(&seed);
    g_side_zobrist[WHITE] = next_splitmix64(&seed);

    for (cell_idx = 0; cell_idx < BUDGET_HASH_SIZE; ++cell_idx) {
        g_budget_hash[cell_idx] = mix_hash64((uint64_t) cell_idx + 2ULL);
    }
    set_search_params(&g_search_params);
    init_reductions(g_deep_lmr_reductions, g_deep_params.lmr_divisor);

    /* shift_bits uses hard-coded masks; they must match the geometry built above. */
    if (memcmp(shift_sources, SHIFT_SOURCES, sizeof(shift_sources)) != 0) {
        abort();
    }

    init_move_catalog();
    nnue_load_default();
#ifdef _WIN32
    QueryPerformanceFrequency(&g_timer_frequency);
#if defined(_MSC_VER) && defined(_M_X64)
    {
        int cpu_features[4];
        __cpuid(cpu_features, 1);
        g_has_popcnt = (cpu_features[2] & (1 << 23)) != 0;
    }
#endif
#endif
}

#if defined(_WIN32) && !defined(ABALONE_SINGLE_THREADED)
static BOOL CALLBACK
init_tables_once(PINIT_ONCE init_once, PVOID parameter, PVOID *context)
{
    (void) init_once;
    (void) parameter;
    (void) context;
    init_tables_impl();
    return TRUE;
}
#endif

void
init_tables(void)
{
#if defined(ABALONE_SINGLE_THREADED)
    if (!g_tables_initialized) {
        init_tables_impl();
        g_tables_initialized = 1;
    }
#elif defined(_WIN32)
    InitOnceExecuteOnce(&g_tables_once, init_tables_once, NULL, NULL);
#else
    pthread_once(&g_tables_once, init_tables_impl);
#endif
}

/* Returns a monotonic wall-clock timestamp in seconds for time-budget checks. */
double
monotonic_seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double) now.QuadPart / (double) g_timer_frequency.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + ((double) ts.tv_nsec / 1000000000.0);
#endif
}

/* Maps a row/column delta to the native direction index, or -1 when invalid. */
int
dir_index_from_delta(int dr, int dc)
{
    int direction_idx;
    for (direction_idx = 0; direction_idx < DIR_COUNT; ++direction_idx) {
        if (DIR_DR[direction_idx] == dr && DIR_DC[direction_idx] == dc) {
            return direction_idx;
        }
    }
    return -1;
}

/* Resets a move struct to its empty sentinel state. */
void
move_clear(NativeMove *move)
{
    memset(move, 0, sizeof(*move));
}

/* Reports whether a move struct currently holds a real move. */
int
move_has_value(const NativeMove *move)
{
    return move->count > 0;
}

/* Checks whether two move payloads describe the same move. */
int
move_equal(const NativeMove *left, const NativeMove *right)
{
    int marble_idx;
    if (left->count != right->count || left->dir_idx != right->dir_idx) {
        return 0;
    }
    for (marble_idx = 0; marble_idx < left->count; ++marble_idx) {
        if (left->marbles[marble_idx] != right->marbles[marble_idx]) {
            return 0;
        }
    }
    return 1;
}

/* Sorts marble indices into canonical ascending order for deduplication. */
void
canonicalize_indices(uint8_t *marbles, int count)
{
    if (count == 2) {
        if (marbles[0] > marbles[1]) {
            uint8_t tmp = marbles[0];
            marbles[0] = marbles[1];
            marbles[1] = tmp;
        }
        return;
    }
    if (count == 3) {
        if (marbles[0] > marbles[1]) {
            uint8_t tmp = marbles[0];
            marbles[0] = marbles[1];
            marbles[1] = tmp;
        }
        if (marbles[1] > marbles[2]) {
            uint8_t tmp = marbles[1];
            marbles[1] = marbles[2];
            marbles[2] = tmp;
        }
        if (marbles[0] > marbles[1]) {
            uint8_t tmp = marbles[0];
            marbles[0] = marbles[1];
            marbles[1] = tmp;
        }
    }
}

/* Orders a marble line from trailing to leading along a given movement direction. */
static void
sort_marbles_for_direction(const uint8_t *marbles, int count, uint8_t dir_idx, uint8_t *ordered)
{
    if (count <= 1) {
        ordered[0] = marbles[0];
        return;
    }

    if (count == 2) {
        int projection0 = (int) g_rows[marbles[0]] * DIR_DR[dir_idx] + (int) g_cols[marbles[0]] * DIR_DC[dir_idx];
        int projection1 = (int) g_rows[marbles[1]] * DIR_DR[dir_idx] + (int) g_cols[marbles[1]] * DIR_DC[dir_idx];
        if (projection0 <= projection1) {
            ordered[0] = marbles[0];
            ordered[1] = marbles[1];
        } else {
            ordered[0] = marbles[1];
            ordered[1] = marbles[0];
        }
        return;
    }

    {
        uint8_t first = marbles[0];
        uint8_t second = marbles[1];
        uint8_t third = marbles[2];
        int first_projection = (int) g_rows[first] * DIR_DR[dir_idx] + (int) g_cols[first] * DIR_DC[dir_idx];
        int second_projection = (int) g_rows[second] * DIR_DR[dir_idx] + (int) g_cols[second] * DIR_DC[dir_idx];
        int third_projection = (int) g_rows[third] * DIR_DR[dir_idx] + (int) g_cols[third] * DIR_DC[dir_idx];

        if (first_projection > second_projection) {
            int tmp_projection = first_projection;
            uint8_t tmp_index = first;
            first_projection = second_projection;
            first = second;
            second_projection = tmp_projection;
            second = tmp_index;
        }
        if (second_projection > third_projection) {
            int tmp_projection = second_projection;
            uint8_t tmp_index = second;
            second_projection = third_projection;
            second = third;
            third_projection = tmp_projection;
            third = tmp_index;
        }
        if (first_projection > second_projection) {
            uint8_t tmp_index = first;
            first = second;
            second = tmp_index;
        }

        ordered[0] = first;
        ordered[1] = second;
        ordered[2] = third;
    }
}

/* Builds cached move metadata used by move ordering and move application. */
void
build_move(const uint8_t *canonical_marbles, int count, uint8_t dir_idx, NativeMove *move)
{
    int marble_idx;
    int line_dir;

    move_clear(move);
    move->count = (uint8_t) count;
    move->dir_idx = dir_idx;
    for (marble_idx = 0; marble_idx < count; ++marble_idx) {
        move->marbles[marble_idx] = canonical_marbles[marble_idx];
    }

    if (count <= 1) {
        move->is_inline = 1;
        move->ordered[0] = canonical_marbles[0];
    } else {
        line_dir = dir_index_from_delta(
            (int) g_rows[canonical_marbles[1]] - (int) g_rows[canonical_marbles[0]],
            (int) g_cols[canonical_marbles[1]] - (int) g_cols[canonical_marbles[0]]
        );
        move->is_inline = (line_dir >= 0) && (dir_idx == (uint8_t) line_dir || dir_idx == OPPOSITE_DIR[line_dir]);
        sort_marbles_for_direction(canonical_marbles, count, dir_idx, move->ordered);
    }

    move->leading = move->ordered[count - 1];
    move->trailing = move->ordered[0];
    if (move->is_inline) {
        move->order_pos1 = move->trailing;
        move->order_inline_flag = 1;
        move->order_pos2 = g_neighbors[move->leading][dir_idx];
        move->order_dir_rank = 0;
    } else {
        move->order_pos1 = canonical_marbles[0];
        move->order_inline_flag = 0;
        move->order_pos2 = canonical_marbles[count - 1];
        move->order_dir_rank = DIR_NAME_RANK[dir_idx];
    }
}

/* Compares the stable ordering-key suffix used for deterministic tie-breaking. */
int
compare_ordering_key_tail(const NativeMove *left, const NativeMove *right)
{
    if (left->order_pos1 != right->order_pos1) {
        return left->order_pos1 < right->order_pos1 ? -1 : 1;
    }
    if (left->order_inline_flag != right->order_inline_flag) {
        return left->order_inline_flag < right->order_inline_flag ? -1 : 1;
    }
    if (left->order_pos2 != right->order_pos2) {
        return left->order_pos2 < right->order_pos2 ? -1 : 1;
    }
    if (left->order_dir_rank != right->order_dir_rank) {
        return left->order_dir_rank < right->order_dir_rank ? -1 : 1;
    }
    return 0;
}

/* Compares full move ordering keys, including group size, for root tie breaks. */
static int
compare_ordering_key_full(const NativeMove *left, const NativeMove *right)
{
    if (left->count != right->count) {
        return left->count < right->count ? -1 : 1;
    }
    return compare_ordering_key_tail(left, right);
}

/* Chooses the better move when scores tie and lexicographic ordering is enabled. */
int
prefer_by_tie_break(int tie_break_lexicographic, const NativeMove *candidate, const NativeMove *incumbent)
{
    if (!move_has_value(incumbent)) {
        return 1;
    }
    if (!tie_break_lexicographic) {
        return 0;
    }
    return compare_ordering_key_full(candidate, incumbent) < 0;
}

/* Initializes a native board from compact cell data and capture counts. */
int
board_init(BoardState *board, const uint8_t *cells, int black_score, int white_score)
{
    int cell_idx;
    memset(board, 0, sizeof(*board));
    board->scores[BLACK] = black_score;
    board->scores[WHITE] = white_score;

    for (cell_idx = 0; cell_idx < CELL_COUNT; ++cell_idx) {
        uint8_t cell = cells[cell_idx];
        if (cell > WHITE) {
            return 0;
        }
        if (cell != EMPTY) {
            board->bits[cell] |= bit_for((uint8_t) cell_idx);
            board->zhash ^= g_zobrist[cell_idx][cell];
            board->feature_totals[cell] += g_cell_features[cell_idx];
            board->counts[cell] += 1;
        }
    }
    board_update_winner(board, BLACK);
    board_update_winner(board, WHITE);
    return 1;
}

/* Materialize the flat board only at an API boundary or for debug assertions. */
void
board_cells(const BoardState *board, uint8_t *cells)
{
    uint8_t cell;
    for (cell = 0; cell < CELL_COUNT; ++cell) {
        cells[cell] = has_marble(board, BLACK, cell) ? BLACK :
            has_marble(board, WHITE, cell) ? WHITE : EMPTY;
    }
}
