/* Shared constants, structs, and native function declarations for the Abalone extension. */
#ifndef ABALONE_NATIVE_COMMON_H
#define ABALONE_NATIVE_COMMON_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
#ifndef ABALONE_SINGLE_THREADED
#define ABALONE_SINGLE_THREADED 1
#endif
#endif

#ifndef ABALONE_TT_MAX_ENTRIES
#if defined(__EMSCRIPTEN__) && defined(ABALONE_SINGLE_THREADED)
#define ABALONE_TT_MAX_ENTRIES (1U << 19) /* 524,288 entries (~16 MB) */
#elif defined(__EMSCRIPTEN__)
#define ABALONE_TT_MAX_ENTRIES (1U << 20) /* 1,048,576 entries (~32 MB) */
#else
#define ABALONE_TT_MAX_ENTRIES (1U << 21) /* 2,097,152 entries (~64 MB) */
#endif
#endif
#define TT_CAPPED_PROBE_WINDOW 8U

#ifdef _MSC_VER
#define HOT_INLINE __forceinline
#else
#define HOT_INLINE inline
#endif

#define CELL_COUNT 61
#define DIR_COUNT 6
#define FEATURE_COUNT 9
#define MAX_MOVES 256
#define INVALID_INDEX 255
#define TERMINAL_SCORE 1000000000.0
#define MOVE_CATALOG_CAPACITY (1 + CELL_COUNT * (DIR_COUNT * 3 + 3 * 2 * 4))
#define FEATURE_EDGE_SHIFT 9
#define FEATURE_CENTER_SHIFT 17

#define EMPTY 0
#define BLACK 1
#define WHITE 2

#define EXACT 0
#define LOWERBOUND 1
#define UPPERBOUND 2

#define TT_MODE_FULL 0
#define TT_MODE_QUIESCENCE 1

extern const int8_t DIR_DR[DIR_COUNT];
extern const int8_t DIR_DC[DIR_COUNT];
extern const uint8_t OPPOSITE_DIR[DIR_COUNT];
extern const uint8_t REFERENCE_DIRS[DIR_COUNT];
extern const uint8_t POSITIVE_DIRS[3];
extern const uint8_t DIR_NAME_RANK[DIR_COUNT];

extern int8_t g_pos_index[9][10];
extern uint8_t g_rows[CELL_COUNT];
extern uint8_t g_cols[CELL_COUNT];
extern uint8_t g_neighbors[CELL_COUNT][DIR_COUNT];
extern uint8_t g_bit_index[CELL_COUNT];
extern uint64_t g_adj_masks[CELL_COUNT];
extern uint8_t g_edge_risk[CELL_COUNT];
extern uint8_t g_edge_pressure[CELL_COUNT];
#define LMR_DEPTHS 32
#define LMR_MOVES 64
extern int8_t g_lmr_reductions[LMR_DEPTHS][LMR_MOVES];
extern int8_t g_deep_lmr_reductions[LMR_DEPTHS][LMR_MOVES];
extern uint64_t g_zobrist[CELL_COUNT][3];
extern uint64_t g_side_zobrist[3];
#define BUDGET_HASH_SIZE 512
extern uint64_t g_budget_hash[BUDGET_HASH_SIZE];
extern uint32_t g_cell_features[CELL_COUNT];

typedef struct {
    uint64_t bits[3];
    uint32_t feature_totals[3];
    int scores[3];
    uint64_t zhash;
    uint8_t counts[3];
    uint8_t winners;
} BoardState;

typedef struct {
    uint8_t count;
    uint8_t dir_idx;
    uint8_t is_inline;
    uint8_t marbles[3];
    uint8_t ordered[3];
    uint8_t leading;
    uint8_t trailing;
    uint8_t order_pos1;
    uint8_t order_inline_flag;
    uint8_t order_pos2;
    uint8_t order_dir_rank;
    uint16_t id;
} NativeMove;

#if defined(__EMSCRIPTEN__) && defined(ABALONE_SINGLE_THREADED)
/* The background worker can be cancelled between any two iterations. */
void wasm_publish_iteration(const NativeMove *move, double score, uint64_t nodes, int depth);
#endif

typedef struct {
    NativeMove move;
    uint64_t sources;
    uint64_t destinations;
    uint64_t hash_delta[2]; /* indexed by player - 1 to fit an effect in a cache line */
    uint32_t feature_delta;
    uint8_t front;
} MoveEffect;

/* The low 12 bits carry the catalog ID. Above them are 2 length bits,
 * two 6-bit board positions, one inline flag and 3 direction bits. */
#define MOVE_ID_BITS 12
#define MOVE_KEY_BITS (MOVE_ID_BITS + 18)
#define MOVE_ID_MASK ((1U << MOVE_ID_BITS) - 1U)
#if MOVE_CATALOG_CAPACITY > (1U << MOVE_ID_BITS) || CELL_COUNT > 64
#error Move ordering key needs more bits
#endif
/* The template adds a biased center rank and the bit index at the front
 * of the group. Search replaces that index with the actual priority. */
#define ORDER_RANK_BITS 13
#define ORDER_PRIORITY_SHIFT (MOVE_KEY_BITS + ORDER_RANK_BITS)
#define ORDER_RANK_MASK ((1ULL << ORDER_PRIORITY_SHIFT) - 1ULL)
#define ORDER_TAIL_MASK ((1ULL << MOVE_KEY_BITS) - 1ULL)
extern uint64_t g_order_template[MOVE_CATALOG_CAPACITY];
extern MoveEffect g_move_catalog[MOVE_CATALOG_CAPACITY];
/* The innermost index is the set bit of a legal group start. */
extern uint16_t g_inline_ids[DIR_COUNT][3][CELL_COUNT];
extern uint16_t g_broadside_ids[3][DIR_COUNT][2][CELL_COUNT];

typedef struct {
    NativeMove move;
    double score;
    int depth;
} RootCandidate;

typedef struct {
    uint64_t key;
    double value;
    int depth;
    uint16_t move_id;
    uint8_t flag;
    uint8_t used;
} TTEntry;

typedef struct {
    TTEntry *entries;
    size_t capacity;
    size_t size;
    size_t limit; /* power of two, at most ABALONE_TT_MAX_ENTRIES */
} TTTable;

/* One heap-allocated slice per active ply, including quiescence. */
typedef struct {
    uint64_t keys[MAX_MOVES];
    int count;
    int next;
} MoveOrder;

typedef struct EvalCache EvalCache;

/* Selective-search knobs. Defaults reproduce the tuned fixed rules; tools may change them
 * between searches to test deeper pruning without a rebuild. */
typedef struct {
    double lmr_divisor;      /* reduction = 0.5 + ln(depth) ln(moves) / divisor */
    int lmr_min_moves;       /* moves searched before late ones are reduced */
    int lmr_null_window;     /* extra plies of reduction inside null-window probes */
    int null_base;           /* R = null_base + depth / null_divisor; null_divisor 0 keeps 2 or 3 */
    int null_divisor;
    int rfp_depth;
    double rfp_margin;       /* marble weights per ply */
    int futility_depth;
    double futility_margin;
    int lmp_depth;
    double lmp_base;         /* late quiet moves kept: base + scale * depth^2; scale 0 keeps 12/20/32 */
    double lmp_scale;
    int iir_depth;           /* without a table move, search one ply shallower from this depth; 0 off */
} SearchParams;
#define SEARCH_PARAM_COUNT 13
extern SearchParams g_search_params;
extern const SearchParams g_deep_params;
void set_search_params(const SearchParams *params);

/* A node this thread is still searching, kept so moves below it can tell when it is settled. */
typedef struct {
    uint64_t key;
    double alpha;
    double beta;
    int depth;
} PathNode;
#define PATH_PLIES 64

typedef struct {
    double weights[FEATURE_COUNT];
    int tie_break_lexicographic;
    double deadline_at;
    TTTable tt;
    EvalCache *eval_cache;
    MoveOrder *move_scratch;
    unsigned int deadline_polls;
    int fast_pruning;
    int16_t history[3][MOVE_CATALOG_CAPACITY];
    const TTTable *tt_seed;
    const volatile int32_t *stop_signal;
    unsigned int features;
    int null_active;
    int probcut_active;
    int next_ply;               /* distance from the root of the node searched next */
    double score_step;          /* network scores are rounded to this; 0 keeps them exact */
    struct LazyShare *share;    /* progress of the threads searching this root with us */
    int root_depth;
    PathNode path[PATH_PLIES];
    unsigned int settled_polls;
    int settled_ply;            /* where another thread's result ends our work, and that result */
    double settled_value;
    uint8_t settled_flag;
    NativeMove killer_moves[64];
    int quiescence_table_depth; /* shallower push searches skip the table */
    struct SharedTT *shared_tt; /* replaces tt and tt_seed when set */
    SearchParams params;
    const int8_t (*reductions)[LMR_MOVES];
    TTEntry probe;              /* private copy of the last shared-table hit */
} SearchContext;

typedef struct {
    NativeMove move;
    double score;
    uint64_t nodes;
    int completed_depth;
    int timed_out;
    int avoidance_applied;
    RootCandidate root_candidates[MAX_MOVES];
    int root_candidate_count;
} SearchResultNative;

void init_tables(void);
double monotonic_seconds(void);
int dir_index_from_delta(int dr, int dc);
void move_clear(NativeMove *move);
int move_has_value(const NativeMove *move);
int move_equal(const NativeMove *left, const NativeMove *right);
void canonicalize_indices(uint8_t *marbles, int count);
void build_move(const uint8_t *canonical_marbles, int count, uint8_t dir_idx, NativeMove *move);
int compare_ordering_key_tail(const NativeMove *left, const NativeMove *right);
int prefer_by_tie_break(
    int tie_break_lexicographic,
    const NativeMove *candidate,
    const NativeMove *incumbent
);
int board_init(BoardState *board, const uint8_t *cells, int black_score, int white_score);
void board_cells(const BoardState *board, uint8_t *cells);
int generate_legal_moves_native(const BoardState *board, int player, NativeMove *moves);
/* These generators emit compact catalog keys in bitboard order. */
int generate_push_moves_native(const BoardState *board, int player, uint64_t *moves);
int generate_search_moves_native(const BoardState *board, int player, uint64_t *moves);
double evaluate_weighted_native(const BoardState *board, int player, const double *weights);
/* own_move: whether the evaluating player is also the side to move. */
double evaluate_cached(const BoardState *board, int player, SearchContext *ctx, int own_move);

/* A network over the cells from the evaluating side's view. Its scaled integer output replaces
 * the weighted evaluation, so native and Wasm agree. The two sides to move share the hidden
 * layer and use separate output weights. The kernels need a multiple of 256 units. Load or clear only
 * between searches. */
#define NNUE_HIDDEN 512
#define NNUE_CLIP 127
int nnue_load(const uint8_t *data, size_t size);
void nnue_clear(void);
int nnue_load_default(void);
int nnue_ready(void);
int nnue_matches(const double *weights);
uint64_t nnue_fingerprint(const double *weights);
double nnue_evaluate(const BoardState *board, int player, int own_move);
int is_catalog_move_legal(const BoardState *board, int player, const NativeMove *move);
void order_moves(
    const BoardState *board,
    int player,
    NativeMove *moves,
    int count,
    const NativeMove *tt_move,
    const NativeMove *killer_move,
    const int16_t *history
);
void move_order_init(MoveOrder *order, const BoardState *board, int player, int count,
                     const NativeMove *tt_move, const NativeMove *killer_move, const int16_t *history);
void push_order_init(MoveOrder *order, int count, uint16_t hint);
const NativeMove *move_order_next(MoveOrder *order);
void apply_move_native(BoardState *board, const NativeMove *move, int player);
/* Optional outputs include up to two original opponent cells, nearest first. */
void apply_move_with_info_native(
    BoardState *board, const NativeMove *move, int player,
    uint8_t *pushed_cells, int *pushed_count, int *pushoff
);
int find_immediate_terminal_win_native(
    const BoardState *board, int player, int tie_break_lexicographic,
    int root_candidate_limit, SearchResultNative *out_result
);
int search_weighted_native(
    const BoardState *board,
    int player,
    const double *weights,
    int requested_depth,
    int max_quiescence_depth,
    int has_deadline,
    int time_budget_ms,
    int has_remaining_game_moves,
    int remaining_game_moves,
    int tie_break_lexicographic,
    const NativeMove *avoid_move,
    int root_candidate_limit,
    SearchResultNative *out_result
);
int search_weighted_native_serial_for_testing(
    const BoardState *board,
    int player,
    const double *weights,
    int requested_depth,
    int max_quiescence_depth,
    int has_deadline,
    int time_budget_ms,
    int has_remaining_game_moves,
    int remaining_game_moves,
    int tie_break_lexicographic,
    const NativeMove *avoid_move,
    int root_candidate_limit,
    SearchResultNative *out_result
);
int debug_resolve_root_worker_count(int legal_count, unsigned int cpu_count);
/* Zero restores environment and hardware-based worker selection. */
void set_native_root_threads_override(int count);
/* Nonzero ends the running search as if its time were up. Another thread can set it. */
extern volatile int32_t g_cancel_search;

/* Selective search features, used only by the fast search paths. */
#define SEARCH_NULL_MOVE 1U
#define SEARCH_LMR 2U
#define SEARCH_RFP 4U
#define SEARCH_FUTILITY 8U
#define SEARCH_LMP 16U
#define SEARCH_LMR_LOG 32U
/* Lazy SMP: helpers share one table and race the main thread. Timed searches only, unless
 * SEARCH_LAZY_ALWAYS also asks for it on fixed-depth searches, for measurement. */
#define SEARCH_LAZY_SMP 64U
#define SEARCH_LAZY_ALWAYS 128U
/* Lazy SMP helpers spread over depths and hand finished depths to the main thread. */
#define SEARCH_LAZY_SHARE 1024U
/* Use the deeper selective profile only when a clock and a high cap are
 * requested. Fixed-depth comparisons keep their original pruning settings. */
#define SEARCH_DEEP_TIMED 2048U
#define DEEP_TIMED_MIN_DEPTH 20
/* Steps per marble for network scores in deep timed searches. Differences below a sixty-fourth
 * of a marble are noise, but every one of them makes a stored bound useless to a later search. */
#define DEEP_SCORE_STEPS 64.0
/* Scores positions with the loaded network instead of the weighted evaluation, in searches
 * whose weights match the ones stored with it. */
#define SEARCH_NNUE 4096U
/* Deep timed searches start from the table entries of the same player's earlier searches. */
#define SEARCH_KEEP_TABLE 8192U
/* Null move and LMR won about +190 Elo over the plain search at equal time. The frontier
 * pruning and log LMR set added about +70 more over 120 games and reaches about a ply deeper.
 * Lazy SMP beat root splitting by about +60 over 180 timed games at four and nine threads.
 * Handing finished helper depths to the main thread reached depth 18 1.3x sooner on 20 threads
 * and scored +26 [-12, +65] over 240 games at nine threads. */
#define SEARCH_DEFAULT_FEATURES \
    (SEARCH_NULL_MOVE | SEARCH_LMR | SEARCH_RFP | SEARCH_FUTILITY | SEARCH_LMP | SEARCH_LMR_LOG | \
     SEARCH_LAZY_SMP | SEARCH_LAZY_SHARE | SEARCH_DEEP_TIMED | SEARCH_NNUE | SEARCH_KEEP_TABLE)
void set_search_features(unsigned int features);
unsigned int get_search_features(void);

#if defined(_MSC_VER) && defined(_M_X64)
extern int g_has_popcnt;
#endif

static inline int
popcount_bits(uint64_t bits)
{
#if defined(_MSC_VER) && defined(_M_X64)
    if (g_has_popcnt) {
        return (int) __popcnt64(bits);
    }
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(bits);
#endif
    bits -= (bits >> 1) & 0x5555555555555555ULL;
    bits = (bits & 0x3333333333333333ULL) + ((bits >> 2) & 0x3333333333333333ULL);
    bits = (bits + (bits >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (int) ((bits * 0x0101010101010101ULL) >> 56);
}

/* Hash the remaining move budget independently of the piece placement. */
static inline uint64_t
mix_hash64(uint64_t value)
{
    value ^= value >> 33;
    value *= 0xff51afd7ed558ccdULL;
    value ^= value >> 33;
    value *= 0xc4ceb9fe1a85ec53ULL;
    value ^= value >> 33;
    return value;
}

/* Returns the bit mask for a single board index. */
static inline uint64_t
bit_for(uint8_t idx)
{
    return 1ULL << g_bit_index[idx];
}

/* Cells whose neighbor exists in each direction, split by whether the neighbor's bit index
 * is higher or lower. Constants let the compiler fold shifts in unrolled direction loops;
 * init_tables checks them against the geometry it builds. */
static const uint64_t SHIFT_SOURCES[DIR_COUNT][2] = {
    {0x0FEFBF7EFBFBDFEFULL, 0x0000000000000000ULL},
    {0x0000000000000000ULL, 0x1FDF7EFDF7F7BFDEULL},
    {0x00007FFDFFF7FFC0ULL, 0x1FFF000000000000ULL},
    {0x0000000000001FFFULL, 0x0FFFBFFEFFF80000ULL},
    {0x00007F7FFBFFDFE0ULL, 0x1FEF800000000000ULL},
    {0x0000000000003FDFULL, 0x1FDFFEFFF7F80000ULL},
};
static const uint8_t SHIFT_DISTANCE[DIR_COUNT] = {1, 60, 13, 48, 14, 47};

/* Rotate the low 61 bits, then discard wraparound using the reverse direction's
 * valid sources. Adjacent direction indices (0/1, 2/3, 4/5) are opposites. */
static inline uint64_t
shift_bits(uint64_t bits, uint8_t dir)
{
    unsigned int distance = SHIFT_DISTANCE[dir];
    uint64_t destinations = SHIFT_SOURCES[dir ^ 1][0] | SHIFT_SOURCES[dir ^ 1][1];
    if (dir == 0) {
        return (bits << 1) & destinations;
    }
    if (dir == 1) {
        return (bits >> 1) & destinations;
    }
    return ((bits << distance) | (bits >> (CELL_COUNT - distance))) & destinations;
}

/* Returns the index of the lowest set bit in a nonzero bitboard. */
static inline unsigned int
first_set_bit(uint64_t bits)
{
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long index;
    _BitScanForward64(&index, bits);
    return (unsigned int) index;
#elif defined(__GNUC__) || defined(__clang__)
    return (unsigned int) __builtin_ctzll(bits);
#else
    unsigned int index = 0;
    while ((bits & 1) == 0) {
        ++index;
        bits >>= 1;
    }
    return index;
#endif
}

static inline int
has_marble(const BoardState *board, int player, uint8_t cell)
{
    return (board->bits[player] & bit_for(cell)) != 0;
}

/* Updates the winner mask from capture counts and the surviving opponent count. */
static inline void
board_update_winner(BoardState *board, int player)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    if (board->scores[player] >= 6 || board->counts[opponent] <= 8) {
        board->winners |= (uint8_t) (1U << player);
    }
}

/* Reports whether either player has already reached the capture win condition. */
static inline int
board_terminal(const BoardState *board)
{
    return board->scores[BLACK] >= 6 || board->scores[WHITE] >= 6;
}

#endif
