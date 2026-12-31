/* Computes the native evaluation in the original feature order. */
#include "common.h"
#include "network.h"
#include <assert.h>

typedef struct {
    uint64_t pair_targets[3];
    uint64_t triple_targets[3];
    /* A full board has 156 adjacent pairs and fewer triples. */
    uint8_t pairs;
    uint8_t triples;
    uint8_t largest_cluster;
    uint8_t stable;
} ColorProfile;

#define PROFILE_CACHE_BITS 11
#define PROFILE_CACHE_SIZE (1U << PROFILE_CACHE_BITS)
#define SCORE_CACHE_SIZE 8192

typedef struct {
    uint64_t friendly;
    ColorProfile profile;
} ProfileEntry;

typedef struct {
    uint64_t key;
    double score;
} ScoreEntry;

/* One running sum per worker, from the fixed root player's perspective.
 * Successive evaluations can be siblings or on entirely different branches:
 * the two masks record exactly which input rows the sum currently contains. */
typedef struct {
    uint64_t bits[2];
    int16_t sum[NNUE_HIDDEN];
} NnueAccumulator;

struct EvalCache {
    ProfileEntry profiles[2][PROFILE_CACHE_SIZE];
    ScoreEntry scores[SCORE_CACHE_SIZE];
    NnueAccumulator network[2]; /* the last position evaluated with each side to move */
};

static double nnue_update(NnueAccumulator acc[2], uint64_t own, uint64_t enemy, int own_move);

/* Visit each connected marble once. The frontier and unvisited set are
 * disjoint, so we can stop when no remaining component can beat the largest. */
static int
largest_component(uint64_t friendly)
{
    int largest = 0;
    while (friendly != 0) {
        uint64_t frontier = friendly & (0ULL - friendly);
        int size = 0;
        friendly ^= frontier;
        do {
            uint64_t neighbors = g_adj_masks[first_set_bit(frontier)] & friendly;
            frontier = (frontier & (frontier - 1)) | neighbors;
            friendly ^= neighbors;
            ++size;
        } while (frontier != 0);
        if (size > largest) {
            largest = size;
        }
        if (popcount_bits(friendly) <= largest) {
            break;
        }
    }
    return largest;
}

/* A three-input carry-save adder counts contacts in six directions in parallel. */
static inline void
count_directions(uint64_t planes[3], const uint64_t targets[DIR_COUNT])
{
    uint64_t a = targets[0] ^ targets[1];
    uint64_t b = targets[3] ^ targets[4];
    uint64_t low_a = a ^ targets[2];
    uint64_t low_b = b ^ targets[5];
    uint64_t high_a = (targets[0] & targets[1]) | (a & targets[2]);
    uint64_t high_b = (targets[3] & targets[4]) | (b & targets[5]);
    uint64_t carry = low_a & low_b;
    planes[0] = low_a ^ low_b;
    planes[1] = high_a ^ high_b ^ carry;
    planes[2] = (high_a & high_b) | ((high_a ^ high_b) & carry);
}

typedef struct {
    uint64_t pairs[DIR_COUNT];
    uint64_t triples[DIR_COUNT];
    uint64_t seen;
    uint64_t stable;
    int pair_count;
    int triple_count;
} Contacts;

static HOT_INLINE void
collect_axis(Contacts *c, uint64_t friendly, uint8_t forward)
{
    uint8_t back = forward + 1;
    uint64_t end = shift_bits(friendly, forward) & friendly;
    uint64_t start = shift_bits(friendly, back) & friendly;
    /* A marble with support on both sides is the center of exactly one
     * triple on this axis, including overlapping triples in longer lines. */
    uint64_t middle = start & end;
    uint64_t both = start | end;
    c->pair_count += popcount_bits(end);
    c->triple_count += popcount_bits(middle);
    c->stable |= (c->seen & both) | middle;
    c->seen |= both;
    c->pairs[forward] = shift_bits(end, forward);
    c->pairs[back] = shift_bits(start, back);
    c->triples[forward] = shift_bits(c->pairs[forward] & friendly, forward);
    c->triples[back] = shift_bits(c->pairs[back] & friendly, back);
}

static void
compute_profile(uint64_t friendly, ColorProfile *profile)
{
    Contacts c;
    c.seen = c.stable = 0;
    c.pair_count = c.triple_count = 0;
    collect_axis(&c, friendly, 0);
    collect_axis(&c, friendly, 2);
    collect_axis(&c, friendly, 4);

    count_directions(profile->pair_targets, c.pairs);
    count_directions(profile->triple_targets, c.triples);
    profile->pairs = (uint8_t) c.pair_count;
    profile->triples = (uint8_t) c.triple_count;
    /* Isolated marbles can only win if there are no adjacent pairs. */
    profile->largest_cluster = c.seen ? (uint8_t) largest_component(c.seen) : (friendly != 0);
    profile->stable = (uint8_t) popcount_bits(c.stable);
}

static int
count_targets(const uint64_t planes[3], uint64_t opposing)
{
    return popcount_bits(planes[0] & opposing) +
        2 * popcount_bits(planes[1] & opposing) +
        4 * popcount_bits(planes[2] & opposing);
}

static int
push_pressure(const ColorProfile *profile, uint64_t opposing)
{
    return 2 * count_targets(profile->pair_targets, opposing) +
        3 * count_targets(profile->triple_targets, opposing);
}

static double
score_profiles(
    const BoardState *board,
    int player,
    int opponent,
    const double *weights,
    const ColorProfile *friendly,
    const ColorProfile *enemy
)
{
    uint32_t player_features = board->feature_totals[player];
    uint32_t opponent_features = board->feature_totals[opponent];
    int pair_difference = friendly->pairs - enemy->pairs;
    int cohesion = 2 * pair_difference;
    double total = 0.0;
    total += weights[0] * (board->counts[player] - board->counts[opponent]);
    total += weights[1] * ((int) (opponent_features >> FEATURE_CENTER_SHIFT) -
                           (int) (player_features >> FEATURE_CENTER_SHIFT));
    total += weights[2] * cohesion;
    total += weights[3] * (friendly->largest_cluster - enemy->largest_cluster);
    total += weights[4] * ((int) ((opponent_features >> FEATURE_EDGE_SHIFT) & 255) -
                           (int) ((player_features >> FEATURE_EDGE_SHIFT) & 255));
    total += weights[5] * (2 * pair_difference + 6 * (friendly->triples - enemy->triples));
    total += weights[6] * (push_pressure(friendly, board->bits[opponent]) -
                           push_pressure(enemy, board->bits[player]));
    total += weights[7] * ((int) (player_features & 511) - (int) (opponent_features & 511) - cohesion);
    total += weights[8] * (friendly->stable - enemy->stable);
    return total;
}

double
evaluate_weighted_native(const BoardState *board, int player, const double *weights)
{
    int opponent = player == BLACK ? WHITE : BLACK;
    ColorProfile friendly, enemy;
    /* Match a search with this player to move: a paired network replaces the weighted sum. */
    if ((get_search_features() & SEARCH_NNUE) && nnue_matches(weights)) {
        return nnue_evaluate(board, player, 1);
    }
    compute_profile(board->bits[player], &friendly);
    compute_profile(board->bits[opponent], &enemy);
    return score_profiles(board, player, opponent, weights, &friendly, &enemy);
}

static const ColorProfile *
cached_profile(EvalCache *cache, int side, uint64_t friendly)
{
    unsigned int index = (unsigned int) ((friendly * 0x9E3779B97F4A7C15ULL) >> (64 - PROFILE_CACHE_BITS));
    ProfileEntry *entry = &cache->profiles[side][index];
    if (entry->friendly != friendly) {
        entry->friendly = friendly;
        compute_profile(friendly, &entry->profile);
    }
    return &entry->profile;
}

/* A context keeps a fixed root side and weight vector throughout the search. */
double
evaluate_cached(const BoardState *board, int player, SearchContext *ctx, int own_move)
{
    uint64_t key = board->zhash;
    int opponent = player == BLACK ? WHITE : BLACK;
    const ColorProfile *friendly;
    const ColorProfile *enemy;
    ScoreEntry *entry = NULL;
    double score;
    if (ctx->eval_cache == NULL) {
        ctx->eval_cache = (EvalCache *) calloc(1, sizeof(EvalCache));
    }
    if (ctx->features & SEARCH_NNUE) {
        double value = ctx->eval_cache == NULL ? nnue_evaluate(board, player, own_move)
            : nnue_update(ctx->eval_cache->network, board->bits[player], board->bits[opponent], own_move);
        return ctx->score_step > 0.0 ? floor(value / ctx->score_step + 0.5) * ctx->score_step : value;
    }
    if (key != 0 && ctx->eval_cache != NULL) {
        entry = &ctx->eval_cache->scores[(key ^ (key >> 32)) & (SCORE_CACHE_SIZE - 1)];
        if (entry->key == key) {
            return entry->score;
        }
    }

    if (ctx->eval_cache == NULL) {
        return evaluate_weighted_native(board, player, ctx->weights);
    }
    friendly = cached_profile(ctx->eval_cache, 0, board->bits[player]);
    enemy = cached_profile(ctx->eval_cache, 1, board->bits[opponent]);
    score = score_profiles(board, player, opponent, ctx->weights, friendly, enemy);
    if (entry != NULL) {
        entry->key = key;
        entry->score = score;
    }
    return score;
}

typedef int32_t (*NnueKernel)(const NnueAccumulator *, NnueAccumulator *, uint64_t, uint64_t, int);
static NnueKernel select_kernel(void);

/* Weights are stored by bit index so the set bits of each bitboard address them directly. */
typedef struct {
    int16_t input[2][64][NNUE_HIDDEN];
    int16_t bias[NNUE_HIDDEN];
    int16_t output[2][NNUE_HIDDEN]; /* [evaluating side to move] */
    int32_t output_bias[2];
    double scale;
    double weights[FEATURE_COUNT]; /* searches with exactly these weights use the network */
    uint64_t fingerprint;          /* FNV-1a of the loaded blob */
    NnueKernel kernel;
    int ready;
} NnueNet;

#ifdef _MSC_VER
__declspec(align(64))
#else
_Alignas(64)
#endif
static NnueNet g_nnue;

static uint32_t
read_u32(const uint8_t *p)
{
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

#define NNUE_HEADER_SIZE (20 + 8 * FEATURE_COUNT)

static double
read_f64(const uint8_t *p)
{
    uint64_t bits = 0;
    double value;
    int byte;
    for (byte = 7; byte >= 0; --byte) {
        bits = (bits << 8) | p[byte];
    }
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int16_t
read_i16(const uint8_t *p)
{
    return (int16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
}

/* Layout, little-endian: "ABNN", version 3, hidden count, float64 scale, the nine float64
 * evaluation weights of the preset that uses it, then int16 input weights
 * [own, opposing][cell in board order][hidden], int16 biases, int16 output weights and int32
 * output biases. Both outputs store the evaluating side to move first. */
int
nnue_load(const uint8_t *data, size_t size)
{
    size_t hidden;
    size_t expected;
    const uint8_t *p;
    int side;
    int cell;
    size_t unit;
    int byte;

    nnue_clear();
    if (data == NULL || size < NNUE_HEADER_SIZE || memcmp(data, "ABNN", 4) != 0 || read_u32(data + 4) != 3U) {
        return 0;
    }
    hidden = read_u32(data + 8);
    if (hidden == 0 || hidden > NNUE_HIDDEN) {
        return 0;
    }
    expected = NNUE_HEADER_SIZE + 2 * (2 * CELL_COUNT * hidden + 3 * hidden) + 8;
    if (size != expected) {
        return 0;
    }
    g_nnue.scale = read_f64(data + 12);
    if (!(g_nnue.scale > 0.0) || !isfinite(g_nnue.scale)) {
        return 0;
    }
    for (byte = 0; byte < FEATURE_COUNT; ++byte) {
        g_nnue.weights[byte] = read_f64(data + 20 + 8 * byte);
    }
    p = data + NNUE_HEADER_SIZE;
    for (side = 0; side < 2; ++side) {
        for (cell = 0; cell < CELL_COUNT; ++cell) {
            int16_t *row = g_nnue.input[side][g_bit_index[cell]];
            for (unit = 0; unit < hidden; ++unit, p += 2) {
                row[unit] = read_i16(p);
            }
        }
    }
    for (unit = 0; unit < hidden; ++unit, p += 2) {
        g_nnue.bias[unit] = read_i16(p);
    }
    for (side = 1; side >= 0; --side) {
        int64_t reach = 0;
        for (unit = 0; unit < hidden; ++unit, p += 2) {
            g_nnue.output[side][unit] = read_i16(p);
            reach += abs(g_nnue.output[side][unit]);
        }
        g_nnue.output_bias[side] = (int32_t) read_u32(data + size - 4 * (size_t) (side + 1));
        /* The kernels sum 32-bit products, so no board may be able to overflow them. */
        if (reach * NNUE_CLIP * NNUE_CLIP + llabs((long long) g_nnue.output_bias[side]) > INT32_MAX) {
            nnue_clear();
            return 0;
        }
    }
    g_nnue.fingerprint = 1469598103934665603ULL;
    for (p = data; p < data + size; ++p) {
        g_nnue.fingerprint = (g_nnue.fingerprint ^ *p) * 1099511628211ULL;
    }
    g_nnue.kernel = select_kernel();
    g_nnue.ready = 1;
    return 1;
}

void
nnue_clear(void)
{
    memset(&g_nnue, 0, sizeof(g_nnue));
}

/* Loads the network compiled into the engine, if there is one. */
int
nnue_load_default(void)
{
    if (NNUE_DEFAULT_NETWORK_SIZE == 0) {
        nnue_clear();
        return 0;
    }
    return nnue_load(NNUE_DEFAULT_NETWORK, (size_t) NNUE_DEFAULT_NETWORK_SIZE);
}

int
nnue_ready(void)
{
    return g_nnue.ready;
}

/* Identifies the network a search with these weights uses under the current features, or 0. */
uint64_t
nnue_fingerprint(const double *weights)
{
    return (get_search_features() & SEARCH_NNUE) && nnue_matches(weights) ? g_nnue.fingerprint : 0;
}

/* The network belongs to one preset, so only searches with exactly its weights use it.
 * Other presets keep their weighted evaluation. */
int
nnue_matches(const double *weights)
{
    int index;
    if (!g_nnue.ready) {
        return 0;
    }
    for (index = 0; index < FEATURE_COUNT; ++index) {
        if (weights[index] != g_nnue.weights[index]) {
            return 0;
        }
    }
    return 1;
}

/* The only state carried across evaluations is the unclipped input sum.
 * Integer additions and subtractions are modulo 2^16, just like the original
 * full sum. Clip only the temporary value used for the dot product. */
#if (!defined(_M_X64) && !defined(__SSE2__)) || !defined(NDEBUG)
static int32_t
nnue_scalar(const NnueAccumulator *from, NnueAccumulator *to, uint64_t own, uint64_t enemy, int own_move)
{
    int32_t total = g_nnue.output_bias[own_move];
    int unit, side;
    if (from != to) {
        memcpy(to->sum, from->sum, sizeof(to->sum));
    }
    for (side = 0; side < 2; ++side) {
        uint64_t bits = side == 0 ? own : enemy;
        uint64_t removed = from->bits[side] & ~bits;
        uint64_t added = bits & ~from->bits[side];
        to->bits[side] = bits;
        while (removed) {
            const int16_t *row = g_nnue.input[side][first_set_bit(removed)];
            for (unit = 0; unit < NNUE_HIDDEN; ++unit) {
                to->sum[unit] = (int16_t) (to->sum[unit] - row[unit]);
            }
            removed &= removed - 1;
        }
        while (added) {
            const int16_t *row = g_nnue.input[side][first_set_bit(added)];
            for (unit = 0; unit < NNUE_HIDDEN; ++unit) {
                to->sum[unit] = (int16_t) (to->sum[unit] + row[unit]);
            }
            added &= added - 1;
        }
    }
    for (unit = 0; unit < NNUE_HIDDEN; ++unit) {
        int value = (int16_t) (to->sum[unit] + g_nnue.bias[unit]);
        value = value < 0 ? 0 : value > NNUE_CLIP ? NNUE_CLIP : value;
        total += value * value * g_nnue.output[own_move][unit];
    }
    return total;
}
#endif

/* Use function-local targets: the rest of the binary must run on CPUs
 * without AVX, even when link-time optimization is enabled. */
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define NNUE_WIDTH 128
#include "nnue_simd.h"
#define NNUE_BASE nnue_sse2
#else
#define NNUE_BASE nnue_scalar
#endif

#if defined(_M_X64) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#define NNUE_TARGET(isa) __declspec(noinline)
#else
#define NNUE_TARGET(isa) __attribute__((target(isa), noinline))
#endif
#define NNUE_WIDTH 256
#include "nnue_simd.h"
#define NNUE_WIDTH 512
#include "nnue_simd.h"

/* OS support for saving vector registers is required as well as the CPU feature. */
static NnueKernel
select_kernel(void)
{
#ifdef _MSC_VER
    int info[4];
    uint64_t xcr0;
    __cpuid(info, 0);
    if (info[0] < 7) {
        return NNUE_BASE;
    }
    __cpuidex(info, 1, 0);
    if ((info[2] & 0x18000000) != 0x18000000) { /* OSXSAVE and AVX */
        return NNUE_BASE;
    }
    xcr0 = _xgetbv(0);
    __cpuidex(info, 7, 0);
    if ((xcr0 & 6) != 6 || !(info[1] & (1 << 5))) {
        return NNUE_BASE;
    }
    /* XMM/YMM, opmask and ZMM state, plus AVX-512F and AVX-512BW. */
    if ((xcr0 & 0xe6) == 0xe6 && (info[1] & 0x40010000) == 0x40010000) {
        return nnue_avx512;
    }
    return nnue_avx2;
#else
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        return nnue_avx512;
    }
    return __builtin_cpu_supports("avx2") ? nnue_avx2 : NNUE_BASE;
#endif
}
#else
static NnueKernel
select_kernel(void)
{
    return NNUE_BASE;
}
#endif

static int
nnue_distance(const NnueAccumulator *acc, uint64_t own, uint64_t enemy)
{
    return popcount_bits(acc->bits[0] ^ own) + popcount_bits(acc->bits[1] ^ enemy);
}

/* A child is one move from its parent, which had the other side to move, but two from its last
 * sibling. Continue from whichever sum needs fewer rows and leave the other one in place. */
static double
nnue_update(NnueAccumulator acc[2], uint64_t own, uint64_t enemy, int own_move)
{
    NnueAccumulator *to = &acc[own_move];
    const NnueAccumulator *from = nnue_distance(&acc[!own_move], own, enemy) < nnue_distance(to, own, enemy) ?
        &acc[!own_move] : to;
    int32_t output = g_nnue.kernel(from, to, own, enemy, own_move);
#ifndef NDEBUG
    NnueAccumulator reference = {0};
    int32_t expected = nnue_scalar(&reference, &reference, own, enemy, own_move);
    assert(output == expected);
    assert(memcmp(to->sum, reference.sum, sizeof(to->sum)) == 0);
#endif
    return (double) output * g_nnue.scale;
}

double
nnue_evaluate(const BoardState *board, int player, int own_move)
{
    NnueAccumulator acc = {0};
    int opponent = player == BLACK ? WHITE : BLACK;
    return (double) g_nnue.kernel(&acc, &acc, board->bits[player], board->bits[opponent], own_move) * g_nnue.scale;
}
