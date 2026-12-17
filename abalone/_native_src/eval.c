/* Computes the native evaluation in the original feature order. */
#include "common.h"
#include "network.h"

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

#define NNUE_CACHE_BITS 10
#define NNUE_CACHE_SIZE (1U << NNUE_CACHE_BITS)

/* One side's input weights summed over its marbles. A quiet move leaves the other side's
 * sum unchanged, so it usually comes from the cache. */
typedef struct {
    uint64_t bits;
    int16_t sum[NNUE_HIDDEN];
} NnuePart;

struct EvalCache {
    /* Separate banks keep both returned pointers valid even on a hash collision. */
    ProfileEntry profiles[2][PROFILE_CACHE_SIZE];
    ScoreEntry scores[SCORE_CACHE_SIZE];
    NnuePart parts[2][NNUE_CACHE_SIZE];
};

static const NnuePart *nnue_cached_part(EvalCache *cache, int side, uint64_t bits);
static double nnue_combine(const int16_t *own, const int16_t *opposing);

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
    double score;
    compute_profile(board->bits[player], &friendly);
    compute_profile(board->bits[opponent], &enemy);
    score = score_profiles(board, player, opponent, weights, &friendly, &enemy);
    /* Match the search: the paired network is part of these weights' evaluation. */
    if ((get_search_features() & SEARCH_NNUE) && nnue_matches(weights)) {
        score += nnue_evaluate(board, player);
    }
    return score;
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
evaluate_cached(const BoardState *board, int player, SearchContext *ctx)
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
    if (ctx->features & SEARCH_NNUE) {
        score += nnue_combine(nnue_cached_part(ctx->eval_cache, 0, board->bits[player])->sum,
                              nnue_cached_part(ctx->eval_cache, 1, board->bits[opponent])->sum);
    }
    if (entry != NULL) {
        entry->key = key;
        entry->score = score;
    }
    return score;
}

/* Weights are stored by bit index so the set bits of each bitboard address them directly. */
typedef struct {
    int16_t input[2][64][NNUE_HIDDEN];
    int16_t bias[NNUE_HIDDEN];
    int16_t output[NNUE_HIDDEN];
    int32_t output_bias;
    double scale;
    double weights[FEATURE_COUNT]; /* the weighted evaluation this network corrects */
    uint64_t fingerprint;          /* FNV-1a of the loaded blob */
    int ready;
} NnueNet;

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

/* Layout, little-endian: "ABNN", version 2, hidden count, float64 scale, the nine float64
 * evaluation weights it was trained against, then int16 input weights
 * [own, opposing][cell in board order][hidden], int16 biases, int16 output weights and an
 * int32 output bias. */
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
    if (data == NULL || size < NNUE_HEADER_SIZE || memcmp(data, "ABNN", 4) != 0 || read_u32(data + 4) != 2U) {
        return 0;
    }
    hidden = read_u32(data + 8);
    if (hidden == 0 || hidden > NNUE_HIDDEN) {
        return 0;
    }
    expected = NNUE_HEADER_SIZE + 2 * (2 * CELL_COUNT * hidden + 2 * hidden) + 4;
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
    for (unit = 0; unit < hidden; ++unit, p += 2) {
        g_nnue.output[unit] = read_i16(p);
    }
    g_nnue.output_bias = (int32_t) read_u32(p);
    g_nnue.fingerprint = 1469598103934665603ULL;
    for (p = data; p < data + size; ++p) {
        g_nnue.fingerprint = (g_nnue.fingerprint ^ *p) * 1099511628211ULL;
    }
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

/* The network learned a correction to one weight vector, so only searches with exactly those
 * weights use it. Other presets keep their plain weighted evaluation. */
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

#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define NNUE_SSE2 1
#endif

/* Sums one side's input rows over the set bits. Integer adds wrap identically everywhere and
 * the exporter keeps every partial sum inside int16. */
static HOT_INLINE void
nnue_sum_bits(int16_t *out, int side, uint64_t bits)
{
#ifdef NNUE_SSE2
    __m128i acc[NNUE_HIDDEN / 8];
    int lane;
    for (lane = 0; lane < NNUE_HIDDEN / 8; ++lane) {
        acc[lane] = _mm_setzero_si128();
    }
    while (bits != 0) {
        const __m128i *row = (const __m128i *) g_nnue.input[side][first_set_bit(bits)];
        for (lane = 0; lane < NNUE_HIDDEN / 8; ++lane) {
            acc[lane] = _mm_add_epi16(acc[lane], _mm_loadu_si128(row + lane));
        }
        bits &= bits - 1;
    }
    for (lane = 0; lane < NNUE_HIDDEN / 8; ++lane) {
        _mm_storeu_si128((__m128i *) out + lane, acc[lane]);
    }
#else
    int unit;
    memset(out, 0, sizeof(int16_t) * NNUE_HIDDEN);
    while (bits != 0) {
        const int16_t *row = g_nnue.input[side][first_set_bit(bits)];
        for (unit = 0; unit < NNUE_HIDDEN; ++unit) {
            out[unit] = (int16_t) (out[unit] + row[unit]);
        }
        bits &= bits - 1;
    }
#endif
}

/* Bias plus both sides' sums, clipped to [0, NNUE_CLIP], dotted with the output weights. */
static double
nnue_combine(const int16_t *own, const int16_t *opposing)
{
    int32_t total = g_nnue.output_bias;
#ifdef NNUE_SSE2
    const __m128i clip = _mm_set1_epi16(NNUE_CLIP);
    const __m128i zero = _mm_setzero_si128();
    __m128i sum32 = _mm_setzero_si128();
    int32_t lanes[4];
    int lane;
    for (lane = 0; lane < NNUE_HIDDEN / 8; ++lane) {
        __m128i acc = _mm_add_epi16(_mm_loadu_si128((const __m128i *) g_nnue.bias + lane),
                                    _mm_add_epi16(_mm_loadu_si128((const __m128i *) own + lane),
                                                  _mm_loadu_si128((const __m128i *) opposing + lane)));
        acc = _mm_max_epi16(_mm_min_epi16(acc, clip), zero);
        sum32 = _mm_add_epi32(sum32, _mm_madd_epi16(acc, _mm_loadu_si128((const __m128i *) g_nnue.output + lane)));
    }
    _mm_storeu_si128((__m128i *) lanes, sum32);
    total += lanes[0] + lanes[1] + lanes[2] + lanes[3];
#else
    int unit;
    for (unit = 0; unit < NNUE_HIDDEN; ++unit) {
        int value = (int16_t) (g_nnue.bias[unit] + own[unit] + opposing[unit]);
        value = value < 0 ? 0 : value > NNUE_CLIP ? NNUE_CLIP : value;
        total += value * g_nnue.output[unit];
    }
#endif
    return (double) total * g_nnue.scale;
}

static const NnuePart *
nnue_cached_part(EvalCache *cache, int side, uint64_t bits)
{
    unsigned int index = (unsigned int) (((bits ^ (uint64_t) side) * 0x9E3779B97F4A7C15ULL) >> (64 - NNUE_CACHE_BITS));
    NnuePart *entry = &cache->parts[side][index];
    if (entry->bits != bits || bits == 0) {
        entry->bits = bits;
        nnue_sum_bits(entry->sum, side, bits);
    }
    return entry;
}

/* Integer arithmetic only, then one exact scaling, so every build returns the same value. */
double
nnue_evaluate(const BoardState *board, int player)
{
    int16_t own[NNUE_HIDDEN];
    int16_t opposing[NNUE_HIDDEN];
    int opponent = player == BLACK ? WHITE : BLACK;
    nnue_sum_bits(own, 0, board->bits[player]);
    nnue_sum_bits(opposing, 1, board->bits[opponent]);
    return nnue_combine(own, opposing);
}
