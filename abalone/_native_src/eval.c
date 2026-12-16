/* Computes the native evaluation in the original feature order. */
#include "common.h"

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

struct EvalCache {
    /* Separate banks keep both returned pointers valid even on a hash collision. */
    ProfileEntry profiles[2][PROFILE_CACHE_SIZE];
    ScoreEntry scores[SCORE_CACHE_SIZE];
};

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
    if (entry != NULL) {
        entry->key = key;
        entry->score = score;
    }
    return score;
}
