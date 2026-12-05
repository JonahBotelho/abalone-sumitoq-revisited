/* Computes the native evaluation in the original feature order. */
#include "common.h"

typedef struct {
    uint64_t pair_targets[3];
    uint64_t triple_targets[3];
    uint64_t push_targets;
    int pairs;
    int triples;
    int largest_cluster;
    int stable;
} ColorProfile;

#define PROFILE_CACHE_SIZE 2048
#define SCORE_CACHE_SIZE 8192

typedef struct {
    uint64_t friendly;
    ColorProfile profile;
} ProfileEntry;

typedef struct {
    uint64_t key;
    double score;
    uint8_t push_sides;
} ScoreEntry;

struct EvalCache {
    ProfileEntry profiles[PROFILE_CACHE_SIZE];
    ScoreEntry scores[SCORE_CACHE_SIZE];
};

static int
largest_component(uint64_t friendly)
{
    int largest = 0;
    while (friendly != 0) {
        uint64_t frontier = friendly & (0ULL - friendly);
        int size = 0;
        do {
            uint64_t neighbors = 0;
            friendly &= ~frontier;
            do {
                unsigned int index = first_set_bit(frontier);
                neighbors |= g_adj_masks[index];
                frontier &= frontier - 1;
                ++size;
            } while (frontier != 0);
            frontier = neighbors & friendly;
        } while (frontier != 0);
        if (size > largest) {
            largest = size;
        }
    }
    return largest;
}

/* Each bit position holds a separate three-bit counter of incoming targets. */
static void
add_target_plane(uint64_t planes[3], uint64_t targets)
{
    uint64_t carry = planes[0] & targets;
    planes[0] ^= targets;
    planes[2] ^= planes[1] & carry;
    planes[1] ^= carry;
}

static void
add_friendly_neighbors(uint64_t contacts, uint64_t *seen, uint64_t *stable)
{
    *stable |= *seen & contacts;
    *seen |= contacts;
}

static ColorProfile
compute_profile(uint64_t friendly)
{
    ColorProfile profile = {0};
    uint64_t seen = 0;
    uint64_t stable = 0;
    int axis;
    for (axis = 0; axis < 3; ++axis) {
        uint8_t forward = POSITIVE_DIRS[axis];
        uint8_t backward = OPPOSITE_DIR[forward];
        uint64_t pair_end = shift_bits(friendly, forward) & friendly;
        uint64_t pair_start = shift_bits(pair_end, backward);
        uint64_t triple_end = shift_bits(pair_end, forward) & pair_end;
        uint64_t triple_start = shift_bits(shift_bits(triple_end, backward), backward);
        uint64_t forward_pair_target = shift_bits(pair_end, forward);
        uint64_t backward_pair_target = shift_bits(pair_start, backward);

        profile.pairs += popcount_bits(pair_end);
        profile.triples += popcount_bits(triple_end);
        add_friendly_neighbors(pair_end, &seen, &stable);
        add_friendly_neighbors(pair_start, &seen, &stable);
        add_target_plane(profile.pair_targets, forward_pair_target);
        add_target_plane(profile.pair_targets, backward_pair_target);
        add_target_plane(profile.triple_targets, shift_bits(triple_end, forward));
        add_target_plane(profile.triple_targets, shift_bits(triple_start, backward));
        profile.push_targets |= forward_pair_target | backward_pair_target;
    }
    profile.largest_cluster = largest_component(friendly);
    profile.stable = popcount_bits(stable);
    return profile;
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
    if ((profile->push_targets & opposing) == 0) {
        return 0;
    }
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
    ColorProfile friendly = compute_profile(board->bits[player]);
    ColorProfile enemy = compute_profile(board->bits[opponent]);
    return score_profiles(board, player, opponent, weights, &friendly, &enemy);
}

static ColorProfile
cached_profile(EvalCache *cache, uint64_t friendly)
{
    if (cache != NULL) {
        unsigned int index = (unsigned int) ((friendly * 0x9E3779B97F4A7C15ULL) >> 53);
        ProfileEntry *entry = &cache->profiles[index];
        if (entry->friendly != friendly) {
            entry->friendly = friendly;
            entry->profile = compute_profile(friendly);
        }
        return entry->profile;
    }
    return compute_profile(friendly);
}

/* A context keeps a fixed root side and weight vector throughout the search. */
double
evaluate_cached(const BoardState *board, int player, SearchContext *ctx, uint8_t *push_sides)
{
    uint64_t key = board->zhash;
    int opponent = player == BLACK ? WHITE : BLACK;
    ColorProfile friendly;
    ColorProfile enemy;
    ScoreEntry *entry = NULL;
    uint8_t sides = 0;
    double score;
    if (ctx->eval_cache == NULL) {
        ctx->eval_cache = (EvalCache *) calloc(1, sizeof(EvalCache));
    }
    if (key != 0 && ctx->eval_cache != NULL) {
        entry = &ctx->eval_cache->scores[(key ^ (key >> 32)) & (SCORE_CACHE_SIZE - 1)];
        if (entry->key == key) {
            if (push_sides != NULL) {
                *push_sides = entry->push_sides;
            }
            return entry->score;
        }
    }

    friendly = cached_profile(ctx->eval_cache, board->bits[player]);
    enemy = cached_profile(ctx->eval_cache, board->bits[opponent]);
    if (friendly.push_targets & board->bits[opponent]) {
        sides |= (uint8_t) (1U << player);
    }
    if (enemy.push_targets & board->bits[player]) {
        sides |= (uint8_t) (1U << opponent);
    }
    score = score_profiles(board, player, opponent, ctx->weights, &friendly, &enemy);
    if (entry != NULL) {
        entry->key = key;
        entry->score = score;
        entry->push_sides = sides;
    }
    if (push_sides != NULL) {
        *push_sides = sides;
    }
    return score;
}
