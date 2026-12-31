/* Exercise the optimized internal move lists against the public generator and
 * the incremental board updates against an explicit cell-by-cell shift.
 * Run with python scripts/benchmark_native.py check-core. */
#include "common.h"
#include <stdio.h>

#ifdef NDEBUG
#error Build this test with assertions enabled
#endif

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "Board %d, line %d: %s\n", sample, __LINE__, #test); \
        return 1; \
    } \
} while (0)

static unsigned int
pick(unsigned int n)
{
    static uint32_t state = 1234567;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state % n;
}

int
main(void)
{
    int sample;
    unsigned long long total = 0, pushes = 0, captures = 0;
    SearchContext *contexts = (SearchContext *) calloc(2, sizeof(SearchContext));
    init_tables();
    if (!contexts || !nnue_ready()) {
        return 1;
    }
    /* Zero feature weights isolate the network. Alternate unrelated boards,
     * siblings and parents with the same cache, as a search does. */
    contexts[0].features = contexts[1].features = SEARCH_NNUE;
    for (sample = 0; sample < 50000; ++sample) {
        uint8_t cells[CELL_COUNT] = {0}, after[CELL_COUNT];
        int counts[3] = {0};
        BoardState board;
        int side, i;
        for (side = BLACK; side <= WHITE; ++side) {
            counts[side] = 9 + (int) pick(6);
            for (i = 0; i < counts[side]; ++i) {
                unsigned int pos;
                do {
                    pos = pick(CELL_COUNT);
                } while (cells[pos]);
                cells[pos] = (uint8_t) side;
            }
        }
        CHECK(board_init(&board, cells, 14 - counts[WHITE], 14 - counts[BLACK]));
        board_cells(&board, after);
        CHECK(memcmp(cells, after, CELL_COUNT) == 0);

        for (side = BLACK; side <= WHITE; ++side) {
            const int other = side == BLACK ? WHITE : BLACK;
            NativeMove legal[MAX_MOVES], tactical[MAX_MOVES], tt, killer;
            int16_t history[MOVE_CATALOG_CAPACITY] = {0};
            uint8_t seen[MOVE_CATALOG_CAPACITY] = {0};
            MoveOrder order;
            int n = generate_legal_moves_native(&board, side, legal);
            int nt = 0;
            SearchContext *ctx = &contexts[side - 1];
            double parent = nnue_evaluate(&board, side, 1);
            CHECK(evaluate_cached(&board, side, ctx, 1) == parent);
            CHECK(n > 0 && n == generate_search_moves_native(&board, side, order.keys));
            for (i = 0; i < n; ++i) {
                const NativeMove *move = &legal[i];
                BoardState child = board;
                uint8_t pushed[2], expected[CELL_COUNT];
                int k, np, ejected, off_board = 0;
                CHECK(move->id && move->id < MOVE_CATALOG_CAPACITY && !seen[move->id]);
                seen[move->id] = 1;
                apply_move_with_info_native(&child, move, side, pushed, &np, &ejected);
                CHECK(np >= 0 && np < move->count);
                if (i == 0 || np) {
                    CHECK(evaluate_cached(&child, side, ctx, 0) == nnue_evaluate(&child, side, 0));
                    CHECK(evaluate_cached(&board, side, ctx, 1) == parent);
                }
                if (np) {
                    tactical[nt++] = *move;
                }

                memcpy(expected, cells, CELL_COUNT);
                for (k = 0; k < move->count + np; ++k) {
                    int own = k < move->count;
                    int pos = own ? move->marbles[k] : pushed[k - move->count];
                    CHECK(pos < CELL_COUNT && expected[pos] == (own ? side : other));
                    expected[pos] = EMPTY;
                }
                for (k = 0; k < move->count + np; ++k) {
                    int own = k < move->count;
                    int pos = own ? move->marbles[k] : pushed[k - move->count];
                    int dest = g_neighbors[pos][move->dir_idx];
                    if (dest == INVALID_INDEX) {
                        CHECK(!own);
                        ++off_board;
                    } else {
                        CHECK(expected[dest] == EMPTY);
                        expected[dest] = (uint8_t) (own ? side : other);
                    }
                }
                board_cells(&child, after);
                CHECK(memcmp(expected, after, CELL_COUNT) == 0);
                CHECK(ejected == off_board && child.scores[side] == board.scores[side] + ejected);
                CHECK(child.scores[other] == board.scores[other]);
                ++total;
                captures += ejected;
                history[move->id] = (int16_t) ((int) pick(2049) - 1024);
            }

            /* The search may take a hint before generating any other move. */
            for (i = 1; i < MOVE_CATALOG_CAPACITY; ++i) {
                const NativeMove *hint = &g_move_catalog[i].move;
                if (hint->id) {
                    CHECK(!!is_catalog_move_legal(&board, side, hint) == seen[i]);
                }
            }
            tt = sample % 3 ? legal[pick(n)] : g_move_catalog[0].move;
            killer = sample % 5 ? legal[pick(n)] : g_move_catalog[0].move;
            move_order_init(&order, &board, side, n, &tt, &killer, history);
            order_moves(&board, side, legal, n, &tt, &killer, history);
            for (i = 0; i < n; ++i) {
                CHECK(move_order_next(&order)->id == legal[i].id);
            }
            CHECK(nt == generate_push_moves_native(&board, side, order.keys));
            pushes += nt;
            tt = nt && sample % 2 ? tactical[pick(nt)] : g_move_catalog[0].move;
            push_order_init(&order, nt, tt.id);
            order_moves(&board, side, tactical, nt, &tt, &g_move_catalog[0].move, NULL);
            for (i = 0; i < nt; ++i) {
                CHECK(move_order_next(&order)->id == tactical[i].id);
            }
        }
    }
    free(contexts[0].eval_cache);
    free(contexts[1].eval_cache);
    free(contexts);
    printf("%d positions, %llu legal moves, %llu pushes, %llu captures verified\n",
           sample, total, pushes, captures);
    return 0;
}
