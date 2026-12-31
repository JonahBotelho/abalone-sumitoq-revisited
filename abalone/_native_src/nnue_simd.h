/* Included by eval.c for each enabled vector width. Keep the arithmetic identical
 * for SSE2 (also lowered to Wasm SIMD128), AVX2 and AVX-512BW. */
#if NNUE_WIDTH == 512
#define VEC __m512i
#define OP(name) _mm512_##name
#define LOAD(p) _mm512_loadu_si512(p)
#define STORE(p, v) _mm512_storeu_si512(p, v)
#define ZERO() _mm512_setzero_si512()
static NNUE_TARGET("avx512f,avx512bw") int32_t
nnue_avx512(const NnueAccumulator *from, NnueAccumulator *to, uint64_t own, uint64_t enemy, int own_move)
#elif NNUE_WIDTH == 256
#define VEC __m256i
#define OP(name) _mm256_##name
#define LOAD(p) _mm256_loadu_si256((const __m256i *) (p))
#define STORE(p, v) _mm256_storeu_si256((__m256i *) (p), v)
#define ZERO() _mm256_setzero_si256()
static NNUE_TARGET("avx2") int32_t
nnue_avx2(const NnueAccumulator *from, NnueAccumulator *to, uint64_t own, uint64_t enemy, int own_move)
#else
#define VEC __m128i
#define OP(name) _mm_##name
#define LOAD(p) _mm_loadu_si128((const __m128i *) (p))
#define STORE(p, v) _mm_storeu_si128((__m128i *) (p), v)
#define ZERO() _mm_setzero_si128()
static int32_t
nnue_sse2(const NnueAccumulator *from, NnueAccumulator *to, uint64_t own, uint64_t enemy, int own_move)
#endif
{
    /* Eight vectors at a time stay in registers while every changed row is applied. */
    enum { STRIDE = NNUE_WIDTH / 16, TILE = 8 * STRIDE };
    const int16_t *removed_rows[2 * CELL_COUNT];
    const int16_t *added_rows[2 * CELL_COUNT];
    const int16_t *output = g_nnue.output[own_move];
    const VEC clip = OP(set1_epi16)(NNUE_CLIP);
    VEC products = ZERO();
    int32_t partial[NNUE_WIDTH / 32];
    int32_t total = g_nnue.output_bias[own_move];
    int removed_count = 0, added_count = 0;
    int i, start, side;

    for (side = 0; side < 2; ++side) {
        uint64_t bits = side == 0 ? own : enemy;
        uint64_t removed = from->bits[side] & ~bits;
        uint64_t added = bits & ~from->bits[side];
        to->bits[side] = bits;
        for (; removed; removed &= removed - 1) {
            removed_rows[removed_count++] = g_nnue.input[side][first_set_bit(removed)];
        }
        for (; added; added &= added - 1) {
            added_rows[added_count++] = g_nnue.input[side][first_set_bit(added)];
        }
    }
#define EACH(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define LOAD_SUM(k) VEC v##k = LOAD(from->sum + start + k * STRIDE);
#define REMOVE(k) v##k = OP(sub_epi16)(v##k, LOAD(row + k * STRIDE));
#define ADD(k) v##k = OP(add_epi16)(v##k, LOAD(row + k * STRIDE));
#define OUTPUT(k) \
        STORE(to->sum + start + k * STRIDE, v##k); \
        v##k = OP(add_epi16)(v##k, LOAD(g_nnue.bias + start + k * STRIDE)); \
        v##k = OP(max_epi16)(ZERO(), OP(min_epi16)(clip, v##k)); \
        v##k = OP(mullo_epi16)(v##k, v##k); \
        products = OP(add_epi32)(products, OP(madd_epi16)(v##k, LOAD(output + start + k * STRIDE)));
    for (start = 0; start < NNUE_HIDDEN; start += TILE) {
        EACH(LOAD_SUM)
        for (i = 0; i < removed_count; ++i) {
            const int16_t *row = removed_rows[i] + start;
            EACH(REMOVE)
        }
        for (i = 0; i < added_count; ++i) {
            const int16_t *row = added_rows[i] + start;
            EACH(ADD)
        }
        EACH(OUTPUT)
    }
#undef EACH
#undef LOAD_SUM
#undef REMOVE
#undef ADD
#undef OUTPUT
    STORE(partial, products);
    for (i = 0; i < NNUE_WIDTH / 32; ++i) {
        total += partial[i];
    }
    return total;
}
#undef VEC
#undef OP
#undef LOAD
#undef STORE
#undef ZERO
#undef NNUE_WIDTH
