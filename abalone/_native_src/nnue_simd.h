/* Included by eval.c for each enabled vector width. Keep the arithmetic identical
 * for SSE2 (also lowered to Wasm SIMD128), AVX2 and AVX-512BW. */
#if NNUE_WIDTH == 512
#define VEC __m512i
#define OP(name) _mm512_##name
#define LOAD(p) _mm512_loadu_si512(p)
#define STORE(p, v) _mm512_storeu_si512(p, v)
#define ZERO() _mm512_setzero_si512()
static NNUE_TARGET("avx512f,avx512bw") int32_t
nnue_avx512(NnueAccumulator *acc, uint64_t own, uint64_t enemy)
#elif NNUE_WIDTH == 256
#define VEC __m256i
#define OP(name) _mm256_##name
#define LOAD(p) _mm256_loadu_si256((const __m256i *) (p))
#define STORE(p, v) _mm256_storeu_si256((__m256i *) (p), v)
#define ZERO() _mm256_setzero_si256()
static NNUE_TARGET("avx2") int32_t
nnue_avx2(NnueAccumulator *acc, uint64_t own, uint64_t enemy)
#else
#define VEC __m128i
#define OP(name) _mm_##name
#define LOAD(p) _mm_loadu_si128((const __m128i *) (p))
#define STORE(p, v) _mm_storeu_si128((__m128i *) (p), v)
#define ZERO() _mm_setzero_si128()
static int32_t
nnue_sse2(NnueAccumulator *acc, uint64_t own, uint64_t enemy)
#endif
{
    enum { STRIDE = NNUE_WIDTH / 16, LANES = NNUE_HIDDEN / STRIDE };
    VEC sum[LANES];
    VEC products = ZERO();
    const VEC clip = OP(set1_epi16)(NNUE_CLIP);
    int32_t partial[NNUE_WIDTH / 32];
    int32_t total = g_nnue.output_bias;
    int i, side;

    for (i = 0; i < LANES; ++i) {
        sum[i] = LOAD(acc->sum + i * STRIDE);
    }
    for (side = 0; side < 2; ++side) {
        uint64_t bits = side == 0 ? own : enemy;
        uint64_t removed = acc->bits[side] & ~bits;
        uint64_t added = bits & ~acc->bits[side];
        acc->bits[side] = bits;
        while (removed) {
            const int16_t *row = g_nnue.input[side][first_set_bit(removed)];
            for (i = 0; i < LANES; ++i) {
                sum[i] = OP(sub_epi16)(sum[i], LOAD(row + i * STRIDE));
            }
            removed &= removed - 1;
        }
        while (added) {
            const int16_t *row = g_nnue.input[side][first_set_bit(added)];
            for (i = 0; i < LANES; ++i) {
                sum[i] = OP(add_epi16)(sum[i], LOAD(row + i * STRIDE));
            }
            added &= added - 1;
        }
    }
    for (i = 0; i < LANES; ++i) {
        VEC value = OP(add_epi16)(sum[i], LOAD(g_nnue.bias + i * STRIDE));
        STORE(acc->sum + i * STRIDE, sum[i]);
        value = OP(max_epi16)(ZERO(), OP(min_epi16)(clip, value));
        products = OP(add_epi32)(products, OP(madd_epi16)(value, LOAD(g_nnue.output + i * STRIDE)));
    }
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
