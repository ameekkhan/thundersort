/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/* What the AVX-512 code for numbers and for keys with row numbers has in common. */
#include <immintrin.h>

#ifdef THUNDERSORT_IMITATE_AVX512
/* From the tests: the same operations in C, for processors that do not have them */
#include "imitate_avx512.h"
#define VECTOR_TARGET "avx2,bmi2,popcnt"
#else
#define VECTOR_TARGET "avx512f,avx512bw,avx512dq,avx512vl,bmi2,popcnt"
#endif
#define VECTOR_CODE __attribute__((target(VECTOR_TARGET)))
#define VECTOR_INLINE static inline __attribute__((always_inline, target(VECTOR_TARGET)))

typedef __m512i vector_t, row_t;

/* The sorts in this folder call each other instead of the public functions, which would look at the processor again. */
__attribute__((visibility("hidden"))) int thundersort_avx512_32(void *array, size_t size, int type);
__attribute__((visibility("hidden"))) int thundersort_avx512_64(void *array, size_t size, int type);
#define thundersort(array, size) thundersort_avx512_32(array, size, INTEGERS)
#define thundersort_int64(array, size) thundersort_avx512_64(array, size, INTEGERS)

/*
 * The order that puts the 64-bit lanes in the mask first and the others last, both in the order they had.
 * It has four bits for each lane, the first one in the lowest bits.
 */
#define PLACE(mask, i) ((mask) >> (i) & 1 ? __builtin_popcount((mask) & ((1 << (i)) - 1)) \
                                          : __builtin_popcount(mask) + __builtin_popcount(~(mask) & ((1 << (i)) - 1)))
#define LANE(mask, i) ((uint32_t)(i) << 4 * PLACE(mask, i))
#define LANES_FIRST(mask) (LANE(mask, 0) | LANE(mask, 1) | LANE(mask, 2) | LANE(mask, 3) \
                         | LANE(mask, 4) | LANE(mask, 5) | LANE(mask, 6) | LANE(mask, 7))

/* Only the lowest three bits of each lane count in this permutation, so shifting is enough. */
VECTOR_INLINE vector_t in_order(vector_t v, uint32_t order) {
    return _mm512_permutexvar_epi64(_mm512_srlv_epi64(_mm512_set1_epi64((long long)order), _mm512_setr_epi64(0, 4, 8, 12, 16, 20, 24, 28)), v);
}
