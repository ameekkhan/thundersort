/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Sorting 64-bit keys with row numbers by AVX-512 instructions. Included by thundersort.c, if it is compiled by
 * thundersort_rows_avx512.c. It works like thundersort_rows_avx2.h, with four pairs in a vector instead of two.
 */
#include "avx512.h"

enum {
    LANES = 4,                 /* pairs in a vector */
    TAGGED = 224,              /* Parts of this size are sorted by tags. More would need more of the stack. */
    VECTOR_TINY = 8,           /* insertion sort is faster below this */
    VECTOR_SMALL = TAGGED,
    POSITION_BITS = 8,         /* of a tag, the others are leading bits of the key */
    POSITIONS = 1 << POSITION_BITS,
    LEADING_BITS = 32 - POSITION_BITS,
    GROUP = 192,               /* the wanted size of the small parts */
    MANY_GROUPS = 64,          /* so many of them are split in the middle, as their number hardly matters */
    FEW_CHECKS = 4096,         /* up to this size, checks for existing order take longer than they often save */
    MANY = 4096,               /* parts of this size are worth a sample */
    SAMPLE = 64,
    STEP = 8 * LANES,          /* pairs that are split at once */
    AHEAD = 32 * LANES,        /* distance of the pairs that are fetched early */
    PACKED = 512               /* parts of this size are worth being sorted as 64-bit integers */
};
#define RANGE_HELPS true

_Static_assert((int)TAGGED <= (int)POSITIONS, "The tags have too few bits for the positions");

/* From thundersort_avx512.c for tags, and not visible outside of a shared library */
#define sort_tags thundersort_avx512_sort_tags
__attribute__((visibility("hidden"))) void sort_tags(int32_t ANY_NUMBER *tags, idx size, void *space);
/* From thundersort64.c for a sample of SAMPLE keys. Their lowest two bits may be lost. */
#define sort_keys thundersort_avx512_sort_keys
__attribute__((visibility("hidden"))) void sort_keys(int64_t *keys);
/* From thundersort64.c for pairs in 64 bits. There must be room for as many values after them. */
#define sort_packed_values thundersort_avx512_packed
__attribute__((visibility("hidden"))) void sort_packed_values(int64_t *array, idx size);

static inline int64_t key_of(value_t pair) { return (int64_t)(pair >> 64); }
static inline value_t pair_of(int64_t key, uint64_t row) { return (value_t)((uvalue_t)(uint64_t)key << 64 | row); }

VECTOR_INLINE vector_t load(const value_t *from) { return _mm512_loadu_si512((const void *)from); }
VECTOR_INLINE void store(value_t *to, vector_t v) { _mm512_storeu_si512((void *)to, v); }
/* Different numbers in the lanes of the rows and of the keys */
VECTOR_INLINE vector_t fill(uint64_t row, int64_t key) {
    const long long r = (long long)row, k = key;
    return _mm512_setr_epi64(r, k, r, k, r, k, r, k);
}
/* The rows, or the keys, of eight pairs in two vectors */
VECTOR_INLINE vector_t rows_of(vector_t a, vector_t b) { return _mm512_permutex2var_epi64(a, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), b); }
VECTOR_INLINE vector_t keys_of(vector_t a, vector_t b) { return _mm512_permutex2var_epi64(a, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), b); }

/* Inverts all bits but the sign of negative keys. */
VECTOR_INLINE vector_t flip_keys(vector_t v) {
    return _mm512_xor_si512(v, _mm512_and_si512(_mm512_srai_epi64(v, 63), fill(0, INT64_MAX)));
}
/* Turns numbers into values with the same order. Only the keys change. */
VECTOR_INLINE vector_t vector_key(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm512_xor_si512(v, fill(0, INT64_MIN));
    return _mm512_sub_epi64(flip_keys(v), fill(0, (int64_t)(NANS >> 64)));
}
/* Turns values back into the numbers they stand for. */
VECTOR_INLINE vector_t vector_number(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm512_xor_si512(v, fill(0, INT64_MIN));
    return flip_keys(_mm512_add_epi64(v, fill(0, (int64_t)(NANS >> 64))));
}

/* -------------------------------------------------------------------------------- splitting */

/* For each set of pairs, the order that puts these first, in lanes of 64 bits */
#define PAIRS_FIRST(mask) LANES_FIRST(((mask) & 1) * 0x3 | ((mask) >> 1 & 1) * 0xC | ((mask) >> 2 & 1) * 0x30 | ((mask) >> 3 & 1) * 0xC0)
#define FOUR(mask) PAIRS_FIRST(mask), PAIRS_FIRST((mask) + 1), PAIRS_FIRST((mask) + 2), PAIRS_FIRST((mask) + 3)
static const uint32_t pairs_first[16] = {FOUR(0), FOUR(4), FOUR(8), FOUR(12)};
#undef FOUR
#undef PAIRS_FIRST

/*
 * Splits a vector: pairs below the bound go to the front, the others to the back. Both are stored on both
 * sides, in an order in which the next vector overwrites the wrong ones. Both sides together grow by
 * LANES pairs each time, so only those in front have to be counted. Returns the new count.
 */
VECTOR_INLINE idx split_vector(value_t *front, value_t *back, idx count, vector_t v, vector_t bound) {
    /* Only the keys are ever below the bound, which are the odd lanes. */
    const uint32_t below = _pext_u32(_mm512_cmpgt_epi64_mask(bound, v), 0xAA);
    v = in_order(v, pairs_first[below]);
    store(front + count, v);
    store(back + count, v);
    return count + _mm_popcnt_u32(below);
}

/* ------------------------------------------------------------------------------------ range */

/* Turns numbers into values with the same order. The range gets the bounds of the keys and those of the rows. */
VECTOR_INLINE void convert(value_t *array, idx size, value_t *range, const int type) {
    /* The rows have no sign, so their highest bit is inverted for the comparison. */
    const vector_t sign = fill((uint64_t)INT64_MIN, 0);
    vector_t low[4], high[4];
    _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) low[j] = _mm512_set1_epi64(INT64_MAX), high[j] = _mm512_set1_epi64(INT64_MIN);
    idx i = 0;
    for (; i <= size - 4 * LANES; i += 4 * LANES)
        _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) {
            vector_t v = vector_key(load(array + i + j * LANES), type), w = _mm512_xor_si512(v, sign);
            if (type != INTEGERS) store(array + i + j * LANES, v);
            low[j] = _mm512_min_epi64(low[j], w);
            high[j] = _mm512_max_epi64(high[j], w);
        }
    int64_t lows[2 * LANES], highs[2 * LANES], bounds[4] = {INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN};
    _mm512_storeu_si512((void *)lows, _mm512_min_epi64(_mm512_min_epi64(low[0], low[1]), _mm512_min_epi64(low[2], low[3])));
    _mm512_storeu_si512((void *)highs, _mm512_max_epi64(_mm512_max_epi64(high[0], high[1]), _mm512_max_epi64(high[2], high[3])));
#define EXTEND(j, least, most) do { \
        if (least < bounds[j]) bounds[j] = least; \
        if (most > bounds[2 + (j)]) bounds[2 + (j)] = most; \
    } while (0)
    for (int j = 0; j < 2 * LANES; j++) EXTEND(j % 2, lows[j], highs[j]);
    for (; i < size; i++) {
        value_t pair = to_key(array[i], type);
        if (type != INTEGERS) array[i] = pair;
        const int64_t key = key_of(pair), row = (int64_t)((uint64_t)pair ^ UINT64_C(1) << 63);
        EXTEND(0, row, row);
        EXTEND(1, key, key);
    }
#undef EXTEND
    range[0] = pair_of(bounds[1], (uint64_t)bounds[0] ^ UINT64_C(1) << 63);
    range[1] = pair_of(bounds[3], (uint64_t)bounds[2] ^ UINT64_C(1) << 63);
}

/*
 * Whether the first 65 keys alone consist of more than the given number of ordered runs. Changes of
 * direction between two neighbouring pairs are counted, where equal keys have no direction. There are
 * none within a run, and each place between two runs can add two.
 */
VECTOR_CODE static bool has_many_runs(const value_t *array, int runs) {
    uint64_t up = 0, down = 0;
    _Pragma("GCC unroll 8") for (int i = 0; i < 64; i += 8) {
        vector_t a = keys_of(load(array + i), load(array + i + 4)), b = keys_of(load(array + i + 1), load(array + i + 5));
        up |= (uint64_t)_mm512_cmpgt_epi64_mask(b, a) << i;
        down |= (uint64_t)_mm512_cmpgt_epi64_mask(a, b) << i;
    }
    return _mm_popcnt_u64((up & down >> 1) | (down & up >> 1)) > 2 * runs;
}

/* ----------------------------------------------------------------------------- packed pairs */

/*
 * Sorts pairs whose keys and rows have at most 64 different bits together as 64-bit integers, with the
 * key in the upper bits. These are moved to the first half of the array for that. If there are 64 bits for
 * the rows, all keys must be equal.
 */
VECTOR_CODE static NOT_INLINE void sort_packed(value_t *array, idx size, int64_t min, uint64_t first_row, int bits) {
    int64_t ANY_NUMBER *packed = (int64_t ANY_NUMBER *)(void *)array;
    const __m128i shift = _mm_cvtsi32_si128(bits);
    const vector_t mins = _mm512_set1_epi64(min), first_rows = _mm512_set1_epi64((int64_t)first_row), sign = _mm512_set1_epi64(INT64_MIN);
    const uint64_t rows = bits == 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
    idx i = 0;
    for (; i <= size - 8; i += 8) {
        vector_t a = load(array + i), b = load(array + i + 4);
        vector_t row = _mm512_sub_epi64(rows_of(a, b), first_rows), key = _mm512_sub_epi64(keys_of(a, b), mins);
        _mm512_storeu_si512((void *)(packed + i), _mm512_xor_si512(_mm512_or_si512(_mm512_sll_epi64(key, shift), row), sign));
    }
    for (; i < size; i++) {
        value_t pair = array[i];
        uint64_t key = (uint64_t)key_of(pair) - (uint64_t)min, row = (uint64_t)pair - first_row;
        packed[i] = (int64_t)(((bits == 64 ? 0 : key << bits) | row) ^ UINT64_C(1) << 63);
    }
    sort_packed_values((int64_t *)(void *)array, size);
    while (i % 8 > 0) {
        i--;
        uint64_t both = (uint64_t)packed[i] ^ UINT64_C(1) << 63;
        array[i] = pair_of((int64_t)((uint64_t)min + (bits == 64 ? 0 : both >> bits)), first_row + (both & rows));
    }
    const vector_t row_mask = _mm512_set1_epi64((int64_t)rows);
    while (i > 0) {
        i -= 8;
        vector_t both = _mm512_xor_si512(_mm512_loadu_si512((const void *)(packed + i)), sign);
        vector_t row = _mm512_add_epi64(_mm512_and_si512(both, row_mask), first_rows), key = _mm512_add_epi64(_mm512_srl_epi64(both, shift), mins);
        store(array + i, _mm512_permutex2var_epi64(row, _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11), key));
        store(array + i + 4, _mm512_permutex2var_epi64(row, _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15), key));
    }
}

/* ------------------------------------------------------------------------------------ tags */

/* Puts numbers at the target in the order of the tags of their values. */
VECTOR_INLINE void follow_tags(value_t *target, const value_t *values, const int32_t ANY_NUMBER *tags, idx size, const int type) {
    idx i = 0;
#define TAGGED_PAIR(i) _mm_load_si128((const __m128i *)(const void *)(values + (uint32_t)tags[i] % POSITIONS))
#define TWO_TAGGED(i) _mm256_inserti128_si256(_mm256_castsi128_si256(TAGGED_PAIR(i)), TAGGED_PAIR((i) + 1), 1)
    for (; i <= size - LANES; i += LANES)
        store(target + i, vector_number(_mm512_inserti64x4(_mm512_castsi256_si512(TWO_TAGGED(i)), TWO_TAGGED(i + 2), 1), type));
#undef TWO_TAGGED
#undef TAGGED_PAIR
    for (; i < size; i++) target[i] = from_key(values[(uint32_t)tags[i] % POSITIONS], type);
}

/*
 * Sorts at least 8 and at most TAGGED pairs by 32-bit tags, for which there are four times as many lanes.
 * A tag has the leading bits of the distance to the smallest key, without the given number of unused
 * ones, and the position of the pair. The pairs then follow their tags. Returns whether all leading bits
 * are different. Then the array has the sorted numbers, else the values in the order of these bits.
 */
VECTOR_CODE static NOT_INLINE bool sort_by_tags(value_t *array, idx size, int64_t min, int unused, int type) {
    value_t values[TAGGED] __attribute__((aligned(64)));
    int32_t ANY_NUMBER tags[TAGGED] __attribute__((aligned(64)));
    const __m128i shift = _mm_cvtsi32_si128(unused);
    const vector_t mins = _mm512_set1_epi64(min);
    const __m256i eight = _mm256_set1_epi32(8);
    /* The tags are sorted as signed numbers, so their highest bit is inverted. */
    __m256i positions = _mm256_xor_si256(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(INT32_MIN));
    idx i = 0;
    for (; i <= size - 8; i += 8) {
        vector_t a = load(array + i), b = load(array + i + 4);
        store(values + i, a);
        store(values + i + 4, b);
        __m256i leading = _mm512_cvtepi64_epi32(_mm512_srl_epi64(_mm512_sub_epi64(keys_of(a, b), mins), shift));
        _mm256_store_si256((__m256i *)(void *)(tags + i), _mm256_xor_si256(_mm256_slli_epi32(leading, POSITION_BITS), positions));
        positions = _mm256_add_epi32(positions, eight);
    }
    for (; i < size; i++) {
        uint32_t leading = (uint32_t)(((uint64_t)key_of(array[i]) - (uint64_t)min) >> unused);
        values[i] = array[i];
        tags[i] = (int32_t)((leading << POSITION_BITS | (uint32_t)i) ^ UINT32_C(1) << 31);
    }
    sort_tags(tags, size, array);

    /* Neighbours with the same leading bits */
    __m256i alike = _mm256_setzero_si256();
    for (i = 0; i <= size - 9; i += 8) {
        __m256i a = _mm256_load_si256((const __m256i *)(const void *)(tags + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(tags + i + 1));
        __m256i change = _mm256_srli_epi32(_mm256_xor_si256(a, b), POSITION_BITS);
        alike = _mm256_or_si256(alike, _mm256_cmpeq_epi32(change, _mm256_setzero_si256()));
    }
    bool different = _mm256_testz_si256(alike, alike);
    for (; i < size - 1; i++) different &= ((uint32_t)tags[i] ^ (uint32_t)tags[i + 1]) >= POSITIONS;

    if (type == INTEGERS || !different) follow_tags(array, values, tags, size, INTEGERS);
    else if (type == UNSIGNED) follow_tags(array, values, tags, size, UNSIGNED);
    else follow_tags(array, values, tags, size, FLOATS);
    return different;
}

#include "../src/thundersort_rows_quicksort.h"
