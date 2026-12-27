/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Sorting 64-bit keys with row numbers by AVX2 instructions. Included by thundersort.c for
 * thundersort_rows.c, which uses it if the processor has these instructions.
 *
 * It works like thundersort_avx2.h, but a vector has room for only two pairs of a key and a row. So the
 * pairs are only moved, and never compared as a whole by vector instructions:
 *
 *   - Large parts are split around a pivot by their keys. It follows from the bounds of the keys if these
 *     are spread evenly, else it comes from a sample.
 *   - As soon as the keys and the rows of a part have at most 64 different bits together, it is sorted as
 *     64-bit integers with the key in front. So are pairs with equal keys, by their rows alone.
 *   - Small parts are sorted by 32-bit tags with the leading bits of the key.
 */
#include <immintrin.h>

#define VECTOR_CODE __attribute__((target("avx2,popcnt")))
#define VECTOR_INLINE static inline __attribute__((always_inline, target("avx2,popcnt")))

enum {
    LANES = 2,                 /* pairs in a vector */
    TAGGED = 224,              /* Parts of this size are sorted by tags. More would need more of the stack, */
    MORE_TAGGED = 320,         /* which is used if there are LARGE pairs. */
    VECTOR_TINY = 8,           /* insertion sort is faster below this */
    VECTOR_SMALL = TAGGED,
    POSITION_BITS = 9,         /* of a tag, the others are leading bits of the key */
    POSITIONS = 1 << POSITION_BITS,
    LEADING_BITS = 32 - POSITION_BITS,
    GROUP = 192,               /* the wanted size of the small parts */
    LARGER_GROUP = 288,
    MANY_GROUPS = 64,          /* so many of them are split in the middle, as their number hardly matters */
    FEW_CHECKS = 4096,         /* up to this size, checks for existing order take longer than they often save */
    MANY = 4096,               /* parts of this size are worth a sample */
    SAMPLE = 64,
    STEP = 8 * LANES,          /* pairs that are split at once */
    AHEAD = 64 * LANES,        /* distance of the pairs that are fetched early */
    PACKED = 512,              /* parts of this size are worth being sorted as 64-bit integers */
    LEAST_GROUP = 96,          /* the least size that is wanted when a part is split into many, */
    DEEP = 2,                  /* with a smaller buffer below so many calls, */
    DEEPEST = 12               /* and only in two below so many */
};
#define MORE_TAGS
#define WORTH_PARTS 3000       /* Parts of this size are split into many at once, */
#define WORTH_SAMPLE 10000     /* or of this size if a sample is needed for it. */

#define RANGE_HELPS true

_Static_assert((int)MORE_TAGGED <= (int)POSITIONS, "The tags have too few bits for the positions");

typedef __m256i vector_t;

/* From thundersort.c for tags, and not visible outside of a shared library */
#define sort_tags thundersort_sort_tags
__attribute__((visibility("hidden"))) void sort_tags(int32_t ANY_NUMBER *tags, idx size, void *space);
/* From thundersort64.c for a sample of SAMPLE keys. Their lowest two bits may be lost. */
#define sort_keys thundersort_sort_keys
__attribute__((visibility("hidden"))) void sort_keys(int64_t *keys);
/* From thundersort64.c for pairs in 64 bits. There must be room for as many values after them. */
#define sort_packed_values thundersort_packed
__attribute__((visibility("hidden"))) void sort_packed_values(int64_t *array, idx size);

static inline int64_t key_of(value_t pair) { return (int64_t)(pair >> 64); }
static inline value_t pair_of(int64_t key, uint64_t row) { return (value_t)((uvalue_t)(uint64_t)key << 64 | row); }

VECTOR_INLINE vector_t load(const value_t *from) { return _mm256_loadu_si256((const vector_t *)(const void *)from); }
VECTOR_INLINE void store(value_t *to, vector_t v) { _mm256_storeu_si256((vector_t *)(void *)to, v); }
/* Different numbers in the lanes of the rows and of the keys */
VECTOR_INLINE vector_t fill(uint64_t row, int64_t key) { return _mm256_setr_epi64x((int64_t)row, key, (int64_t)row, key); }

/* Turns numbers into values with the same order. Only the keys change. */
VECTOR_INLINE vector_t vector_key(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm256_xor_si256(v, fill(0, INT64_MIN));
    vector_t negative = _mm256_cmpgt_epi64(_mm256_setzero_si256(), v);
    v = _mm256_xor_si256(v, _mm256_and_si256(negative, fill(0, INT64_MAX)));
    return _mm256_sub_epi64(v, fill(0, (int64_t)(NANS >> 64)));
}

/* Turns values back into the numbers they stand for. */
VECTOR_INLINE vector_t vector_number(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm256_xor_si256(v, fill(0, INT64_MIN));
    v = _mm256_add_epi64(v, fill(0, (int64_t)(NANS >> 64)));
    vector_t negative = _mm256_cmpgt_epi64(_mm256_setzero_si256(), v);
    return _mm256_xor_si256(v, _mm256_and_si256(negative, fill(0, INT64_MAX)));
}

/* -------------------------------------------------------------------------------- splitting */

/*
 * The order that puts the pairs of a vector with a key below the bound first, as 32-bit lanes. Only the
 * keys, which are the lanes 1 and 3, set a bit in the mask, so its other bits are 0.
 */
static const uint32_t pairs_first[6][8] __attribute__((aligned(32))) = {
    {0, 1, 2, 3, 4, 5, 6, 7},  /* none */
    {0, 1, 2, 3, 4, 5, 6, 7},  /* the first */
    {0}, {0},
    {4, 5, 6, 7, 0, 1, 2, 3},  /* the second */
    {0, 1, 2, 3, 4, 5, 6, 7}   /* both */
};

/*
 * Splits a vector: pairs below the bound go to the front, the others to the back. Both are stored on both
 * sides, in an order in which the next vector overwrites the wrong ones. Both sides together grow by
 * LANES pairs each time, so only those in front have to be counted. Returns the new count.
 */
VECTOR_INLINE idx split_vector(value_t *front, value_t *back, idx count, vector_t v, vector_t bound) {
    uint32_t mask = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(bound, v)));
    v = _mm256_permutevar8x32_epi32(v, _mm256_load_si256((const vector_t *)(const void *)pairs_first[mask >> 1]));
    store(front + count, v);
    store(back + count, v);
    return count + _mm_popcnt_u32(mask);
}

/* ------------------------------------------------------------------------------------ range */

/* Turns numbers into values with the same order. The range gets the bounds of the keys and those of the rows. */
VECTOR_INLINE void convert(value_t *array, idx size, value_t *range, const int type) {
    /* The rows have no sign, so their highest bit is inverted for the comparison. */
    const vector_t sign = fill((uint64_t)INT64_MIN, 0);
    vector_t low[4], high[4];
    _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) low[j] = _mm256_set1_epi64x(INT64_MAX), high[j] = _mm256_set1_epi64x(INT64_MIN);
    idx i = 0;
#define EXTEND(j, a, b) do { \
        low[j] = _mm256_blendv_epi8(low[j], a, _mm256_cmpgt_epi64(low[j], a)); \
        high[j] = _mm256_blendv_epi8(high[j], b, _mm256_cmpgt_epi64(b, high[j])); \
    } while (0)
    for (; i <= size - 4 * LANES; i += 4 * LANES)
        _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) {
            vector_t v = vector_key(load(array + i + j * LANES), type), w = _mm256_xor_si256(v, sign);
            if (type != INTEGERS) store(array + i + j * LANES, v);
            EXTEND(j, w, w);
        }
    _Pragma("GCC unroll 3") for (int j = 1; j < 4; j++) EXTEND(0, low[j], high[j]);
#undef EXTEND
    int64_t lows[4], highs[4];
    _mm256_storeu_si256((vector_t *)(void *)lows, low[0]);
    _mm256_storeu_si256((vector_t *)(void *)highs, high[0]);
    int64_t first_row = lows[0] < lows[2] ? lows[0] : lows[2], first_key = lows[1] < lows[3] ? lows[1] : lows[3];
    int64_t last_row = highs[0] > highs[2] ? highs[0] : highs[2], last_key = highs[1] > highs[3] ? highs[1] : highs[3];
    for (; i < size; i++) {
        value_t pair = to_key(array[i], type);
        if (type != INTEGERS) array[i] = pair;
        int64_t key = key_of(pair), row = (int64_t)((uint64_t)pair ^ UINT64_C(1) << 63);
        if (key < first_key) first_key = key;
        if (key > last_key) last_key = key;
        if (row < first_row) first_row = row;
        if (row > last_row) last_row = row;
    }
    range[0] = pair_of(first_key, (uint64_t)first_row ^ UINT64_C(1) << 63);
    range[1] = pair_of(last_key, (uint64_t)last_row ^ UINT64_C(1) << 63);
}
/*
 * Whether the first 65 keys alone consist of more than the given number of ordered runs. Changes of
 * direction between two neighbouring pairs are counted, where equal keys have no direction. There are
 * none within a run, and each place between two runs can add two.
 */
VECTOR_CODE static bool has_many_runs(const value_t *array, int runs) {
    uint64_t up = 0, down = 0;
    _Pragma("GCC unroll 16") for (int i = 0; i < 64; i += 4) {
        /* The keys of four pairs and those of the next ones, both in the order 0, 2, 1, 3 */
        vector_t a = _mm256_unpackhi_epi64(load(array + i), load(array + i + 2));
        vector_t b = _mm256_unpackhi_epi64(load(array + i + 1), load(array + i + 3));
        vector_t rise = _mm256_permute4x64_epi64(_mm256_cmpgt_epi64(b, a), 0xD8), fall = _mm256_permute4x64_epi64(_mm256_cmpgt_epi64(a, b), 0xD8);
        up |= (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(rise)) << i;
        down |= (uint64_t)(uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(fall)) << i;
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
    const vector_t mins = _mm256_set1_epi64x(min), first_rows = _mm256_set1_epi64x((int64_t)first_row), sign = _mm256_set1_epi64x(INT64_MIN);
    const uint64_t rows = bits == 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
    idx i = 0;
    for (; i <= size - 4; i += 4) {
        vector_t a = load(array + i), b = load(array + i + 2);
        vector_t row = _mm256_sub_epi64(_mm256_unpacklo_epi64(a, b), first_rows), key = _mm256_sub_epi64(_mm256_unpackhi_epi64(a, b), mins);
        vector_t both = _mm256_xor_si256(_mm256_or_si256(_mm256_sll_epi64(key, shift), row), sign);
        _mm256_storeu_si256((vector_t *)(void *)(packed + i), _mm256_permute4x64_epi64(both, 0xD8));
    }
    for (; i < size; i++) {
        value_t pair = array[i];
        uint64_t key = (uint64_t)key_of(pair) - (uint64_t)min, row = (uint64_t)pair - first_row;
        packed[i] = (int64_t)(((bits == 64 ? 0 : key << bits) | row) ^ UINT64_C(1) << 63);
    }
    sort_packed_values((int64_t *)(void *)array, size);
    while (i % 4 > 0) {
        i--;
        uint64_t both = (uint64_t)packed[i] ^ UINT64_C(1) << 63;
        array[i] = pair_of((int64_t)((uint64_t)min + (bits == 64 ? 0 : both >> bits)), first_row + (both & rows));
    }
    const vector_t row_mask = _mm256_set1_epi64x((int64_t)rows);
    while (i > 0) {
        i -= 4;
        vector_t both = _mm256_xor_si256(_mm256_permute4x64_epi64(_mm256_loadu_si256((const vector_t *)(const void *)(packed + i)), 0xD8), sign);
        vector_t row = _mm256_add_epi64(_mm256_and_si256(both, row_mask), first_rows), key = _mm256_add_epi64(_mm256_srl_epi64(both, shift), mins);
        store(array + i, _mm256_unpacklo_epi64(row, key));
        store(array + i + 2, _mm256_unpackhi_epi64(row, key));
    }
}

/* ------------------------------------------------------------------------------------ tags */

/* Puts numbers at the target in the order of the tags of their values. */
VECTOR_INLINE void follow_tags(value_t *target, const value_t *values, const int32_t ANY_NUMBER *tags, idx size, const int type) {
    idx i = 0;
#define TAGGED_PAIR(i) ((const __m128i *)(const void *)(values + (uint32_t)tags[i] % POSITIONS))
    for (; i <= size - LANES; i += LANES)
        store(target + i, vector_number(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_load_si128(TAGGED_PAIR(i))),
                                                                _mm_load_si128(TAGGED_PAIR(i + 1)), 1), type));
#undef TAGGED_PAIR
    if (i < size) target[i] = from_key(values[(uint32_t)tags[i] % POSITIONS], type);
}

/* Whether no neighbours have the same leading bits */
VECTOR_INLINE bool all_different(const int32_t ANY_NUMBER *tags, idx size) {
    vector_t alike = _mm256_setzero_si256();
    idx i = 0;
    for (; i <= size - 9; i += 8) {
        vector_t a = _mm256_load_si256((const vector_t *)(const void *)(tags + i));
        vector_t b = _mm256_loadu_si256((const vector_t *)(const void *)(tags + i + 1));
        vector_t change = _mm256_srli_epi32(_mm256_xor_si256(a, b), POSITION_BITS);
        alike = _mm256_or_si256(alike, _mm256_cmpeq_epi32(change, _mm256_setzero_si256()));
    }
    bool different = _mm256_testz_si256(alike, alike);
    for (; i < size - 1; i++) different &= ((uint32_t)tags[i] ^ (uint32_t)tags[i + 1]) >= POSITIONS;
    return different;
}

/* About how many neighbours have the same leading bits */
VECTOR_INLINE int count_alike(const int32_t ANY_NUMBER *tags, idx size) {
    int count = 0;
    for (idx i = 0; i <= size - 9; i += 8) {
        vector_t a = _mm256_load_si256((const vector_t *)(const void *)(tags + i));
        vector_t b = _mm256_loadu_si256((const vector_t *)(const void *)(tags + i + 1));
        vector_t change = _mm256_srli_epi32(_mm256_xor_si256(a, b), POSITION_BITS);
        count += _mm_popcnt_u32((uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(change, _mm256_setzero_si256()))));
    }
    return count;
}

/*
 * For pairs that are ordered by the leading bits of their keys: whether the keys are in order, but the rows
 * of many equal ones are not. Also returns the bits in which any of the rows are different.
 */
static inline bool rows_need_order(const value_t *array, idx size, uint64_t *change) {
    const uint64_t first = (uint64_t)array[0];
    int64_t last = key_of(array[0]);
    uint64_t above = first, all = 0;
    int descents = 0;
    for (idx i = 1; i < size; i++) {
        const int64_t key = key_of(array[i]);
        const uint64_t row = (uint64_t)array[i];
        if (key < last) return false;
        descents += (row < above) & (key == last);
        all |= row ^ first;
        last = key;
        above = row;
    }
    *change = all;
    return descents >= size / 8;
}

/*
 * For pairs whose keys are in order: copies them to the values, and makes tags of the number of the key,
 * the leading ones of the bits that change in the rows, and the position.
 */
static inline void tag_rows(const value_t *array, idx size, uint64_t change, value_t *values, int32_t ANY_NUMBER *tags) {
    enum { ROW_BITS = LEADING_BITS - POSITION_BITS };
    const int bits = bit_length(change), shift = bits > ROW_BITS ? bits - ROW_BITS : 0;
    const uint64_t mask = bits == 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
    int64_t last = key_of(array[0]);
    uint32_t number = 0;
    for (idx i = 0; i < size; i++) {
        const int64_t key = key_of(array[i]);
        number += key != last;
        last = key;
        values[i] = array[i];
        const uint32_t leading = number << ROW_BITS | (uint32_t)(((uint64_t)array[i] & mask) >> shift);
        tags[i] = (int32_t)((leading << POSITION_BITS | (uint32_t)i) ^ UINT32_C(1) << 31);
    }
}

/*
 * Sorts at least 8 pairs by 32-bit tags, for which there are four times as many lanes.
 * A tag has the leading bits of the distance to the smallest key, without the given number of unused
 * ones, and the position of the pair. The pairs then follow their tags. If many keys are equal, this is
 * repeated for their rows. Returns whether all leading bits are different. Then the array has the sorted
 * numbers, else the values in the order of the leading bits of the keys.
 */
VECTOR_INLINE bool sort_with_tags(value_t *array, idx size, int64_t min, int unused, int type, value_t *values, int32_t ANY_NUMBER *tags) {
    const __m128i shift = _mm_cvtsi32_si128(unused);
    const vector_t mins = _mm256_set1_epi64x(min), eight = _mm256_set1_epi32(8);
    /* The tags are sorted as signed numbers, so their highest bit is inverted. */
    vector_t positions = _mm256_xor_si256(_mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7), _mm256_set1_epi32(INT32_MIN));
    idx i = 0;
    for (; i <= size - 8; i += 8) {
        vector_t v[4];
        _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) {
            v[j] = load(array + i + j * LANES);
            _mm256_store_si256((vector_t *)(void *)(values + i + j * LANES), v[j]);
        }
        vector_t a = _mm256_srl_epi64(_mm256_sub_epi64(_mm256_unpackhi_epi64(v[0], v[1]), mins), shift);
        vector_t b = _mm256_srl_epi64(_mm256_sub_epi64(_mm256_unpackhi_epi64(v[2], v[3]), mins), shift);
        /* The lower halves of the lanes, in the order of the positions */
        vector_t leading = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88));
        _mm256_store_si256((vector_t *)(void *)(tags + i), _mm256_xor_si256(_mm256_slli_epi32(leading, POSITION_BITS), positions));
        positions = _mm256_add_epi32(positions, eight);
    }
    for (; i < size; i++) {
        uint32_t leading = (uint32_t)(((uint64_t)key_of(array[i]) - (uint64_t)min) >> unused);
        values[i] = array[i];
        tags[i] = (int32_t)((leading << POSITION_BITS | (uint32_t)i) ^ UINT32_C(1) << 31);
    }
    sort_tags(tags, size, array);
    bool different = all_different(tags, size);
    if (!different) {
        uint64_t change;
        follow_tags(array, values, tags, size, INTEGERS);
        if (type == INTEGERS && ascending_run(array, size) == size) return true;
        if (count_alike(tags, size) < size / 2 || !rows_need_order(array, size, &change)) return false;
        tag_rows(array, size, change, values, tags);
        sort_tags(tags, size, array);
        different = all_different(tags, size);
    }
    if (type == INTEGERS || !different) follow_tags(array, values, tags, size, INTEGERS);
    else if (type == UNSIGNED) follow_tags(array, values, tags, size, UNSIGNED);
    else follow_tags(array, values, tags, size, FLOATS);
    return different;
}
VECTOR_CODE static NOT_INLINE bool sort_by_tags(value_t *array, idx size, int64_t min, int unused, int type) {
    value_t values[TAGGED] __attribute__((aligned(32)));
    int32_t ANY_NUMBER tags[TAGGED] __attribute__((aligned(32)));
    return sort_with_tags(array, size, min, unused, type, values, tags);
}
#ifdef MORE_TAGS
VECTOR_CODE static NOT_INLINE bool sort_by_more_tags(value_t *array, idx size, int64_t min, int unused, int type) {
    value_t values[MORE_TAGGED] __attribute__((aligned(32)));
    int32_t ANY_NUMBER tags[MORE_TAGGED] __attribute__((aligned(32)));
    return sort_with_tags(array, size, min, unused, type, values, tags);
}
#endif

#include "../src/thundersort_rows_quicksort.h"
