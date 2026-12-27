/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Sorting with AVX-512 instructions, which handle 16 32-bit or eight 64-bit values at a time. Included by
 * thundersort.c for both, if it is compiled by the files in this folder.
 *
 * It works like thundersort_avx2.h, with vectors of twice the size. Lanes are selected by masks, so parts of
 * any size need no special case at their end. There is also a minimum of 64-bit integers here. So the networks
 * sort these as they are, without tags, and it does not matter how far they are apart.
 */
#include "avx512.h"

enum {
#ifdef THUNDERSORT_64
    LANES = 8,
#else
    LANES = 16,
#endif
    VECTOR_TINY = 4,           /* insertion sort is faster below this */
    VECTOR_SMALL = 32 * LANES, /* parts of this size are sorted by the networks */
    GROUP = 28 * LANES,        /* the wanted size of the small parts */
    MANY_GROUPS = 64,          /* so many of them are split in the middle, as their number hardly matters */
    FEW_CHECKS = 4096,         /* up to this size, checks for existing order take longer than they often save */
    MANY = 4096,               /* parts of this size are worth a sample */
    SAMPLE = 64,
    BUFFERED = 64 * LANES,     /* parts of this size are split with a buffer, larger ones in place */
    STEP = 8 * LANES,          /* values that are split at once in place */
    AHEAD = 32 * LANES,        /* distance of the values that are fetched early */
#ifdef THUNDERSORT_64
    NARROW = 512               /* parts of this size are worth being sorted as 32-bit values */
#endif
};

/* ----------------------------------------------------------------------------- operations on lanes */

/* From thundersort_avx512.c for keys with row numbers, and not visible outside of a shared library */
#define sort_tags thundersort_avx512_sort_tags
__attribute__((visibility("hidden"))) void sort_tags(int32_t ANY_NUMBER *tags, idx size, void *space);
#define sort_keys thundersort_avx512_sort_keys
__attribute__((visibility("hidden"))) void sort_keys(int64_t *keys);
#define sort_packed_values thundersort_avx512_packed
__attribute__((visibility("hidden"))) void sort_packed_values(int64_t *array, idx size);

VECTOR_INLINE vector_t load(const value_t *from) { return _mm512_loadu_si512((const void *)from); }
VECTOR_INLINE void store(value_t *to, vector_t v) { _mm512_storeu_si512((void *)to, v); }

#ifdef THUNDERSORT_64
typedef __mmask8 lanes_t;
VECTOR_INLINE vector_t fill(value_t value) { return _mm512_set1_epi64(value); }
VECTOR_INLINE lanes_t above(vector_t a, vector_t b) { return _mm512_cmpgt_epi64_mask(a, b); }
VECTOR_INLINE vector_t smaller(vector_t a, vector_t b) { return _mm512_min_epi64(a, b); }
VECTOR_INLINE vector_t larger(vector_t a, vector_t b) { return _mm512_max_epi64(a, b); }
/* The larger values in some lanes, and v in the others */
VECTOR_INLINE vector_t larger_in(vector_t v, lanes_t lanes, vector_t a, vector_t b) { return _mm512_mask_max_epi64(v, lanes, a, b); }
VECTOR_INLINE vector_t load_or_largest(const value_t *from, lanes_t lanes) { return _mm512_mask_loadu_epi64(fill(VALUE_MAX), lanes, (const void *)from); }
VECTOR_INLINE void store_lanes(value_t *to, lanes_t lanes, vector_t v) { _mm512_mask_storeu_epi64((void *)to, lanes, v); }
/* The lanes in the mask, without gaps between them */
VECTOR_INLINE vector_t gather(vector_t v, lanes_t lanes) { return _mm512_maskz_compress_epi64(lanes, v); }
#else
typedef __mmask16 lanes_t;
VECTOR_INLINE vector_t fill(value_t value) { return _mm512_set1_epi32(value); }
VECTOR_INLINE lanes_t above(vector_t a, vector_t b) { return _mm512_cmpgt_epi32_mask(a, b); }
VECTOR_INLINE vector_t smaller(vector_t a, vector_t b) { return _mm512_min_epi32(a, b); }
VECTOR_INLINE vector_t larger(vector_t a, vector_t b) { return _mm512_max_epi32(a, b); }
VECTOR_INLINE vector_t larger_in(vector_t v, lanes_t lanes, vector_t a, vector_t b) { return _mm512_mask_max_epi32(v, lanes, a, b); }
VECTOR_INLINE vector_t load_or_largest(const value_t *from, lanes_t lanes) { return _mm512_mask_loadu_epi32(fill(VALUE_MAX), lanes, (const void *)from); }
VECTOR_INLINE void store_lanes(value_t *to, lanes_t lanes, vector_t v) { _mm512_mask_storeu_epi32((void *)to, lanes, v); }
VECTOR_INLINE vector_t gather(vector_t v, lanes_t lanes) { return _mm512_maskz_compress_epi32(lanes, v); }
#endif

VECTOR_INLINE uint32_t lanes_set(lanes_t lanes) { return lanes; }
VECTOR_INLINE lanes_t first_lanes(idx count) { return (lanes_t)((UINT32_C(1) << min_idx(max_idx(count, 0), LANES)) - 1); }
VECTOR_INLINE vector_t lower(vector_t a, vector_t b) { return smaller(a, b); }
VECTOR_INLINE vector_t higher(vector_t a, vector_t b) { return larger(a, b); }

/* The networks get the values as they are. Their range is of no use for small parts. */
#define TOO_WIDE(range) ((void)(range), false)
#define RANGE_HELPS false

/* Up to half of any range */
VECTOR_INLINE uvalue_t share_of(uvalue_t range, double share) { return (uvalue_t)((double)range * share); }

VECTOR_INLINE vector_t enter(vector_t v, value_t min) { (void)min; return v; }
VECTOR_INLINE vector_t leave(vector_t v, value_t min) { (void)min; return v; }

/* Exchanges neighbouring groups of 4, 8, 16 or 32 bytes. */
VECTOR_INLINE vector_t exchange(vector_t v, const int bytes) {
    if (bytes == 4) return _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1);
    if (bytes == 8) return _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E);
    return bytes == 16 ? _mm512_shuffle_i32x4(v, v, 0xB1) : _mm512_shuffle_i32x4(v, v, 0x4E);
}

/* The lanes in reverse order within groups */
VECTOR_INLINE vector_t reverse_lanes(vector_t v, const int lanes) {
    if (lanes == 2) return exchange(v, sizeof(value_t));
#ifdef THUNDERSORT_64
    if (lanes == 4) return _mm512_permutex_epi64(v, 0x1B);
    return _mm512_permutexvar_epi64(_mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0), v);
#else
    if (lanes == 4) return _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x1B);
    if (lanes == 8) return _mm512_permutexvar_epi32(_mm512_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8), v);
    return _mm512_permutexvar_epi32(_mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), v);
#endif
}

/* The bits that are set in one of them, or in only one */
VECTOR_INLINE vector_t either(vector_t a, vector_t b) { return _mm512_or_si512(a, b); }
VECTOR_INLINE vector_t differences(vector_t a, vector_t b) { return _mm512_xor_si512(a, b); }

/* Turns numbers into values with the same order. */
VECTOR_INLINE vector_t vector_key(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm512_xor_si512(v, fill(VALUE_MIN));
#ifdef THUNDERSORT_64
    return _mm512_sub_epi64(_mm512_xor_si512(v, _mm512_srli_epi64(_mm512_srai_epi64(v, 63), 1)), fill((value_t)NANS));
#else
    return _mm512_sub_epi32(_mm512_xor_si512(v, _mm512_srli_epi32(_mm512_srai_epi32(v, 31), 1)), fill((value_t)NANS));
#endif
}

/* ---------------------------------------------------------------------------------- networks */

/* The upper half of each group of lanes with twice the given number */
#define UPPER(lanes) ((lanes_t)((lanes) == 1 ? 0xAAAA : (lanes) == 2 ? 0xCCCC : (lanes) == 4 ? 0xF0F0 : 0xFF00))

/* Orders the lanes that are paired by w, a permutation of v. */
VECTOR_INLINE vector_t order_lanes(vector_t v, vector_t w, const lanes_t upper) { return larger_in(smaller(v, w), upper, v, w); }

/* The steps for pairs of lanes at the given distance and all smaller ones */
VECTOR_INLINE vector_t merge_from(vector_t v, const int distance) {
    if (distance >= 8) v = order_lanes(v, exchange(v, 8 * sizeof(value_t)), UPPER(8));
    if (distance >= 4) v = order_lanes(v, exchange(v, 4 * sizeof(value_t)), UPPER(4));
    if (distance >= 2) v = order_lanes(v, exchange(v, 2 * sizeof(value_t)), UPPER(2));
    if (distance >= 1) v = order_lanes(v, exchange(v, sizeof(value_t)), UPPER(1));
    return v;
}

/* The last steps of the merges in thundersort_networks.h: groups of lanes with the second half in reverse order, */
VECTOR_INLINE vector_t merge_mirrored_lanes(vector_t v, const int lanes) {
    return merge_from(order_lanes(v, reverse_lanes(v, lanes), UPPER(lanes / 2)), lanes / 4);
}
/* and all lanes with both halves in the same order */
VECTOR_INLINE vector_t merge_lanes(vector_t v) { return merge_from(v, LANES / 2); }

#include "../src/thundersort_networks.h"
#undef ORDER
#undef UPPER

/*
 * Sorts more than (rows - 4) * LANES and at most rows * LANES values. Missing ones are replaced by the
 * largest value. No step depends on the number of values, so nothing has to be predicted.
 */
VECTOR_INLINE void sort_rows(value_t *to, const value_t *array, idx size, vector_t *v, const int rows) {
    const int full = rows > 4 ? rows - 4 : 0;
    _Pragma("GCC unroll 4") for (int i = 0; i < full; i++) v[i] = load(array + i * LANES);
    _Pragma("GCC unroll 4") for (int i = full; i < rows; i++) v[i] = load_or_largest(array + min_idx(i * LANES, size), first_lanes(size - i * LANES));
    if (rows == 2) sort_block_2(v, (const value_t *)v);
    else if (rows == 4) sort_block_4(v, (const value_t *)v);
    else sort_matrix((value_t *)v, (const value_t *)v, v, rows, 0);
    _Pragma("GCC unroll 4") for (int i = 0; i < full; i++) store(to + i * LANES, v[i]);
    _Pragma("GCC unroll 4") for (int i = full; i < rows; i++) store_lanes(to + min_idx(i * LANES, size), first_lanes(size - i * LANES), v[i]);
}

#define FOR_ROWS(rows) \
    VECTOR_CODE __attribute__((noinline)) static void sort_rows_##rows(value_t *to, const value_t *array, idx size) { \
        vector_t v[rows]; \
        sort_rows(to, array, size, v, rows); \
    }
FOR_ROWS(2) FOR_ROWS(4) FOR_ROWS(8) FOR_ROWS(12) FOR_ROWS(16) FOR_ROWS(20) FOR_ROWS(24) FOR_ROWS(28) FOR_ROWS(32)
#undef FOR_ROWS

/* Sorts at most VECTOR_SMALL values and puts them at the target, which may be the same place. The smallest one does not matter. */
VECTOR_CODE static NOT_INLINE void vector_small_sort(value_t *target, const value_t *array, idx size, value_t min) {
    (void)min;
    if (size <= 2 * LANES) {
        sort_rows_2(target, array, size);
        return;
    }
    switch ((size - 1) / (4 * LANES)) {
        case 0: sort_rows_4(target, array, size); break;
        case 1: sort_rows_8(target, array, size); break;
        case 2: sort_rows_12(target, array, size); break;
        case 3: sort_rows_16(target, array, size); break;
        case 4: sort_rows_20(target, array, size); break;
        case 5: sort_rows_24(target, array, size); break;
        case 6: sort_rows_28(target, array, size); break;
        default: sort_rows_32(target, array, size);
    }
}

/* -------------------------------------------------------------------------------- splitting */

/*
 * Splits a vector: lanes below the bound go to the front, the others to the back. Both sides together grow
 * by LANES values each time, so only those in front have to be counted: the caller moves the back by LANES,
 * and the place there follows from the count. Returns the new count.
 */
#ifdef THUNDERSORT_64
#define FOUR(mask) LANES_FIRST(mask), LANES_FIRST((mask) + 1), LANES_FIRST((mask) + 2), LANES_FIRST((mask) + 3)
#define SIXTEEN(mask) FOUR(mask), FOUR((mask) + 4), FOUR((mask) + 8), FOUR((mask) + 12)
#define SIXTY_FOUR(mask) SIXTEEN(mask), SIXTEEN((mask) + 16), SIXTEEN((mask) + 32), SIXTEEN((mask) + 48)
static const uint32_t lanes_first[256] = {SIXTY_FOUR(0), SIXTY_FOUR(64), SIXTY_FOUR(128), SIXTY_FOUR(192)};
#undef SIXTY_FOUR
#undef SIXTEEN
#undef FOUR

VECTOR_INLINE idx split_vector(value_t *front, value_t *back, idx count, vector_t v, vector_t bound) {
    /* All lanes are stored on both sides, in an order in which the next vector overwrites the wrong ones. */
    const uint32_t below = lanes_set(above(bound, v));
    v = in_order(v, lanes_first[below]);
    store(front + count, v);
    store(back + count, v);
    return count + _mm_popcnt_u32(below);
}
#else
VECTOR_INLINE idx split_vector(value_t *front, value_t *back, idx count, vector_t v, vector_t bound) {
    /* The next vector overwrites the lanes that are too many in front. */
    const lanes_t below = above(bound, v);
    const int found = (int)_mm_popcnt_u32(below);
    store(front + count, gather(v, below));
    store_lanes(back + count + found, (lanes_t)(UINT32_C(0xFFFF) >> found), gather(v, (lanes_t)~below));
    return count + found;
}
#endif

/*
 * Moves the values up to the pivot, which is less than VALUE_MAX, to the front of the array and returns
 * their number. This is for at most BUFFERED values: the greater ones are collected in a buffer.
 */
VECTOR_CODE static NOT_INLINE idx partition_buffered(value_t *array, idx size, value_t pivot) {
    value_t buffer[BUFFERED + LANES];
    const vector_t bound = fill(pivot + 1);
    idx i = 0, low = 0;
    _Pragma("GCC unroll 4") for (; i <= size - LANES; i += LANES) {
        vector_t v = load(array + i);
        const lanes_t below = above(bound, v);
        store(buffer + i - low, gather(v, (lanes_t)~below));
        store(array + low, gather(v, below));
        low += (idx)_mm_popcnt_u32(below);
    }
    const lanes_t used = first_lanes(size - i);
    vector_t v = load_or_largest(array + i, used);
    const lanes_t below = above(bound, v);
    const idx found = (idx)_mm_popcnt_u32(below);
    store(buffer + i - low, gather(v, (lanes_t)(used & ~below)));
    store_lanes(array + low, first_lanes(found), gather(v, below));
    low += found;
    for (i = 0; i <= size - low - LANES; i += LANES) store(array + low + i, load(buffer + i));
    store_lanes(array + low + i, first_lanes(size - low - i), load(buffer + i));
    return low;
}

#ifdef THUNDERSORT_64
/* --------------------------------------------------------------------------- narrow values */

/*
 * Sorts values that are less than 2^32 above min as 32-bit values, for which twice as many fit into the
 * caches and the vectors. They are moved to the first half of the array for that. All accesses here may
 * have any type, so the compiler keeps their order to those of the 32-bit values in the other sort.
 */
VECTOR_CODE static void sort_narrow(value_t *array, idx size, value_t min) {
    const uvalue_t base = (uvalue_t)min + (UINT64_C(1) << 31);
    const vector_t bases = fill((value_t)base);
    char *bytes = (char *)array;
    idx i = 0;
    for (; i <= size - LANES; i += LANES)
        _mm256_storeu_si256((__m256i *)(void *)(bytes + 4 * i), _mm512_cvtepi64_epi32(_mm512_sub_epi64(load(array + i), bases)));
    for (; i < size; i++) {
        int32_t narrow = (int32_t)((uvalue_t)array[i] - base);
        memcpy(bytes + 4 * i, &narrow, sizeof(narrow));
    }
    thundersort((void *)array, (size_t)size);
    for (i = size; i % LANES > 0; ) {
        int32_t narrow;
        i--;
        memcpy(&narrow, bytes + 4 * i, sizeof(narrow));
        value_t value = (value_t)(base + (uvalue_t)narrow);
        memcpy(bytes + 8 * i, &value, sizeof(value));
    }
    while (i > 0) {
        i -= LANES;
        store(array + i, _mm512_add_epi64(_mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(void *)(bytes + 4 * i))), bases));
    }
}
#endif

#include "../src/thundersort_quicksort.h"
