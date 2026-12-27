/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Sorting with AVX2 instructions, which handle eight 32-bit or four 64-bit values at a time. Included
 * by thundersort.c for both, which uses it if the processor has these instructions.
 *
 * Large parts are split around a pivot, as in quicksort. Small ones are sorted by networks, without any
 * branch that depends on the data. The bounds of the values in a part follow from the pivots. They help in
 * three ways: if the values are spread evenly, the next pivot follows from them. 64-bit values are sorted
 * as 32-bit values as soon as their bounds allow it. And small parts of them are sorted by 32-bit tags.
 */
#include <immintrin.h>

#define VECTOR_CODE __attribute__((target("avx2,popcnt")))
#define VECTOR_INLINE static inline __attribute__((always_inline, target("avx2,popcnt")))

enum {
#ifdef THUNDERSORT_64
    LANES = 4,
#else
    LANES = 8,
#endif
    VECTOR_TINY = 4,           /* insertion sort is faster below this */
    VECTOR_SMALL = 32 * LANES, /* parts of this size are sorted by the networks */
    GROUP = 224,               /* the wanted size of the small parts */
    MANY_GROUPS = 64,          /* so many of them are split in the middle, as their number hardly matters */
    FEW_CHECKS = 4096,         /* up to this size, checks for existing order take longer than they often save */
    MANY = 4096,               /* parts of this size are worth a sample */
    SAMPLE = 64,
    BUFFERED = 256,            /* parts of this size are split with a buffer, larger ones in place */
    STEP = 8 * LANES,          /* values that are split at once in place */
    AHEAD = 64 * LANES,        /* distance of the values that are fetched early */
    LEAST_GROUP = 96,          /* the least size that is wanted when a part is split into many, */
    DEEP = 2,                  /* with a smaller buffer below so many calls, */
    DEEPEST = 12,              /* and only in two below so many */
#ifdef THUNDERSORT_64
    NARROW = 512               /* parts of this size are worth being sorted as 32-bit values */
#endif
};

#ifdef THUNDERSORT_64
#define WORTH_PARTS LARGE      /* Parts of this size are split into many at once, */
#define WORTH_SAMPLE 10000000  /* or of this size if a sample is needed for it. */
#endif

/* ----------------------------------------------------------------------------- operations on lanes */

typedef __m256i vector_t, row_t;

/* From thundersort.c for thundersort64.c, and not visible outside of a shared library */
#define sort_tags thundersort_sort_tags
__attribute__((visibility("hidden"))) void sort_tags(int32_t ANY_NUMBER *tags, idx size, void *space);
#define sort_keys thundersort_sort_keys
__attribute__((visibility("hidden"))) void sort_keys(int64_t *keys);
#define sort_packed_values thundersort_packed
__attribute__((visibility("hidden"))) void sort_packed_values(int64_t *array, idx size);

VECTOR_INLINE vector_t load(const value_t *from) { return _mm256_loadu_si256((const vector_t *)from); }
VECTOR_INLINE void store(value_t *to, vector_t v) { _mm256_storeu_si256((vector_t *)to, v); }

/* Whether the networks need the range of the values */
#define RANGE_HELPS (sizeof(value_t) == 8)

/* Up to half of a range that is less than 2^63. Conversions of larger numbers would take longer here. */
static inline uvalue_t share_of(uvalue_t range, double share) { return (uvalue_t)(int64_t)((double)(int64_t)range * share); }

#ifdef THUNDERSORT_64
VECTOR_INLINE vector_t fill(value_t value) { return _mm256_set1_epi64x(value); }
VECTOR_INLINE vector_t above(vector_t a, vector_t b) { return _mm256_cmpgt_epi64(a, b); }
VECTOR_INLINE uint32_t lanes_set(vector_t v) { return (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(v)); }
VECTOR_INLINE vector_t first_lanes(idx count) { return above(fill(count), _mm256_setr_epi64x(0, 1, 2, 3)); }
VECTOR_INLINE vector_t load_lanes(const value_t *from, vector_t lanes) {
    return _mm256_maskload_epi64((const long long *)from, lanes);
}
VECTOR_INLINE void store_lanes(value_t *to, vector_t lanes, vector_t v) { _mm256_maskstore_epi64((long long *)to, lanes, v); }
VECTOR_INLINE vector_t lower(vector_t a, vector_t b) { return _mm256_blendv_epi8(a, b, above(a, b)); }
VECTOR_INLINE vector_t higher(vector_t a, vector_t b) { return _mm256_blendv_epi8(b, a, above(a, b)); }

/*
 * There is no minimum of 64-bit integers in AVX2, and a comparison and two selections take several times
 * as long. But there is one of 64-bit floating-point numbers, and the bits of positive ones have the
 * same order as integers. So the networks get the values with a constant added that makes all of them
 * positive normal numbers. Others would be a risk: zeros and NaNs can be lost, and denormal numbers are
 * the same as zero in some programs. There are NORMALS positive ones, so the largest and the smallest
 * value must be less than this apart. Infinity fills the lanes without a value.
 */
#define FIRST_NORMAL UINT64_C(0x0010000000000000)
#define NORMALS UINT64_C(0x7FE0000000000000)
#define LARGEST ((value_t)(FIRST_NORMAL + NORMALS))
#define TOO_WIDE(range) ((range) >= NORMALS)
#define SAME_VALUES false

VECTOR_INLINE vector_t enter(vector_t v, value_t min) {
    return _mm256_add_epi64(v, fill((value_t)(FIRST_NORMAL - (uvalue_t)min)));
}
VECTOR_INLINE vector_t leave(vector_t v, value_t min) {
    return _mm256_sub_epi64(v, fill((value_t)(FIRST_NORMAL - (uvalue_t)min)));
}
VECTOR_INLINE vector_t smaller(vector_t a, vector_t b) {
    return _mm256_castpd_si256(_mm256_min_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
}
VECTOR_INLINE vector_t larger(vector_t a, vector_t b) {
    return _mm256_castpd_si256(_mm256_max_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b)));
}
#define SELECT_LANES(a, b, mask) \
    _mm256_castpd_si256(_mm256_blend_pd(_mm256_castsi256_pd(a), _mm256_castsi256_pd(b), (mask) & 0xF))

/* The lanes in reverse order within groups of 2 or 4 */
VECTOR_INLINE vector_t reverse_2(vector_t v) { return _mm256_castpd_si256(_mm256_permute_pd(_mm256_castsi256_pd(v), 0x5)); }
VECTOR_INLINE vector_t reverse_4(vector_t v) { return _mm256_permute4x64_epi64(v, 0x1B); }
#else
VECTOR_INLINE vector_t fill(value_t value) { return _mm256_set1_epi32(value); }
VECTOR_INLINE vector_t above(vector_t a, vector_t b) { return _mm256_cmpgt_epi32(a, b); }
VECTOR_INLINE uint32_t lanes_set(vector_t v) { return (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(v)); }
VECTOR_INLINE vector_t first_lanes(idx count) { return above(fill((int)count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)); }
VECTOR_INLINE vector_t load_lanes(const value_t *from, vector_t lanes) { return _mm256_maskload_epi32(from, lanes); }
VECTOR_INLINE void store_lanes(value_t *to, vector_t lanes, vector_t v) { _mm256_maskstore_epi32(to, lanes, v); }
VECTOR_INLINE vector_t lower(vector_t a, vector_t b) { return _mm256_min_epi32(a, b); }
VECTOR_INLINE vector_t higher(vector_t a, vector_t b) { return _mm256_max_epi32(a, b); }

/* The networks get the values as they are. */
#define SAME_VALUES true
#define LARGEST INT32_MAX
#define TOO_WIDE(range) ((void)(range), false)
VECTOR_INLINE vector_t enter(vector_t v, value_t min) { (void)min; return v; }
VECTOR_INLINE vector_t leave(vector_t v, value_t min) { (void)min; return v; }
VECTOR_INLINE vector_t smaller(vector_t a, vector_t b) { return _mm256_min_epi32(a, b); }
VECTOR_INLINE vector_t larger(vector_t a, vector_t b) { return _mm256_max_epi32(a, b); }
#define SELECT_LANES(a, b, mask) _mm256_blend_epi32(a, b, mask)

/* The lanes in reverse order within groups of 2, 4 or 8 */
VECTOR_INLINE vector_t reverse_2(vector_t v) { return _mm256_shuffle_epi32(v, 0xB1); }
VECTOR_INLINE vector_t reverse_4(vector_t v) { return _mm256_shuffle_epi32(v, 0x1B); }
VECTOR_INLINE vector_t reverse_8(vector_t v) {
    return _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
}
#endif

#ifdef THUNDERSORT_64
/*
 * Whether the networks can compare these floating-point numbers as they are: none is a NaN, a denormal
 * number or -0.0.
 */
VECTOR_CODE static bool all_regular(const value_t *array, idx size) {
    vector_t irregular = _mm256_setzero_si256();
    const vector_t exponent = fill(INT64_C(0x7FF0000000000000)), zero = _mm256_setzero_si256();
    for (idx i = 0; i < size; i += LANES) {
        /* Zeros fill the lanes after the end. */
        vector_t v = i + LANES <= size ? load(array + i) : load_lanes(array + i, first_lanes(size - i));
        vector_t magnitude = _mm256_andnot_si256(fill(INT64_MIN), v), small = _mm256_cmpeq_epi64(_mm256_and_si256(v, exponent), zero);
        irregular = _mm256_or_si256(irregular, _mm256_or_si256(above(magnitude, exponent), _mm256_andnot_si256(_mm256_cmpeq_epi64(v, zero), small)));
    }
    return _mm256_testz_si256(irregular, irregular);
}
#endif

/* The bits that are set in one of them, or in only one */
VECTOR_INLINE vector_t either(vector_t a, vector_t b) { return _mm256_or_si256(a, b); }
VECTOR_INLINE vector_t differences(vector_t a, vector_t b) { return _mm256_xor_si256(a, b); }

/* Turns numbers into values with the same order. */
VECTOR_INLINE vector_t vector_key(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm256_xor_si256(v, fill(VALUE_MIN));
#ifdef THUNDERSORT_64
    vector_t others = _mm256_srli_epi64(above(_mm256_setzero_si256(), v), 1);
    return _mm256_sub_epi64(_mm256_xor_si256(v, others), fill((value_t)NANS));
#else
    vector_t others = _mm256_srli_epi32(_mm256_srai_epi32(v, 31), 1);
    return _mm256_sub_epi32(_mm256_xor_si256(v, others), fill((value_t)NANS));
#endif
}

/* ---------------------------------------------------------------------------------- networks */

/* Orders the lanes of v that are paired by w, a permutation of v. The mask selects the upper lanes. */
#define ORDER_LANES(v, w, mask) do { \
        vector_t other = w; \
        v = SELECT_LANES(smaller(v, other), larger(v, other), mask); \
    } while (0)

/* The last steps of the merges in thundersort_networks.h: groups of lanes with the second half in reverse order, */
VECTOR_INLINE vector_t merge_mirrored_lanes(vector_t v, const int lanes) {
#ifndef THUNDERSORT_64
    if (lanes == 8) {
        ORDER_LANES(v, reverse_8(v), 0xF0);
        ORDER_LANES(v, _mm256_shuffle_epi32(v, 0x4E), 0xCC);
    }
#endif
    if (lanes == 4) ORDER_LANES(v, reverse_4(v), 0xCC);
    ORDER_LANES(v, reverse_2(v), 0xAA);
    return v;
}
/* and all lanes with both halves in the same order */
VECTOR_INLINE vector_t merge_lanes(vector_t v) {
#ifdef THUNDERSORT_64
    ORDER_LANES(v, _mm256_permute4x64_epi64(v, 0x4E), 0xCC);
#else
    ORDER_LANES(v, _mm256_permute2x128_si256(v, v, 0x01), 0xF0);
    ORDER_LANES(v, _mm256_shuffle_epi32(v, 0x4E), 0xCC);
#endif
    ORDER_LANES(v, reverse_2(v), 0xAA);
    return v;
}
#undef ORDER_LANES

#ifndef THUNDERSORT_64
/*
 * Two rows at once: orders the lanes at a distance of 1, 2 or 4 within each of them. One comparison of two vectors
 * is enough, because each gets half of the lanes from both rows. After that, a has the smaller values of both rows
 * and b the larger ones, and the lanes at this distance are those of the two rows.
 */
#define PAIRED_ROWS
VECTOR_INLINE void order_paired(vector_t *a, vector_t *b, const int distance) {
    vector_t v = _mm256_blend_epi32(*a, *b, 0xAA), w;
    if (distance == 1) {
        w = _mm256_shuffle_epi32(_mm256_blend_epi32(*a, *b, 0x55), 0xB1);
    } else if (distance == 2) {
        v = _mm256_blend_epi32(*a, *b, 0xCC);
        w = _mm256_alignr_epi8(*b, *a, 8);
    } else {
        v = _mm256_blend_epi32(*a, *b, 0xF0);
        w = _mm256_permute2x128_si256(*a, *b, 0x21);
    }
    *a = smaller(v, w);
    *b = larger(v, w);
}
/* The end of a merge of columns, whose last step was the one between these rows */
VECTOR_INLINE void merge_paired_columns(vector_t *a, vector_t *b, const int lanes) {
    order_paired(a, b, 1);
    if (lanes >= 4) order_paired(a, b, 2);
    if (lanes >= 8) order_paired(a, b, 4);
}
/* After all columns are merged, this puts the values of each row together, in the order 0, 4, 1, 5, 2, 6, 3, 7. */
VECTOR_INLINE void part_rows(vector_t *a, vector_t *b) {
    const __m256 v = _mm256_castsi256_ps(*a), w = _mm256_castsi256_ps(*b);
    *a = _mm256_castps_si256(_mm256_shuffle_ps(v, w, 0x88));
    *b = _mm256_castps_si256(_mm256_shuffle_ps(v, w, 0xDD));
}
VECTOR_INLINE vector_t order_row(vector_t v) { return _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7)); }
/* The last steps of a merge of rows that begin with this order. After them the lanes of both have the usual one. */
VECTOR_INLINE void merge_paired_rows(vector_t *a, vector_t *b) {
    order_paired(a, b, 1);
    order_paired(a, b, 4);
    order_paired(a, b, 2);
    const vector_t v = *a, w = *b;
    *a = _mm256_blend_epi32(v, _mm256_slli_epi64(w, 32), 0xAA);
    *b = _mm256_blend_epi32(_mm256_srli_epi64(v, 32), w, 0xAA);
}
#endif

/* The lanes in reverse order within groups */
VECTOR_INLINE vector_t reverse_lanes(vector_t v, const int lanes) {
#ifndef THUNDERSORT_64
    if (lanes == 8) return reverse_8(v);
#endif
    return lanes == 2 ? reverse_2(v) : reverse_4(v);
}

#define TWO_STEPS_AT_ONCE /* in a merge of blocks, which saves loads and stores */
#include "../src/thundersort_networks.h"

/*
 * Sorts more than (rows - 4) * LANES and at most rows * LANES values. Missing ones are replaced by the
 * largest value. No step depends on the number of values, so nothing has to be predicted.
 */
VECTOR_INLINE void sort_rows(value_t *to, const value_t *array, idx size, value_t min, const int rows) {
    vector_t v[VECTOR_SMALL / LANES];
    /* Without a change of the values, the first rows need no copy. The last ones that are stored need the eight before. */
    const int read = SAME_VALUES && rows > 16 ? 16 : 0, written = read ? (rows - 8) / 8 * 8 : 0;
    _Pragma("GCC unroll 4") for (int i = read; i < rows - 4; i++) v[i] = enter(load(array + i * LANES), min);
    _Pragma("GCC unroll 4") for (int i = rows - 4; i < rows; i++) {
        vector_t used = first_lanes(size - i * LANES);
        const value_t *from = array + min_idx(i * LANES, size);
        v[i] = _mm256_blendv_epi8(fill(LARGEST), enter(load_lanes(from, used), min), used);
    }
    sort_matrix(to, read ? array : (const value_t *)v, v, rows, written);
    _Pragma("GCC unroll 4") for (int i = written; i < rows - 4; i++) store(to + i * LANES, leave(v[i], min));
    /* The last four rows overlap the ones before. */
    _Pragma("GCC unroll 4") for (int i = 1; i <= 4; i++)
        store(to + size - i * LANES, leave(load((const value_t *)v + size - i * LANES), min));
}

#define FOR_ROWS(rows) \
    VECTOR_CODE __attribute__((noinline)) static void sort_rows_##rows(value_t *to, const value_t *array, idx size, value_t min) { \
        sort_rows(to, array, size, min, rows); \
    }
FOR_ROWS(8) FOR_ROWS(12) FOR_ROWS(16) FOR_ROWS(20) FOR_ROWS(24) FOR_ROWS(28) FOR_ROWS(32)
#undef FOR_ROWS

#ifndef THUNDERSORT_64
/* The same for more than 4 * LANES values that are the only ones in the rows, so they stay at their place. */
#define SORTS_WHOLE_ROWS
#define FOR_ROWS(rows) \
    VECTOR_CODE __attribute__((noinline)) static void sort_whole_rows_##rows(value_t *array) { \
        sort_matrix(array, array, (vector_t *)(void *)array, rows, 0); \
    }
FOR_ROWS(8) FOR_ROWS(12) FOR_ROWS(16) FOR_ROWS(20) FOR_ROWS(24) FOR_ROWS(28) FOR_ROWS(32)
#undef FOR_ROWS
VECTOR_CODE static void sort_whole_rows(value_t *array, idx size) {
    const int rows = (int)((size + 4 * LANES - 1) / (4 * LANES)) * 4;
    for (idx i = size; i < rows * LANES; i++) array[i] = LARGEST;
    switch (rows) {
        case 8: sort_whole_rows_8(array); break;
        case 12: sort_whole_rows_12(array); break;
        case 16: sort_whole_rows_16(array); break;
        case 20: sort_whole_rows_20(array); break;
        case 24: sort_whole_rows_24(array); break;
        case 28: sort_whole_rows_28(array); break;
        default: sort_whole_rows_32(array);
    }
}
#endif

/*
 * Sorts at most VECTOR_SMALL values and puts them at the target, which may be the same place. None of
 * them is below min. 64-bit values must be less than NORMALS above it.
 */
VECTOR_CODE static NOT_INLINE void vector_small_sort(value_t *target, const value_t *array, idx size, value_t min) {
    if (size <= 4 * LANES) {
        vector_t v[4], used[4];
        const int rows = size <= 2 * LANES ? 2 : 4;
        for (int i = 0; i < rows; i++) {
            used[i] = first_lanes(size - i * LANES);
            v[i] = _mm256_blendv_epi8(fill(LARGEST), enter(load_lanes(array + min_idx(i * LANES, size), used[i]), min), used[i]);
        }
        if (rows == 2) sort_block_2(v, (const value_t *)v);
        else sort_block_4(v, (const value_t *)v);
        for (int i = 0; i < rows; i++) store_lanes(target + min_idx(i * LANES, size), used[i], leave(v[i], min));
        return;
    }
    switch ((size - 1) / (4 * LANES)) {
        case 1: sort_rows_8(target, array, size, min); break;
        case 2: sort_rows_12(target, array, size, min); break;
        case 3: sort_rows_16(target, array, size, min); break;
        case 4: sort_rows_20(target, array, size, min); break;
        case 5: sort_rows_24(target, array, size, min); break;
        case 6: sort_rows_28(target, array, size, min); break;
        default: sort_rows_32(target, array, size, min);
    }
}
#undef ORDER

/* -------------------------------------------------------------------------------- splitting */

#ifdef THUNDERSORT_64
/* For each set of lanes, the order that puts these lanes first and the others last, as pairs of 32-bit lanes. */
static const uint32_t lanes_first[16][8] __attribute__((aligned(32))) = {
    {0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {2, 3, 0, 1, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {4, 5, 0, 1, 2, 3, 6, 7},
    {0, 1, 4, 5, 2, 3, 6, 7},
    {2, 3, 4, 5, 0, 1, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7},
    {6, 7, 0, 1, 2, 3, 4, 5},
    {0, 1, 6, 7, 2, 3, 4, 5},
    {2, 3, 6, 7, 0, 1, 4, 5},
    {0, 1, 2, 3, 6, 7, 4, 5},
    {4, 5, 6, 7, 0, 1, 2, 3},
    {0, 1, 4, 5, 6, 7, 2, 3},
    {2, 3, 4, 5, 6, 7, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7}
};

/* Moves the lanes that are set in the mask before the others. */
VECTOR_INLINE vector_t move_first(vector_t v, uint64_t mask) {
    return _mm256_permutevar8x32_epi32(v, _mm256_load_si256((const vector_t *)(const void *)lanes_first[mask]));
}
#else
/*
 * For each set of lanes, the order that puts these lanes first and the others last, four bits for each
 * lane. Only the lowest three bits of each lane count in a permutation, so shifting is enough.
 */
static const uint32_t lanes_first[256] = {
    0x76543210, 0x76543210, 0x76543201, 0x76543210, 0x76543102, 0x76543120, 0x76543021, 0x76543210,
    0x76542103, 0x76542130, 0x76542031, 0x76542310, 0x76541032, 0x76541320, 0x76540321, 0x76543210,
    0x76532104, 0x76532140, 0x76532041, 0x76532410, 0x76531042, 0x76531420, 0x76530421, 0x76534210,
    0x76521043, 0x76521430, 0x76520431, 0x76524310, 0x76510432, 0x76514320, 0x76504321, 0x76543210,
    0x76432105, 0x76432150, 0x76432051, 0x76432510, 0x76431052, 0x76431520, 0x76430521, 0x76435210,
    0x76421053, 0x76421530, 0x76420531, 0x76425310, 0x76410532, 0x76415320, 0x76405321, 0x76453210,
    0x76321054, 0x76321540, 0x76320541, 0x76325410, 0x76310542, 0x76315420, 0x76305421, 0x76354210,
    0x76210543, 0x76215430, 0x76205431, 0x76254310, 0x76105432, 0x76154320, 0x76054321, 0x76543210,
    0x75432106, 0x75432160, 0x75432061, 0x75432610, 0x75431062, 0x75431620, 0x75430621, 0x75436210,
    0x75421063, 0x75421630, 0x75420631, 0x75426310, 0x75410632, 0x75416320, 0x75406321, 0x75463210,
    0x75321064, 0x75321640, 0x75320641, 0x75326410, 0x75310642, 0x75316420, 0x75306421, 0x75364210,
    0x75210643, 0x75216430, 0x75206431, 0x75264310, 0x75106432, 0x75164320, 0x75064321, 0x75643210,
    0x74321065, 0x74321650, 0x74320651, 0x74326510, 0x74310652, 0x74316520, 0x74306521, 0x74365210,
    0x74210653, 0x74216530, 0x74206531, 0x74265310, 0x74106532, 0x74165320, 0x74065321, 0x74653210,
    0x73210654, 0x73216540, 0x73206541, 0x73265410, 0x73106542, 0x73165420, 0x73065421, 0x73654210,
    0x72106543, 0x72165430, 0x72065431, 0x72654310, 0x71065432, 0x71654320, 0x70654321, 0x76543210,
    0x65432107, 0x65432170, 0x65432071, 0x65432710, 0x65431072, 0x65431720, 0x65430721, 0x65437210,
    0x65421073, 0x65421730, 0x65420731, 0x65427310, 0x65410732, 0x65417320, 0x65407321, 0x65473210,
    0x65321074, 0x65321740, 0x65320741, 0x65327410, 0x65310742, 0x65317420, 0x65307421, 0x65374210,
    0x65210743, 0x65217430, 0x65207431, 0x65274310, 0x65107432, 0x65174320, 0x65074321, 0x65743210,
    0x64321075, 0x64321750, 0x64320751, 0x64327510, 0x64310752, 0x64317520, 0x64307521, 0x64375210,
    0x64210753, 0x64217530, 0x64207531, 0x64275310, 0x64107532, 0x64175320, 0x64075321, 0x64753210,
    0x63210754, 0x63217540, 0x63207541, 0x63275410, 0x63107542, 0x63175420, 0x63075421, 0x63754210,
    0x62107543, 0x62175430, 0x62075431, 0x62754310, 0x61075432, 0x61754320, 0x60754321, 0x67543210,
    0x54321076, 0x54321760, 0x54320761, 0x54327610, 0x54310762, 0x54317620, 0x54307621, 0x54376210,
    0x54210763, 0x54217630, 0x54207631, 0x54276310, 0x54107632, 0x54176320, 0x54076321, 0x54763210,
    0x53210764, 0x53217640, 0x53207641, 0x53276410, 0x53107642, 0x53176420, 0x53076421, 0x53764210,
    0x52107643, 0x52176430, 0x52076431, 0x52764310, 0x51076432, 0x51764320, 0x50764321, 0x57643210,
    0x43210765, 0x43217650, 0x43207651, 0x43276510, 0x43107652, 0x43176520, 0x43076521, 0x43765210,
    0x42107653, 0x42176530, 0x42076531, 0x42765310, 0x41076532, 0x41765320, 0x40765321, 0x47653210,
    0x32107654, 0x32176540, 0x32076541, 0x32765410, 0x31076542, 0x31765420, 0x30765421, 0x37654210,
    0x21076543, 0x21765430, 0x20765431, 0x27654310, 0x10765432, 0x17654320, 0x07654321, 0x76543210
};

/* Moves the lanes that are set in the mask before the others. */
VECTOR_INLINE vector_t move_first(vector_t v, uint64_t mask) {
    vector_t order = _mm256_srlv_epi32(_mm256_set1_epi32((int)lanes_first[mask]),
                                       _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    return _mm256_permutevar8x32_epi32(v, order);
}
#endif

/*
 * Splits a vector: lanes below the bound go to the front, the others to the back. All lanes are stored on
 * both sides, in an order in which the next vector overwrites the wrong ones. Both sides together grow by
 * LANES values each time, so only those in front have to be counted: the caller moves the back by LANES,
 * and the place there follows from the count. Returns the new count.
 */
VECTOR_INLINE idx split_vector(value_t *front, value_t *back, idx count, vector_t v, vector_t bound) {
    uint64_t mask = lanes_set(above(bound, v));
    v = move_first(v, mask);
    store(front + count, v);
    store(back + count, v);
    return count + _mm_popcnt_u64(mask);
}

/*
 * Moves the values up to the pivot, which is less than VALUE_MAX, to the front of the array and returns
 * their number. This is for at most BUFFERED values: the greater ones are collected in a buffer.
 */
VECTOR_CODE static NOT_INLINE idx partition_buffered(value_t *array, idx size, value_t pivot) {
    value_t buffer[BUFFERED + LANES], *end = buffer + size + LANES;
    const vector_t bound = fill(pivot + 1);
    idx i = 0, low = 0;
    for (; i <= size - 4 * LANES; i += 4 * LANES)
        _Pragma("GCC unroll 4") for (int j = 0; j < 4 * LANES; j += LANES)
            low = split_vector(array, buffer + size - i - j, low, load(array + i + j), bound);
    for (; i <= size - LANES; i += LANES) low = split_vector(array, buffer + size - i, low, load(array + i), bound);

    /* The last few values all go into the buffer, the smaller ones in front of the others. */
    vector_t used = first_lanes(size - i), v = load_lanes(array + i, used);
    const uint64_t all = (1u << LANES) - 1, below = lanes_set(_mm256_and_si256(above(bound, v), used));
    const uint64_t others = lanes_set(used) & ~below;
    value_t *high = end - (i - low);
    store(high - LANES, move_first(v, all & ~others));
    high -= _mm_popcnt_u64(others);
    store(high - LANES, move_first(v, all & ~below));
    high -= _mm_popcnt_u64(below);

    idx count = end - high;
    if (count < LANES) {
        copy(array + low, high, count);
    } else {
        for (idx j = 0; j < count - LANES; j += LANES) store(array + low + j, load(high + j));
        store(array + size - LANES, load(end - LANES));
    }
    return low + _mm_popcnt_u64(below);
}

#ifdef THUNDERSORT_64
/* --------------------------------------------------------------------------- narrow values */

/*
 * Sorts values that are less than 2^32 above min as 32-bit values, for which twice as many fit into the
 * caches and the vectors. They are moved to the first half of the array for that. All accesses here may
 * have any type, so the compiler keeps their order to those of the 32-bit values in thundersort.
 */
VECTOR_CODE static NOT_INLINE void sort_narrow(value_t *array, idx size, value_t min) {
    const uvalue_t base = (uvalue_t)min + (UINT64_C(1) << 31);
    const vector_t bases = fill((value_t)base);
    char *bytes = (char *)array;
    idx i = 0;
    for (; i <= size - 8; i += 8) {
        __m256 a = _mm256_castsi256_ps(_mm256_sub_epi64(load(array + i), bases));
        __m256 b = _mm256_castsi256_ps(_mm256_sub_epi64(load(array + i + 4), bases));
        _mm256_storeu_ps((float *)(void *)(bytes + 4 * i), _mm256_shuffle_ps(a, b, 0x88));
    }
    for (; i < size; i++) {
        int32_t narrow = (int32_t)((uvalue_t)array[i] - base);
        memcpy(bytes + 4 * i, &narrow, sizeof(narrow));
    }
    thundersort((int *)(void *)array, (size_t)size);
    for (i = size; i % 8 > 0; ) {
        int32_t narrow;
        i--;
        memcpy(&narrow, bytes + 4 * i, sizeof(narrow));
        value_t value = (value_t)(base + (uvalue_t)narrow);
        memcpy(bytes + 8 * i, &value, sizeof(value));
    }
    while (i > 0) {
        i -= 8;
        vector_t eight = _mm256_loadu_si256((const vector_t *)(void *)(bytes + 4 * i));
        store(array + i, _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(eight)), bases));
        store(array + i + 4, _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_extracti128_si256(eight, 1)), bases));
    }
}

/* ------------------------------------------------------------------------------------ tags */

/*
 * Small parts are sorted by 32-bit tags, for which there are twice as many lanes. A tag has the leading
 * bits of the distance to the smallest value and the position of the value. The values then follow their
 * tags. Those with the same leading bits stay in the order they had.
 */
#define THUNDERSORT_TAGS
enum { TAGGED = 256, FEW_TAGGED = 24, POSITION_BITS = 8, LEADING_BITS = 32 - POSITION_BITS, FEW_ALIKE = 32 };
enum { NOT_SORTED, SORTED, SORTED_NUMBERS };


/* Turns values back into the numbers they stand for. */
VECTOR_INLINE vector_t vector_number(vector_t v, const int type) {
    if (type == INTEGERS) return v;
    if (type == UNSIGNED) return _mm256_xor_si256(v, fill(VALUE_MIN));
    v = _mm256_add_epi64(v, fill((value_t)NANS));
    return _mm256_xor_si256(v, _mm256_srli_epi64(above(_mm256_setzero_si256(), v), 1));
}

/* Puts numbers at the target in the order of the tags of their values. */
VECTOR_INLINE vector_t four_tagged(const value_t *values, const int32_t ANY_NUMBER *tags) {
#define TAGGED_VALUE(i) ((const double *)(const void *)(values + (uint32_t)tags[i] % TAGGED))
    __m128d a = _mm_loadh_pd(_mm_load_sd(TAGGED_VALUE(0)), TAGGED_VALUE(1));
    __m128d b = _mm_loadh_pd(_mm_load_sd(TAGGED_VALUE(2)), TAGGED_VALUE(3));
#undef TAGGED_VALUE
    return _mm256_castpd_si256(_mm256_insertf128_pd(_mm256_castpd128_pd256(a), b, 1));
}
VECTOR_INLINE void follow_tags(value_t *target, const value_t *values, const int32_t ANY_NUMBER *tags, idx size, const int type) {
    idx i = 0;
    for (; i <= size - 8; i += 8) {
        store(target + i, vector_number(four_tagged(values, tags + i), type));
        store(target + i + 4, vector_number(four_tagged(values, tags + i + 4), type));
    }
    for (; i < size; i++) target[i] = from_key(values[(uint32_t)tags[i] % TAGGED], type);
}

/*
 * Sorts at least 8 and at most TAGGED values. Returns whether the array has the sorted values, or the
 * numbers they stand for, or the values in some order because too many of them have the same leading bits.
 */
VECTOR_CODE static NOT_INLINE int sort_by_tags(value_t *array, idx size, value_t min, uvalue_t range, int type) {
    value_t values[TAGGED] __attribute__((aligned(32)));
    int32_t ANY_NUMBER tags[TAGGED] __attribute__((aligned(32)));
    /* The tags are sorted as signed numbers, so their highest bit is inverted. */
    const int unused = (int)max_idx(0, bit_length(range) - LEADING_BITS);
    const vector_t shift = fill(unused), mins = fill(min), eight = _mm256_set1_epi32(8);
    vector_t positions = _mm256_xor_si256(_mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7), _mm256_set1_epi32(INT32_MIN));
    idx i = 0;
    for (; i <= size - 8; i += 8) {
        vector_t a = load(array + i), b = load(array + i + 4);
        store(values + i, a);
        store(values + i + 4, b);
        a = _mm256_srlv_epi64(_mm256_sub_epi64(a, mins), shift);
        b = _mm256_srlv_epi64(_mm256_sub_epi64(b, mins), shift);
        /* The lower halves of the lanes, in the order of the positions */
        vector_t leading = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), 0x88));
        _mm256_store_si256((vector_t *)(void *)(tags + i), _mm256_xor_si256(_mm256_slli_epi32(leading, POSITION_BITS), positions));
        positions = _mm256_add_epi32(positions, eight);
    }
    for (; i < size; i++) {
        uint32_t leading = (uint32_t)(offset(array[i], min) >> unused);
        values[i] = array[i];
        tags[i] = (int32_t)((leading << POSITION_BITS | (uint32_t)i) ^ UINT32_C(1) << 31);
    }
    sort_tags(tags, size, array);
    if (type == INTEGERS) follow_tags(array, values, tags, size, INTEGERS);
    else if (type == UNSIGNED) follow_tags(array, values, tags, size, UNSIGNED);
    else follow_tags(array, values, tags, size, FLOATS);

    /* Neighbours with the same leading bits */
    vector_t alike = _mm256_setzero_si256();
    for (i = 0; i <= size - 9; i += 8) {
        vector_t a = _mm256_load_si256((const vector_t *)(const void *)(tags + i));
        vector_t b = _mm256_loadu_si256((const vector_t *)(const void *)(tags + i + 1));
        vector_t change = _mm256_srli_epi32(_mm256_xor_si256(a, b), POSITION_BITS);
        alike = _mm256_sub_epi32(alike, _mm256_cmpeq_epi32(change, _mm256_setzero_si256()));
    }
    int counts[8], count = 0;
    _mm256_storeu_si256((vector_t *)(void *)counts, alike);
    for (int j = 0; j < 8; j++) count += counts[j];
    for (; i < size - 1; i++) count += ((uint32_t)tags[i] ^ (uint32_t)tags[i + 1]) < TAGGED;
    if (count == 0) return SORTED_NUMBERS;

    /* The values of these may be equal or in the right order. If not, a few take insertion sort little time. */
    if (type != INTEGERS) follow_tags(array, values, tags, size, INTEGERS);
    if (count <= FEW_ALIKE) {
        insertion_sort(array, 0, 1, size);
        return SORTED;
    }
    bool sorted = true;
    for (i = 0; i < size - 1; i++) sorted &= array[i] <= array[i + 1];
    return sorted ? SORTED : NOT_SORTED;
}
#endif

#include "../src/thundersort_quicksort.h"
