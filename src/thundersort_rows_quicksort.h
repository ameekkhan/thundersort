/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Quicksort for 64-bit keys with row numbers. Included by avx2/thundersort_rows_avx2.h and
 * avx512/thundersort_rows_avx512.h, which have the operations on vectors, the split of one vector and the
 * sort by tags for small parts.
 */

/* ------------------------------------------------------------------------ splitting in place */

/*
 * Moves the pairs with a key up to the pivot, which is less than INT64_MAX, to the front of the array and
 * returns their number. The array has at least 2 * STEP numbers, which are turned into values on the way.
 * The first and the last STEP are put aside. That leaves free space at both ends for the next ones, which
 * are always taken from the side with less of it.
 */
VECTOR_INLINE idx split_in_place(value_t *array, idx size, int64_t pivot, const int type) {
    /* No row is below INT64_MIN, compared as a signed number. */
    const vector_t bound = fill((uint64_t)INT64_MIN, pivot + 1);
    value_t aside[3 * STEP];
    idx left = STEP, right = size - STEP, low = 0;
    copy(aside, array, STEP);
    copy(aside + STEP, array + right, STEP);
    while (right - left >= STEP) {
        /* There are 2 * STEP free places, so the end of those at the back is known. */
        value_t *back = array + (right - left) + 2 * STEP - LANES;
        const value_t *from;
        uintptr_t next;
        if (left - low <= STEP) {
            from = array + left;
            left += STEP;
            next = (uintptr_t)from + AHEAD * sizeof(*array);
        } else {
            right -= STEP;
            from = array + right;
            next = (uintptr_t)from - AHEAD * sizeof(*array);
        }
        _Pragma("GCC unroll 4") for (size_t i = 0; i < STEP * sizeof(*array); i += 64) _mm_prefetch((const char *)(next + i), _MM_HINT_T0);
        vector_t v[STEP / LANES];
        _Pragma("GCC unroll 8") for (int i = 0; i < STEP / LANES; i++) v[i] = vector_key(load(from + i * LANES), type);
        _Pragma("GCC unroll 8") for (int i = 0; i < STEP / LANES; i++) low = split_vector(array, back - i * LANES, low, v[i], bound);
    }
    idx rest = 2 * STEP + (right - left);
    copy(aside + 2 * STEP, array + left, right - left);
    /* Each pair is stored at both ends of the free space, and the next one overwrites the wrong one. */
    for (idx i = 0; i < rest; i++) {
        value_t pair = to_key(aside[i], type);
        array[low] = pair;
        array[low + rest - 1 - i] = pair;
        low += key_of(pair) <= pivot;
    }
    return low;
}
VECTOR_CODE static NOT_INLINE idx partition_in_place(value_t *array, idx size, int64_t pivot, int type) {
    if (type == INTEGERS) return split_in_place(array, size, pivot, INTEGERS);
    return type == UNSIGNED ? split_in_place(array, size, pivot, UNSIGNED) : split_in_place(array, size, pivot, FLOATS);
}

/* --------------------------------------------------------------------------- range and pivot */

VECTOR_CODE static NOT_INLINE void vector_to_keys(value_t *array, idx size, int type, value_t *range) {
    if (type == UNSIGNED) convert(array, size, range, UNSIGNED);
    else convert(array, size, range, FLOATS);
}
VECTOR_CODE static NOT_INLINE void vector_range(value_t *array, idx size, value_t *range) { convert(array, size, range, INTEGERS); }

VECTOR_CODE static NOT_INLINE void vector_from_keys(value_t *array, idx size, int type) {
    idx i = 0;
    if (type == UNSIGNED) for (; i <= size - LANES; i += LANES) store(array + i, vector_number(load(array + i), UNSIGNED));
    else if (type == FLOATS) for (; i <= size - LANES; i += LANES) store(array + i, vector_number(load(array + i), FLOATS));
    from_keys(array + i, size - i, type);
}

/* How many bits are needed for the keys, or the rows, between the bounds */
static int key_bits(const value_t *range) { return bit_length((uint64_t)key_of(range[1]) - (uint64_t)key_of(range[0])); }
static int row_bits(const value_t *range) { return bit_length((uint64_t)range[1] - (uint64_t)range[0]); }

/* Takes the key of one pair from each 64th of the part, at uneven distances, and sorts these. */
static void sample_keys(const value_t *array, idx size, int64_t *keys) {
    idx step = size / SAMPLE;
    for (int i = 0; i < SAMPLE; i++)
        keys[i] = key_of(array[i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32)]);
    sort_keys(keys);
}

/* A key near the median of the part */
static NOT_INLINE int64_t vector_pivot(const value_t *array, idx size) {
    if (size < MANY) {
        /* The medians of eight groups of three, and one in the middle of those. */
        idx step = size / 4;
        int64_t medians[8];
        for (int i = 0; i < 8; i++) {
            int64_t a = key_of(array[step + i]), b = key_of(array[2 * step + i]), c = key_of(array[3 * step + i]);
            int64_t low = a < b ? a : b, high = a < b ? b : a, limited = high < c ? high : c;
            medians[i] = low > limited ? low : limited;
        }
        for (int i = 1; i < 8; i++) {
            const int64_t median = medians[i];
            int j = i;
            for (; j > 0 && medians[j - 1] > median; j--) medians[j] = medians[j - 1];
            medians[j] = median;
        }
        return medians[3];
    }
    int64_t keys[SAMPLE];
    sample_keys(array, size, keys);
    return keys[SAMPLE / 2 - 1];
}

/* ------------------------------------------------------------------------------- quicksort */

/* So many splits are allowed before they no longer depend on the choice of good pivots. */
static int max_splits(idx size) { return 2 * bit_length((uint64_t)size); }

/* What else is known about a part. This fits in one register, because every split needs it on the stack. */
typedef struct {
    int16_t type;      /* of the numbers that the values are turned into */
    int16_t row_bits;  /* The rows need at least so many bits, as far as is known. */
    int16_t splits;    /* so many more may depend on the choice of good pivots */
    uint8_t depth;     /* how many calls for larger parts are on the stack */
    bool even : 1;     /* whether the keys are expected to be spread evenly over their range */
    bool large : 1;    /* whether the whole array has at least LARGE pairs */
} part_t;

static part_t new_part(int type, int row_bits, int splits, bool even, int depth, bool large) {
    return (part_t){(int16_t)type, (int16_t)row_bits, (int16_t)splits, (uint8_t)depth, even, large};
}

static void sort_pairs(value_t *array, idx size, int64_t min, int64_t max, part_t part);

#ifdef WORTH_PARTS
#define SORT_BETWEEN sort_pairs
#define HAS_SPACE(part) ((part).large && (part).depth < DEEP)
#include "thundersort_parts.h"

/*
 * A few keys far from all others can prevent that a part is packed. If a sample has none of them, this
 * returns a pivot that splits them off on one side, and else max.
 */
static NOT_INLINE int64_t pivot_for_outliers(const value_t *array, idx size, int64_t max, int row_bits) {
    int64_t low = INT64_MAX, high = INT64_MIN;
    const idx step = size / SAMPLE;
    for (int i = 0; i < SAMPLE; i++) {
        const int64_t key = key_of(array[i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32)]);
        low = key < low ? key : low;
        high = key > high ? key : high;
    }
    if (bit_length((uint64_t)high - (uint64_t)low) + row_bits > 64) return max;
    return high < max ? high : low - 1;
}
#endif

/* Sorts a part if its keys and rows fit in 64 bits together. If not, returns how many the rows need, else 0. */
static NOT_INLINE int sort_if_narrow(value_t *array, idx size) {
    value_t range[2];
    vector_range(array, size, range);
    const int bits = row_bits(range);
    if (key_bits(range) + bits > 64) return bits;
    sort_packed(array, size, key_of(range[0]), (uint64_t)range[0], bits);
    return 0;
}

/* The array is ordered by the keys without their unused bits. Sorts the pairs that do not differ in the others. */
static NOT_INLINE void sort_alike(value_t *array, idx size, int64_t min, int64_t max, int unused, part_t part) {
#define PREFIX(i) (((uint64_t)key_of(array[i]) - (uint64_t)min) >> unused)
    for (idx i = 1; i < size; i++) {
        if (array[i - 1] <= array[i]) continue;
        uint64_t prefix = PREFIX(i);
        idx first = i - 1, last = i + 1;
        while (first > 0 && PREFIX(first - 1) == prefix) first--;
        while (last < size && PREFIX(last) == prefix) last++;
        if (last - first <= TINY) {
            insertion_sort(array, first, i, last);
        } else {
            const uint64_t low = prefix << unused, high = low + ((UINT64_C(1) << unused) - 1), limit = (uint64_t)max - (uint64_t)min;
            value_t range[2] = {pair_of((int64_t)((uint64_t)min + low), 0), pair_of((int64_t)((uint64_t)min + (high < limit ? high : limit)), 0)};
            int bits = part.row_bits;
            if (key_of(array[first]) == key_of(array[last - 1])) {
                /* If all keys are equal, only the rows have to be sorted. */
                vector_range(array + first, last - first, range);
                bits = row_bits(range);
            }
            sort_pairs(array + first, last - first, key_of(range[0]), key_of(range[1]), new_part(INTEGERS, bits, 0, false, part.depth + 1, part.large));
        }
        i = last;
    }
#undef PREFIX
}

/*
 * Sorts pairs with keys from min to max and turns them back into the numbers they stand for. If the keys
 * are expected to be spread evenly over their range, the range alone tells where to split. As soon as a
 * split is not where it was expected, the following pivots come from samples, until one of these is in
 * the middle of its range.
 *
 * All functions with arrays are not inlined, because the stack would then hold these for every part.
 */
static void sort_pairs(value_t *array, idx size, int64_t min, int64_t max, part_t part) {
    for (;;) {
        const uint64_t range = (uint64_t)max - (uint64_t)min;
        if (size < VECTOR_TINY) {
            if (size > 1) insertion_sort(array, 0, 1, size);
            break;
        }
        if (range == 0) {
            /* Only the rows are different. */
            if (size <= TINY) insertion_sort(array, 0, 1, size);
            else sort_packed(array, size, min, 0, 64);
            break;
        }
#ifdef MORE_TAGS
        const bool more = part.large;
        const idx group = more ? LARGER_GROUP : GROUP;
        if (size <= (more ? MORE_TAGGED : TAGGED)) {
#else
        const idx group = GROUP;
        if (size <= TAGGED) {
#endif
            const int unused = (int)max_idx(0, bit_length(range) - LEADING_BITS);
#ifdef MORE_TAGS
            if (size > TAGGED) {
                if (sort_by_more_tags(array, size, min, unused, part.type)) return;
            } else
#endif
            if (sort_by_tags(array, size, min, unused, part.type)) return;
            sort_alike(array, size, min, max, unused, part);
            break;
        }
        if (size >= PACKED && bit_length(range) + part.row_bits <= 64) {
            const int needed = sort_if_narrow(array, size);
            if (needed == 0) break;
            part.row_bits = (int16_t)needed;
        }
#ifdef WORTH_PARTS
        int64_t outliers = max;
        if (size >= WORTH_PARTS && size <= MOST_AT_ONCE && part.depth < DEEPEST) {
            if (part.even) {
                if (seems_even(array, size, min, max)) {
                    sort_even_parts(array, size, min, max, part, INTEGERS);
                    return;
                }
                part.even = false;
            }
            if (size >= WORTH_SAMPLE && part.splits > 0) {
                outliers = pivot_for_outliers(array, size, max, part.row_bits);
                if (outliers == max && sort_planned_parts(array, size, min, max, part)) return;
            }
        }
#endif
        int64_t pivot;
        idx expected = size / 2;
#ifdef WORTH_PARTS
        if (outliers != max) {
            pivot = outliers;
        } else
#endif
        if (part.splits == 0 || (part.even && size >= MANY_GROUPS * group)) {
            /* The middle of the range. Each of these splits takes one bit from it, so there are never too many. */
            pivot = (int64_t)((uint64_t)min + range / 2);
        } else if (part.even) {
            const uint64_t groups = (uint64_t)max_idx(2, (size + group - 1) / group);
            pivot = (int64_t)((uint64_t)min + range / groups * (groups / 2));
            expected = size / (idx)groups * (idx)(groups / 2);
        } else {
            pivot = vector_pivot(array, size);
            part.even = (uint64_t)pivot - (uint64_t)min - range / 8 * 3 <= range / 4;
        }
        if (part.splits > 0) part.splits--;
        part.depth++;
        /* The largest key is no use as a pivot, because no key is greater. */
        if (pivot == max) pivot--;
        idx low = partition_in_place(array, size, pivot, INTEGERS);
        part.even = part.even && low >= expected - size / 8 && low <= expected + size / 8;
        /* The smaller part first, so that the stack has room for one part of each size at most. */
        if (low <= size / 2) {
            sort_pairs(array, low, min, pivot, part);
            array += low;
            size -= low;
            min = pivot + 1;
        } else {
            sort_pairs(array + low, size - low, pivot + 1, max, part);
            size = low;
            max = pivot;
        }
    }
    if (part.type != INTEGERS) vector_from_keys(array, size, part.type);
}

/* Whether more than FEW_CHECKS numbers have no order that could be used */
static NOT_INLINE bool looks_unordered(const value_t *array, idx size, int type) {
    value_t first[65];
    for (int i = 0; i < 65; i++) first[i] = to_key(array[i], type);
    if (!has_many_runs(first, MAX_RUNS)) return false;
    int descents = 0;
    for (idx i = 0, step = (size - 1) / 32; i < 32; i++) descents += to_key(array[i * step + 1], type) < to_key(array[i * step], type);
    return descents > 4 && descents < 28;
}

/*
 * A pivot for numbers of any type, and whether their keys seem to be spread evenly over all keys that there
 * are. Returns INT64_MAX if keys and rows may have so few bits that they can be packed.
 */
static NOT_INLINE int64_t first_pivot(const value_t *array, idx size, int type, int *bits, bool *even) {
    int64_t keys[SAMPLE];
    uint64_t rows = 0;
    const idx step = size / SAMPLE;
    for (int i = 0; i < SAMPLE; i++) {
        const value_t pair = to_key(array[i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32)], type);
        keys[i] = key_of(pair);
        rows |= (uint64_t)pair ^ (uint64_t)to_key(array[0], type);
    }
    sort_keys(keys);
    *bits = bit_length(rows);
    *even = true;
    for (int i = 0; i < SAMPLE; i += SAMPLE / 8) {
        const uint64_t expected = (UINT64_MAX / SAMPLE) * (uint64_t)i, found = (uint64_t)keys[i] ^ UINT64_C(1) << 63;
        *even &= (found > expected ? found - expected : expected - found) < UINT64_MAX / 5;
    }
    return bit_length((uint64_t)keys[SAMPLE - 1] - (uint64_t)keys[0]) + *bits <= 64 ? INT64_MAX : keys[SAMPLE / 2 - 1];
}

/*
 * Sorts at least MANY numbers without any order. The first split turns them into values, which saves the
 * pass over the array that would do this and find their range. Returns false if there is no good pivot for it.
 */
static bool vector_sort_numbers(value_t *array, idx size, int type, int depth) {
    int bits;
    bool even = false;
    int64_t pivot = first_pivot(array, size, type, &bits, &even);
    if (pivot == INT64_MAX) return false;
#ifdef WORTH_PARTS
    if (even && size >= WORTH_PARTS && size <= MOST_AT_ONCE) {
        sort_even_parts(array, size, INT64_MIN, INT64_MAX, new_part(type, bits, max_splits(size), true, depth, size >= LARGE), type);
        return true;
    }
#endif
    idx low = partition_in_place(array, size, pivot, type);
    const part_t part = new_part(type, bits, max_splits(size), false, depth, size >= LARGE);
    sort_pairs(array, low, INT64_MIN, pivot, part);
    sort_pairs(array + low, size - low, pivot + 1, INT64_MAX, part);
    return true;
}
