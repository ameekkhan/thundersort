/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Quicksort with vector instructions. Included by avx2/thundersort_avx2.h and avx512/thundersort_avx512.h, which
 * have the operations on vectors, the split of one vector and the sort for small parts.
 */

#ifdef THUNDERSORT_64
#include "thundersort_squeeze.h"
#endif

/* ------------------------------------------------------------------------ splitting in place */

/*
 * Moves the values up to the pivot, which is less than VALUE_MAX, to the front of the array and returns
 * their number. This is for more than BUFFERED numbers, which are turned into values on the way. The first
 * and the last STEP are put aside. That leaves free space at both ends for the next ones, which are always
 * taken from the side with less of it.
 */
VECTOR_INLINE idx split_in_place(value_t *array, idx size, value_t pivot, const int type) {
    const vector_t bound = fill(pivot + 1);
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
    /*
     * What was put aside, and the last few, fill the free places in the same way. With less space than two
     * vectors, the second store could overwrite values of the first one, so the rest is moved one by one.
     */
    const idx rest = 2 * STEP + (right - left);
    copy(aside + 2 * STEP, array + left, right - left);
    idx i = 0;
    for (; i <= rest - 2 * LANES; i += LANES) low = split_vector(array, array + rest - i - LANES, low, vector_key(load(aside + i), type), bound);
    for (; i < rest; i++) {
        /* Each value is stored at both ends of the free space, and the next one overwrites the wrong one. */
        const value_t value = to_key(aside[i], type);
        array[low + rest - i - 1] = value;
        array[low] = value;
        low += value <= pivot;
    }
    return low;
}
VECTOR_CODE static NOT_INLINE idx partition_in_place(value_t *array, idx size, value_t pivot, int type) {
    if (type == INTEGERS) return split_in_place(array, size, pivot, INTEGERS);
    return type == UNSIGNED ? split_in_place(array, size, pivot, UNSIGNED) : split_in_place(array, size, pivot, FLOATS);
}

/* --------------------------------------------------------------------------- range and pivot */

/* Puts the smallest and the largest value into range. */
VECTOR_INLINE void store_range(const vector_t *low, const vector_t *high, value_t *range) {
    value_t lows[LANES], highs[LANES];
    store(lows, lower(lower(low[0], low[1]), lower(low[2], low[3])));
    store(highs, higher(higher(high[0], high[1]), higher(high[2], high[3])));
    range[0] = lows[0];
    range[1] = highs[0];
    for (int i = 1; i < LANES; i++) {
        range[0] = min_value(range[0], lows[i]);
        range[1] = max_value(range[1], highs[i]);
    }
}

/* Turns numbers into values with the same order. The range gets bounds of these. */
VECTOR_INLINE void convert(value_t *array, idx size, value_t *range, const int type) {
    vector_t low[4], high[4];
    idx i = 0;
    _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) low[j] = fill(VALUE_MAX), high[j] = fill(VALUE_MIN);
    for (; i <= size - 4 * LANES; i += 4 * LANES)
        _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) {
            vector_t v = vector_key(load(array + i + j * LANES), type);
            if (type != INTEGERS) store(array + i + j * LANES, v);
            low[j] = lower(low[j], v);
            high[j] = higher(high[j], v);
        }
    store_range(low, high, range);
    for (; i < size; i++) {
        value_t value = to_key(array[i], type);
        if (type != INTEGERS) array[i] = value;
        range[0] = min_value(range[0], value);
        range[1] = max_value(range[1], value);
    }
}
/* Both at once, because reading a large array takes longer than this. */
VECTOR_CODE static NOT_INLINE void vector_to_keys(value_t *array, idx size, int type, value_t *range) {
    if (type == UNSIGNED) convert(array, size, range, UNSIGNED);
    else convert(array, size, range, FLOATS);
}
VECTOR_CODE static NOT_INLINE void vector_range(value_t *array, idx size, value_t *range) { convert(array, size, range, INTEGERS); }

/* Takes one value from each 64th of the part, at uneven distances. */
static void take_sample(const value_t *array, idx size, value_t *sample) {
    idx step = size / SAMPLE;
    for (int i = 0; i < SAMPLE; i++)
        sample[i] = array[i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32)];
}

/* Sorts a sample. If the range is too wide for the networks, the lowest two bits are lost, which do not matter. */
VECTOR_CODE static void sort_sample(value_t *sample, value_t min, uvalue_t range) {
    if (!TOO_WIDE(range)) {
        vector_small_sort(sample, sample, SAMPLE, min);
        return;
    }
    for (int i = 0; i < SAMPLE; i++) sample[i] = (value_t)(offset(sample[i], min) >> 2);
    vector_small_sort(sample, sample, SAMPLE, 0);
    for (int i = 0; i < SAMPLE; i++) sample[i] = (value_t)((uvalue_t)min + ((uvalue_t)sample[i] << 2));
}

/* Optimal 19-comparator network, for the medians of samples */
static void sort_eight(value_t *array) {
    value_t a = array[0], b = array[1], c = array[2], d = array[3];
    value_t e = array[4], f = array[5], g = array[6], h = array[7];
#define ORDER(x, y) do { value_t low = min_value(x, y); y = max_value(x, y); x = low; } while (0)
    ORDER(a, c); ORDER(b, d); ORDER(e, g); ORDER(f, h);
    ORDER(a, e); ORDER(b, f); ORDER(c, g); ORDER(d, h);
    ORDER(a, b); ORDER(c, d); ORDER(e, f); ORDER(g, h);
    ORDER(c, e); ORDER(d, f);
    ORDER(b, e); ORDER(d, g);
    ORDER(b, c); ORDER(d, e); ORDER(f, g);
#undef ORDER
    array[0] = a; array[1] = b; array[2] = c; array[3] = d;
    array[4] = e; array[5] = f; array[6] = g; array[7] = h;
}

/* A value near the median of the part. If it has less than MANY values, their range must not be too wide. */
VECTOR_CODE static NOT_INLINE value_t vector_pivot(const value_t *array, idx size, value_t min, uvalue_t range) {
    if (size < MANY) {
        /* The medians of eight groups of three, and one in the middle of those. */
        idx step = size / 4;
        value_t medians[LANES > 8 ? LANES : 8];
        for (int i = 0; i < 8; i += LANES) {
            vector_t a = enter(load(array + step + i), min), b = enter(load(array + 2 * step + i), min);
            vector_t c = enter(load(array + 3 * step + i), min);
            store(medians + i, leave(larger(smaller(a, b), smaller(larger(a, b), c)), min));
        }
        sort_eight(medians);
        return medians[3];
    }
    value_t sample[SAMPLE];
    take_sample(array, size, sample);
    sort_sample(sample, min, range);
    return sample[SAMPLE / 2 - 1];
}

/*
 * Whether the first 65 values alone consist of more than the given number of ordered runs. Changes of
 * direction between two neighbouring pairs are counted, where a pair of equal values has no direction.
 * There are none within a run, and each pair between two runs can add two.
 */
VECTOR_CODE static bool has_many_runs(const value_t *array, int runs) {
    uint64_t up = 0, down = 0;
    _Pragma("GCC unroll 8") for (int i = 0; i < 64; i += LANES) {
        vector_t a = load(array + i), b = load(array + i + 1);
        up |= (uint64_t)lanes_set(above(b, a)) << i;
        down |= (uint64_t)lanes_set(above(a, b)) << i;
    }
    return _mm_popcnt_u64((up & down >> 1) | (down & up >> 1)) > 2 * runs;
}

/*
 * Moves the values up to the end of an ascending run to the target, which is the same place or before them, and returns
 * their number. The places between the two are free, and the values after the run do not change.
 */
VECTOR_CODE static NOT_INLINE idx move_ascending(value_t *to, const value_t *from, idx size) {
    idx i = 1;
    to[0] = from[0];
    for (; i <= size - LANES; i += LANES) {
        const vector_t v = load(from + i);
        const uint32_t descents = lanes_set(above(load(from + i - 1), v));
        if (descents) {
            const idx count = __builtin_ctz(descents);
            store_lanes(to + i, first_lanes(count), v);
            return i + count;
        }
        /* A useless store would delay the next load, which overlaps it. */
        if (to != from) store(to + i, v);
    }
    for (; i < size && from[i - 1] <= from[i]; i++) to[i] = from[i];
    return i;
}

/* ------------------------------------------------------------------------------- quicksort */

/* So many splits are allowed before they no longer depend on the choice of good pivots. */
static int max_splits(idx size) { return 2 * bit_length((uint64_t)size); }

/* What else is known about a part. This fits in one register, because every split needs it on the stack. */
typedef struct {
    int16_t type;      /* of the numbers that the values are turned into */
    int16_t splits;    /* so many more may depend on the choice of good pivots */
    uint8_t depth;     /* how many calls for larger parts are on the stack */
    bool even;         /* whether the values are expected to be spread evenly over their range */
} part_t;

static part_t new_part(int type, int splits, bool even, int depth) { return (part_t){(int16_t)type, (int16_t)splits, (uint8_t)depth, even}; }

VECTOR_CODE static void quicksort(value_t *array, idx size, value_t min, value_t max, part_t part);

#ifdef WORTH_PARTS
#define SORT_BETWEEN quicksort
#define HAS_SPACE(part) ((part).depth < DEEP)
#include "thundersort_parts.h"
#endif

/*
 * Sorts values from min to max and turns them back into the numbers they stand for. If they are expected
 * to be spread evenly over this range, the range alone tells where to split. That needs no sample, and
 * the small parts get about the size that is best for the networks. As soon as a split is not where it
 * was expected, the following pivots come from samples, until one of these is in the middle of its range.
 *
 * All functions with arrays are not inlined, because the stack would then hold these for every part.
 */
VECTOR_CODE static void quicksort(value_t *array, idx size, value_t min, value_t max, part_t part) {
    for (;;) {
        const uvalue_t range = offset(max, min);
        if (size < 2 || range == 0) break;
#ifdef THUNDERSORT_TAGS
        if (size <= TAGGED && size > FEW_TAGGED) {
            int state = sort_by_tags(array, size, min, range, part.type);
            if (state == SORTED_NUMBERS) return;
            if (state == SORTED) break;
            part.even = false;
        }
#endif
        if (size <= VECTOR_SMALL && !TOO_WIDE(range)) {
            vector_small_sort(array, array, size, min);
            break;
        }
#ifdef THUNDERSORT_64
        if (range <= UINT32_MAX && size >= NARROW) {
            sort_narrow(array, size, min);
            break;
        }
#endif
#ifdef THUNDERSORT_TAGS
        if (TOO_WIDE(range) && size < MANY && size > FEW_TAGGED) {
            /* The bounds may be those of the type, and the values far from them. */
            value_t bounds[2];
            vector_range(array, size, bounds);
            if (bounds[0] != min || bounds[1] != max) {
                min = bounds[0];
                max = bounds[1];
                continue;
            }
        }
#endif
#ifdef WORTH_PARTS
        if (size >= WORTH_PARTS && size <= MOST_AT_ONCE && part.depth < DEEPEST) {
            if (part.even) {
                if (seems_even(array, size, min, max)) {
                    sort_even_parts(array, size, min, max, part, INTEGERS);
                    return;
                }
                part.even = false;
            }
            if (size >= WORTH_SAMPLE && part.splits > 0 && sort_planned_parts(array, size, min, max, part)) return;
        }
#endif
        value_t pivot;
        idx expected = size / 2;
        if (part.splits == 0 || (TOO_WIDE(range) && size < MANY) || (part.even && size >= MANY_GROUPS * GROUP && !TOO_WIDE(range))) {
            /* The middle of the range. Each of these splits takes one bit from it, so there are never too many. */
            pivot = (value_t)((uvalue_t)min + range / 2);
        } else if (part.even && !TOO_WIDE(range)) {
            int groups = (int)max_idx(2, (size + GROUP - 1) / GROUP);
            double share = (double)(groups / 2) / groups;
            pivot = (value_t)((uvalue_t)min + share_of(range, share));
            expected = (idx)((double)size * share);
        } else {
            pivot = vector_pivot(array, size, min, range);
            part.even = offset(pivot, min) - range / 8 * 3 <= range / 4;
        }
        if (part.splits > 0) part.splits--;
        part.depth++;
        /* The largest value is no use as a pivot, because no value is greater. */
        if (pivot == max) pivot--;
        idx low = size <= BUFFERED ? partition_buffered(array, size, pivot) : partition_in_place(array, size, pivot, INTEGERS);
        part.even = part.even && low >= expected - size / 8 && low <= expected + size / 8;
        /* The smaller part first, so that the stack has room for one part of each size at most. */
        if (low <= size / 2) {
            quicksort(array, low, min, pivot, part);
            array += low;
            size -= low;
            min = pivot + 1;
        } else {
            quicksort(array + low, size - low, pivot + 1, max, part);
            size = low;
            max = pivot;
        }
    }
    from_keys(array, size, part.type);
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
 * A value near the median of numbers of any type, or VALUE_MAX if their range may be so narrow that it helps to know it.
 * Also tells whether it is worth trying to squeeze them.
 */
VECTOR_CODE static NOT_INLINE value_t first_pivot(const value_t *array, idx size, int type, bool *even, bool *squeezable) {
    value_t sample[SAMPLE];
    take_sample(array, size, sample);
    to_keys(sample, SAMPLE, type);
    sort_sample(sample, VALUE_MIN, offset(VALUE_MAX, VALUE_MIN));
#ifdef THUNDERSORT_64
    *squeezable = seem_squeezable(sample);
#else
    *squeezable = false;
#endif
    if (sizeof(value_t) == 8 && offset(sample[SAMPLE - 1], sample[0]) <= UINT32_MAX) return VALUE_MAX;
    /* Whether they are spread evenly over all values that there are */
    const uvalue_t all = offset(VALUE_MAX, VALUE_MIN);
    *even = true;
    for (int i = 0; i < SAMPLE; i += SAMPLE / 8) {
        const uvalue_t expected = all / SAMPLE * (uvalue_t)i, found = offset(sample[i], VALUE_MIN);
        *even &= (found > expected ? found - expected : expected - found) < all / 5;
    }
    return sample[SAMPLE / 2 - 1];
}

/*
 * Sorts at least MANY numbers without any order. The first split turns them into values, which saves the
 * pass over the array that would do this and find their range. Returns false if there is no good pivot for it.
 */
VECTOR_CODE static bool vector_sort_numbers(value_t *array, idx size, int type, int depth) {
    bool even = false, squeezable = false;
    value_t pivot = first_pivot(array, size, type, &even, &squeezable);
#ifdef THUNDERSORT_64
    if (squeezable && sort_by_squeezing(array, size, type)) return true;
#endif
    if (pivot == VALUE_MAX) return false;
#ifdef WORTH_PARTS
    if (even && size >= WORTH_PARTS && size <= MOST_AT_ONCE) {
        sort_even_parts(array, size, VALUE_MIN, VALUE_MAX, new_part(type, max_splits(size), true, depth), type);
        return true;
    }
#endif
    idx low = partition_in_place(array, size, pivot, type);
    const part_t part = new_part(type, max_splits(size), false, depth);
    quicksort(array, low, VALUE_MIN, pivot, part);
    quicksort(array + low, size - low, pivot + 1, VALUE_MAX, part);
    return true;
}
