/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * ThunderSort, a hybrid sort for arrays of numbers. It uses the order that the data already has:
 *
 *   1. Ordered or reversed input takes one scan. Mostly descending input is reversed first.
 *   2. A few ordered runs are merged in place.
 *   3. If only some values are out of place, those are taken out, sorted and merged back.
 *   4. Anything else is sorted with vector instructions. The folder avx2 has the code for AVX2, which every
 *      processor needs here, and the folder avx512 the one for AVX-512.
 *
 * The additional memory is O(log n): the buffers have a fixed size, and the stack has room for log2(n)
 * parts. Ordered runs and misplaced values are merged page by page, or directly if there are only a few.
 * Nothing is allocated, except for several threads, and the stack took less than 10 KB in all measurements.
 *
 * This file contains the sorts for 32-bit numbers. thundersort64.c compiles it again for 64-bit numbers,
 * and thundersort_rows.c for 64-bit keys with row numbers, which are handled as 128-bit integers. The files
 * in the folder avx512 compile all three again for processors with AVX-512. With -DTHUNDERSORT_AVX512, the
 * functions here use those if the processor has these instructions.
 */
#ifdef THUNDERSORT_PARALLEL
#define _GNU_SOURCE            /* for the processors that may be used */
#endif
#include "thundersort.h"
#if !defined(__GNUC__) || !defined(__x86_64__)
#error "ThunderSort needs GCC or Clang, and a processor with x86-64 and AVX2"
#endif
#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* The tests replace these to reach the code for large arrays with small ones, and to make allocations fail. */
#ifdef THUNDERSORT_PARALLEL
#include <stdlib.h>
#ifndef THUNDERSORT_MALLOC
#define THUNDERSORT_MALLOC malloc
#endif
#endif
#ifndef THUNDERSORT_PAGE
#if defined(THUNDERSORT_ROWS)
#define THUNDERSORT_PAGE 128
#elif defined(THUNDERSORT_64)
#define THUNDERSORT_PAGE 256
#else
#define THUNDERSORT_PAGE 512
#endif
#endif
#ifndef THUNDERSORT_LARGE
#define THUNDERSORT_LARGE 1000000
#endif

/* For a loop that compilers translate worse as a part of its caller */
#define NOT_INLINE __attribute__((noinline))
#define ALWAYS_INLINE static inline __attribute__((always_inline))

_Static_assert(sizeof(int) == 4 && sizeof(float) == 4 && sizeof(double) == 8, "Requires 32-bit int and float, 64-bit double");
_Static_assert(FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53, "Requires IEEE 754 numbers");
typedef ptrdiff_t idx;
/* The arrays may also have numbers of other types with the same size, which are sorted as integers. */
#define ANY_NUMBER __attribute__((may_alias))
#if defined(THUNDERSORT_ROWS)
/* The key is the upper half of a value and the row the lower one. The arrays are only aligned for these halves. */
__extension__ typedef __int128 ANY_NUMBER __attribute__((aligned(8))) value_t;
__extension__ typedef unsigned __int128 uvalue_t;
#define VALUE_MAX ((value_t)(~(uvalue_t)0 >> 1))
#define VALUE_MIN (-VALUE_MAX - 1)
#elif defined(THUNDERSORT_64)
typedef int64_t ANY_NUMBER value_t;
typedef uint64_t uvalue_t;
#define VALUE_MIN INT64_MIN
#define VALUE_MAX INT64_MAX
#else
typedef int32_t ANY_NUMBER value_t;
typedef uint32_t uvalue_t;
#define VALUE_MIN INT32_MIN
#define VALUE_MAX INT32_MAX
#endif
#if defined(THUNDERSORT_64) || defined(THUNDERSORT_ROWS)
#define THUNDERSORT_WIDE       /* large values, for which moving data costs more than comparing it */
#endif

enum {
    TINY = 23,                 /* insertion sort is enough */
#ifdef THUNDERSORT_64
    MAX_RUNS = 8,              /* merging more runs costs more than sorting without regard to them */
#else
    MAX_RUNS = 4,
#endif
    PAGE = THUNDERSORT_PAGE,      /* values that are merged in place at a time */
    SPARE_PAGES = 3,
    SPACE = (SPARE_PAGES + 1) * PAGE,
    TAKEN = SPACE / 2,         /* misplaced values that wait in the space */
    LARGE = THUNDERSORT_LARGE, /* smaller arrays are sorted with half as much space, */
    LESS_PAGE = PAGE / 2,      /* and merged with smaller pages */
    LESS_SPACE = SPACE / 2,
    LESS_TAKEN = TAKEN / 2,
    SPARSE_MERGE = 32,         /* times as many values in one run are moved in blocks, */
    FEW_ROOMS = 16,            /* if the others need at most so many times the space */
    ORDERED_BLOCK = 64,        /* values whose order is checked at once */
    IN_ORDER = 4096,           /* larger arrays are checked for order before their numbers are turned into values */
    MAX_REJECTED = 8           /* rejected values in a row before the last kept one is suspect */
};

static inline value_t min_value(value_t a, value_t b) { return a < b ? a : b; }
static inline value_t max_value(value_t a, value_t b) { return a > b ? a : b; }
static inline idx min_idx(idx a, idx b) { return a < b ? a : b; }
static inline idx max_idx(idx a, idx b) { return a > b ? a : b; }
static inline uvalue_t offset(value_t value, value_t min) { return (uvalue_t)value - (uvalue_t)min; }
static inline int bit_length(uint64_t n) { return n ? 64 - __builtin_clzll(n) : 0; }

/*
 * Numbers of other types are sorted as signed integers with the same order. The bits of floating-point
 * numbers ascend like signed integers for positive numbers and descend for negative ones, so all bits
 * but the sign are inverted for these. NaNs with a sign then come first. There are NANS of them, and
 * subtracting that number wraps them around to the other NaNs at the end. Nothing is lost by this. Of keys
 * with row numbers, only the keys change.
 */
enum { INTEGERS, UNSIGNED, FLOATS };
#define SIGN_BIT ((uvalue_t)1 << (8 * sizeof(value_t) - 1))
#if defined(THUNDERSORT_ROWS)
#define NANS ((uvalue_t)UINT64_C(0xFFFFFFFFFFFFF) << 64)
#define OTHER_BITS (SIGN_BIT - ((uvalue_t)1 << 64))
#elif defined(THUNDERSORT_64)
#define NANS UINT64_C(0xFFFFFFFFFFFFF)
#define OTHER_BITS (SIGN_BIT - 1)
#else
#define NANS UINT32_C(0x7FFFFF)
#define OTHER_BITS (SIGN_BIT - 1)
#endif
static inline uvalue_t flip(uvalue_t bits) { return bits ^ (bits & SIGN_BIT ? OTHER_BITS : 0); }
static inline value_t to_key(value_t bits, int type) {
    return type == UNSIGNED ? (value_t)((uvalue_t)bits ^ SIGN_BIT) : type == FLOATS ? (value_t)(flip((uvalue_t)bits) - NANS) : bits;
}
static inline value_t from_key(value_t key, int type) {
    return type == UNSIGNED ? (value_t)((uvalue_t)key ^ SIGN_BIT) : type == FLOATS ? (value_t)flip((uvalue_t)key + NANS) : key;
}

static inline void to_keys(value_t *array, idx size, int type) {
    if (type == UNSIGNED) for (idx i = 0; i < size; i++) array[i] = to_key(array[i], UNSIGNED);
    else if (type == FLOATS) for (idx i = 0; i < size; i++) array[i] = to_key(array[i], FLOATS);
}
static inline void from_keys(value_t *array, idx size, int type) {
    if (type == UNSIGNED) for (idx i = 0; i < size; i++) array[i] = from_key(array[i], UNSIGNED);
    else if (type == FLOATS) for (idx i = 0; i < size; i++) array[i] = from_key(array[i], FLOATS);
}

static void copy(value_t *target, const value_t *source, idx count) {
    if (count > 0) memcpy(target, source, (size_t)count * sizeof(*target));
}

static void swap(value_t *array, idx i, idx j) {
    value_t value = array[i];
    array[i] = array[j];
    array[j] = value;
}

/* Extends the ordered part [start, ordered) to [start, end). */
static void insertion_sort(value_t *array, idx start, idx ordered, idx end) {
    for (idx i = ordered; i < end; i++) {
        value_t value = array[i];
        idx j = i;
        while (j > start && array[j - 1] > value) {
            array[j] = array[j - 1];
            j--;
        }
        array[j] = value;
    }
}

/* ---------------------------------------------------------------------------- ordered runs */

/* Length of the ascending run at the start. */
static idx ascending_run(const value_t *array, idx size) {
    idx i = 1;
    if (size >= 64 && array[0] == array[1]) {
        /* Equal values are common enough to be worth a loop that can be vectorised. */
        for (; i + 32 <= size; i += 32) {
            uvalue_t different = 0;
            for (idx j = i; j < i + 32; j++) different |= (uvalue_t)(array[j] ^ array[0]);
            if (different) break;
        }
    }
#ifdef THUNDERSORT_ROWS
    /* Comparing pairs without branches takes longer. */
    value_t last = array[i - 1];
    for (; i < size - 3; i += 4) {
        const value_t a = array[i], b = array[i + 1], c = array[i + 2], d = array[i + 3];
        if (last > a || a > b || b > c || c > d) break;
        last = d;
    }
#else
    /* Most data without order ends here. */
    for (const idx first = min_idx(size, i + 15); i < first; i++) if (array[i - 1] > array[i]) return i;
    /* Without a branch for each value, and compilers can use vector instructions for it. */
    for (; i + ORDERED_BLOCK <= size; i += ORDERED_BLOCK) {
        unsigned descents = 0;
        for (idx j = i; j < i + ORDERED_BLOCK; j++) descents |= array[j - 1] > array[j];
        if (descents) break;
    }
#endif
    while (i < size && array[i - 1] <= array[i]) i++;
    return i;
}

/* Whether numbers of another type are in order, as they are. So they need not be turned into values and back. */
ALWAYS_INLINE bool all_in_order(const value_t *array, idx size, const int type) {
    idx i = 1;
    for (; i + ORDERED_BLOCK <= size; i += ORDERED_BLOCK) {
        unsigned descents = 0;
        value_t last = to_key(array[i - 1], type);
        for (idx j = i; j < i + ORDERED_BLOCK; j++) {
            const value_t next = to_key(array[j], type);
            descents |= last > next;
            last = next;
        }
        if (descents) return false;
    }
    for (; i < size; i++) if (to_key(array[i - 1], type) > to_key(array[i], type)) return false;
    return true;
}
static NOT_INLINE bool numbers_in_order(const value_t *array, idx size, int type) {
    return type == UNSIGNED ? all_in_order(array, size, UNSIGNED) : all_in_order(array, size, FLOATS);
}

static void reverse(value_t *array, idx start, idx end) {
    enum { MIRRORED = 16 };
    /* Compilers can use vector instructions for this. */
    for (; end - start >= 2 * MIRRORED; start += MIRRORED, end -= MIRRORED) {
        value_t front[MIRRORED], back[MIRRORED];
        memcpy(front, array + start, sizeof(front));
        memcpy(back, array + end - MIRRORED, sizeof(back));
        for (int i = 0; i < MIRRORED; i++) array[start + i] = back[MIRRORED - 1 - i];
        for (int i = 0; i < MIRRORED; i++) array[end - MIRRORED + i] = front[MIRRORED - 1 - i];
    }
    for (idx i = start, j = end - 1; i < j; i++, j--) swap(array, i, j);
}

/* Returns the end of the ascending or descending run at start. */
static idx run_end(const value_t *array, idx start, idx end) {
    idx i = start + 1;
    if (i >= end) return end;
    if (array[start] <= array[i]) {
        do i++; while (i < end && array[i - 1] <= array[i]);
    } else {
        i++;
        /* Without a branch for each value, as in ascending_run */
        for (; i + ORDERED_BLOCK <= end; i += ORDERED_BLOCK) {
            unsigned ascents = 0;
            for (idx j = i; j < i + ORDERED_BLOCK; j++) ascents |= array[j - 1] < array[j];
            if (ascents) break;
        }
        while (i < end && array[i - 1] >= array[i]) i++;
    }
    return i;
}

/* Finds the ordered run at start, reversing it if it descends, and returns its end. */
static idx ordered_run(value_t *array, idx start, idx end) {
    idx i = run_end(array, start, end);
    if (i - start > 1 && array[start] > array[start + 1]) reverse(array, start, i);
    return i;
}

/* How many of the ordered values are not greater than the limit */
static idx count_up_to(const value_t *array, idx size, value_t limit) {
    idx low = 0, high = size;
    /* Doubling steps find the place fast if it is near the front. */
    for (idx step = 8; low + step < high; step *= 2) {
        if (array[low + step] > limit) high = low + step;
        else low += step + 1;
    }
    while (low < high) {
        idx middle = low + (high - low) / 2;
        if (array[middle] > limit) high = middle;
        else low = middle + 1;
    }
    return low;
}

/* The same, fast if the place is near the back */
static idx count_up_to_from_back(const value_t *array, idx size, value_t limit) {
    idx low = 0, high = size;
    for (idx step = 8; high - step > low; step *= 2) {
        if (array[high - step] > limit) high -= step;
        else low = high - step + 1;
    }
    while (low < high) {
        idx middle = low + (high - low) / 2;
        if (array[middle] > limit) high = middle;
        else low = middle + 1;
    }
    return low;
}

/*
 * Merges two ordered runs into target, which overlaps neither, filling it from both ends at once. In as
 * many steps as the shorter run has values neither end can read past a run, so those steps need no
 * data-dependent branch.
 */
static void merge(const value_t *restrict left, idx lefts, const value_t *restrict right, idx rights,
                  value_t *restrict target) {
    if (lefts == 0 || rights == 0 || left[lefts - 1] <= right[0]) {
        copy(target, left, lefts);
        copy(target + lefts, right, rights);
        return;
    }
    if (right[rights - 1] <= left[0]) {
        copy(target, right, rights);
        copy(target + rights, left, lefts);
        return;
    }
    if (rights < lefts / SPARSE_MERGE) {
        /* Most values of the right run are between larger blocks of the left one. */
        for (idx i = 0; i < rights; i++) {
            idx count = count_up_to(left, lefts, right[i]);
            copy(target, left, count);
            target += count;
            left += count;
            lefts -= count;
            *target++ = right[i];
        }
        copy(target, left, lefts);
        return;
    }
    idx x = 0, x_last = lefts - 1, y = 0, y_last = rights - 1, low = 0, high = lefts + rights - 1, steps;
    while ((steps = min_idx(x_last - x + 1, y_last - y + 1)) > 0) {
        /* Each step takes one value, so one cursor of a pair follows from the other. */
        idx front = x + y, back = x_last + y_last;
        for (idx i = 0; i < steps; i++) {
            value_t a = left[x], b = right[front + i - x];
            target[low + i] = min_value(a, b);
            x += a <= b;
            a = left[back - i - y_last];
            b = right[y_last];
            target[high - i] = max_value(a, b);
            y_last -= a <= b;
        }
        y = front + steps - x;
        x_last = back - steps - y_last;
        low += steps;
        high -= steps;
    }
    /* At most one run has values left. */
    copy(target + low, left + x, x_last - x + 1);
    copy(target + low, right + y, y_last - y + 1);
}

/* How many of the first values after merging two ordered runs come from the left one */
static idx count_from_left(const value_t *left, idx lefts, const value_t *right, idx rights, idx first) {
    idx low = max_idx(0, first - rights), high = min_idx(first, lefts);
    while (low < high) {
        idx middle = low + (high - low) / 2;
        if (left[middle] < right[first - middle - 1]) low = middle + 1;
        else high = middle;
    }
    return low;
}

/*
 * Every merged page needs a tag until it is in its place: the number of this place. There is no table for
 * that. The tag is written into the page itself, by exchanging values: one bit for each pair that is half
 * a page apart. Reading it back sorts the page again. An exchange only shows if the two values differ:
 *
 *   - If the page is constant without as many values at both ends as the tag has bits, the tag is added in
 *     the middle of it.
 *   - Else all of the first pairs differ, or all of the last ones do. For if one of the first pairs is
 *     equal, all values from there to the middle of the page are, and so the last pairs differ.
 *
 * None of the exchanges changes which of these cases it is. No tag is 0, so 0 means that there is none.
 * The tags have enough bits for 2^39 values, which take 2 TB, and in smaller pages for LARGE values.
 */
enum { TAG_BITS = 31, LESS_TAG_BITS = 15 };
_Static_assert(PAGE > 4 * TAG_BITS && LESS_PAGE > 4 * LESS_TAG_BITS, "The pages are too small for the tags");
_Static_assert(LARGE / LESS_PAGE < 1 << LESS_TAG_BITS, "The tags are too small for the number of pages");

static int tag_bits(idx length) { return length == PAGE ? TAG_BITS : LESS_TAG_BITS; }

static value_t *tag_pairs(value_t *page, idx length) {
    const idx half = length / 2;
    const int bits = tag_bits(length);
    bool equal = false;
    for (int i = 0; i < bits; i++) equal |= page[i] == page[i + half];
    return equal ? page + half - bits : page;
}

static void write_tag(value_t *page, idx length, uint32_t tag) {
    const idx half = length / 2;
    const int bits = tag_bits(length);
    if (page[bits] == page[length - 1 - bits]) {
        page[half] = (value_t)((uvalue_t)page[half] ^ tag);
        return;
    }
    value_t *pairs = tag_pairs(page, length);
    for (int i = 0; i < bits; i++) {
        uvalue_t a = (uvalue_t)pairs[i], b = (uvalue_t)pairs[i + half], change = (a ^ b) & (0 - (uvalue_t)(tag >> i & 1));
        pairs[i] = (value_t)(a ^ change);
        pairs[i + half] = (value_t)(b ^ change);
    }
}

/* Returns the tag of a page and removes it. */
static uint32_t take_tag(value_t *page, idx length) {
    const idx half = length / 2;
    const int bits = tag_bits(length);
    if (page[bits] == page[length - 1 - bits]) {
        uint32_t tag = (uint32_t)((uvalue_t)page[half] ^ (uvalue_t)page[bits]);
        page[half] = page[bits];
        return tag;
    }
    value_t *pairs = tag_pairs(page, length);
    uint32_t tag = 0;
    for (int i = 0; i < bits; i++) {
        value_t a = pairs[i], b = pairs[i + half];
        tag |= (uint32_t)(a > b) << i;
        pairs[i] = min_value(a, b);
        pairs[i + half] = max_value(a, b);
    }
    return tag;
}

static void fetch_page(const value_t *page, idx length) {
    for (idx i = 0; i < length; i += 64 / (idx)sizeof(*page)) __builtin_prefetch(page + i);
}

/* Puts a page at its place, and then the one that was there at its own, until a place is free or is the end. */
static void move_pages(value_t *array, value_t *page, idx length, idx place, idx end, const idx *free_places) {
    while (place != end && !(place >= free_places[0] && place < free_places[1]) && place < free_places[2]) {
        value_t *other = array + place * length;
        fetch_page(other, length);
        for (idx i = 0; i < length; i++) {
            value_t value = other[i];
            other[i] = page[i];
            page[i] = value;
        }
        place = (idx)take_tag(page, length) - 1;
    }
    copy(array + place * length, page, length);
}

#ifndef THUNDERSORT_ROWS
/* So many values must follow in both runs, because whole vectors are read. */
#if defined(THUNDERSORT_AVX512_CODE) && !defined(THUNDERSORT_64)
enum { BEYOND_MERGE = 48 };
#else
enum { BEYOND_MERGE = 24 };
#endif
static bool merge_vectors(const value_t *left, idx lefts, const value_t *right, idx rights, value_t *target);
#endif

/* Merges a page from two ordered runs. So many of its values come from the left one. */
static void merge_page(const value_t *left, idx left_size, idx lefts, const value_t *right, idx right_size, idx length, value_t *target) {
    const idx rights = length - lefts;
#ifndef THUNDERSORT_ROWS
    if (min_idx(lefts, rights) >= length / SPARSE_MERGE && left_size - lefts >= BEYOND_MERGE && right_size - rights >= BEYOND_MERGE
        && merge_vectors(left, lefts, right, rights, target)) return;
#else
    (void)left_size;
    (void)right_size;
#endif
    merge(left, lefts, right, rights, target);
}

/*
 * Merges two neighbouring ordered runs of several pages. Each merged page goes to the next place on the
 * left or on the right side where a page has been read completely. That is possible for all but
 * SPARE_PAGES of them, which wait in the space. At the end every page is moved to its place.
 */
static void merge_pages(value_t *array, idx middle, idx size, value_t *space, idx length) {
    idx pages = size / length, x = 0, y = middle, first_right = (middle + length - 1) / length;
    idx left_used = 0, right_used = first_right, waiting[SPARE_PAGES];
    int count = 0;
    for (idx i = 0; i < pages; i++) {
        value_t *place;
        if (left_used < x / length) place = array + left_used++ * length;
        else if (right_used < y / length) place = array + right_used++ * length;
        else place = space + count * length;
        idx lefts = count_from_left(array + x, middle - x, array + y, size - y, length);
        merge_page(array + x, middle - x, lefts, array + y, size - y, length, place);
        x += lefts;
        y += length - lefts;
        if (place == space + count * length) waiting[count++] = i;
        else write_tag(place, length, (uint32_t)i + 1);
    }
    value_t *rest = space + SPARE_PAGES * length;
    merge(array + x, middle - x, array + y, size - y, rest);
    copy(array + pages * length, rest, size - pages * length);

    /* First the pages that wait, each of which ends with a place that is free. Then the others go round. */
    const idx free_places[] = {left_used, first_right, right_used}, none[] = {0, 0, pages};
    for (int i = 0; i < count; i++) move_pages(array, space + i * length, length, waiting[i], -1, free_places);
    for (idx i = 0; i < pages; i++) {
        value_t *page = array + i * length;
        idx place = (idx)take_tag(page, length) - 1;
        if (place < 0 || place == i) continue;
        copy(space, page, length);
        move_pages(array, space, length, place, i, none);
    }
}

/* Merges the ordered values of rest, which are not in the array, into the ordered values before them. */
static void merge_back(value_t *array, idx kept, const value_t *rest, idx count) {
    idx left = kept, right = count, out = kept + count;
    if (count < kept / SPARSE_MERGE) {
        for (; right > 0; right--) {
            idx first = count_up_to_from_back(array, left, rest[right - 1]);
            out -= left - first;
            memmove(array + out, array + first, (size_t)(left - first) * sizeof(*array));
            left = first;
            array[--out] = rest[right - 1];
        }
        return;
    }
    while (left > 0 && right > 0) {
        value_t a = array[left - 1], b = rest[right - 1];
        array[--out] = max_value(a, b);
        left -= a > b;
        right -= a <= b;
    }
    copy(array, rest, right);
}

/*
 * Merges a few ordered values at the end of the array, but more than the space holds, into the ordered values before
 * them. The largest ones are in the space, and leave a gap behind the others. When the gap is filled, the others move
 * to the front of the places that became free, so that the gap is behind them again.
 */
static NOT_INLINE void merge_few_back(value_t *array, idx kept, idx count, value_t *space, idx room) {
    idx left = kept, waiting = kept, waiting_end = kept + count, out = waiting_end, held = 0;
    while (waiting < waiting_end) {
        if (held <= room / 2) {
            const idx more = min_idx(room - held, waiting_end - waiting);
            memmove(space + more, space, (size_t)held * sizeof(*space));
            waiting_end -= more;
            copy(space, array + waiting_end, more);
            held += more;
            continue;
        }
        const idx first = count_up_to_from_back(array, left, space[held - 1]);
        for (;;) {
            if (out == waiting_end) {
                memmove(array + left, array + waiting, (size_t)(waiting_end - waiting) * sizeof(*array));
                waiting_end -= waiting - left;
                waiting = left;
            }
            if (left == first) break;
            const idx moved = min_idx(left - first, out - waiting_end);
            left -= moved;
            out -= moved;
            copy(array + out, array + left, moved);
        }
        array[--out] = space[--held];
    }
    merge_back(array, left, space, held);
}

/* The same for ordered values that come before the others, which end at the end of the array. */
static void merge_front(value_t *array, idx size, const value_t *rest, idx count) {
    idx left = 0, right = count, out = 0;
    while (left < count && right < size) {
        value_t a = rest[left], b = array[right];
        array[out++] = min_value(a, b);
        left += a <= b;
        right += a > b;
    }
    copy(array + out, rest + left, count - left);
}

/* Merges [0, middle) and [middle, size), which are ordered, without a second copy of either. The space is for a few pages. */
static void merge_in_place(value_t *array, idx middle, idx size, value_t *space, idx page) {
    const idx room = (SPARE_PAGES + 1) * page;
    if (middle > 0 && middle < size && array[middle - 1] > array[middle]) {
        /* The values at both ends that are in place already */
        idx skipped = count_up_to(array, middle, array[middle]);
        array += skipped;
        middle -= skipped;
        size -= skipped;
        while (array[size - 1] >= array[middle - 1]) {
            /* Not worth a search: this ends soon or saves a lot. */
            size--;
        }
        idx rights = size - middle;
        if (size <= room) {
            copy(space, array, size);
            merge(space, middle, space + middle, rights, array);
            return;
        }
        if (rights <= room) {
            copy(space, array + middle, rights);
            merge_back(array, middle, space, rights);
            return;
        }
        if (middle <= room) {
            copy(space, array, middle);
            merge_front(array, size, space, middle);
            return;
        }
        if (rights < middle / SPARSE_MERGE && rights <= FEW_ROOMS * room) {
            merge_few_back(array, middle, rights, space, room);
            return;
        }
        merge_pages(array, middle, size, space, page);
        return;
    }
}

/* Merges neighbouring ordered runs, the two shortest ones first. Without recursion, any lengths need the same stack. */
static void merge_runs(value_t *array, idx *starts, int runs, value_t *space, idx page) {
    for (; runs > 1; runs--) {
        int shortest = 0;
        for (int i = 1; i < runs - 1; i++) {
            if (starts[i + 2] - starts[i] < starts[shortest + 2] - starts[shortest]) shortest = i;
        }
        const idx start = starts[shortest];
        merge_in_place(array + start, starts[shortest + 1] - start, starts[shortest + 2] - start, space, page);
        for (int i = shortest + 1; i < runs; i++) starts[i] = starts[i + 1];
    }
}

/* These have their own functions, so that the space is only on the stack while something is merged. */
static NOT_INLINE void merge_with_buffer(value_t *array, idx *starts, int runs) {
    value_t space[SPACE];
    merge_runs(array, starts, runs, space, PAGE);
}

static NOT_INLINE void merge_with_less(value_t *array, idx *starts, int runs) {
    value_t space[LESS_SPACE];
    merge_runs(array, starts, runs, space, LESS_PAGE);
}

static void merge_all(value_t *array, idx *starts, int runs, value_t *space) {
    if (space) merge_runs(array, starts, runs, space, PAGE);
    else if (starts[runs] < LARGE) merge_with_less(array, starts, runs);
    else merge_with_buffer(array, starts, runs);
}

/* Sorts the array by merging if it consists of a few ordered runs, else returns false. */
static NOT_INLINE bool merge_few_runs(value_t *array, idx first_end, idx size, int limit, value_t *space) {
    if (size < 512) {
        /* Searching must stay cheap for small arrays, so require a long first run. */
        if (first_end < size / 8) return false;
        limit = 4;
    }
    idx starts[MAX_RUNS + 1] = {0};
    int runs = 0;
    for (idx end = first_end; ; end = ordered_run(array, end, size)) {
        starts[++runs] = end;
        if (end == size) break;
        if (runs == limit) return false;
    }
    merge_all(array, starts, runs, space);
    return true;
}

#ifdef THUNDERSORT_WIDE
/*
 * Counts descents between values that are far apart. Neighbours can be in order although the whole
 * is not, as in ordered blocks that follow each other in any order. The distances are uneven
 * because the blocks can have equal lengths.
 */
static int far_descents(const value_t *array, idx size, int samples) {
    idx step = (size - 1) / samples;
    int descents = 0;
    value_t last = array[0];
    for (int i = 1; i <= samples; i++) {
        idx position = i < samples ? i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32) : size - 1;
        descents += array[position] < last;
        last = array[position];
    }
    return descents;
}
#endif

/* --------------------------------------------------------------------- vector instructions */

/* The sort in the folder avx512 for the same values */
#if defined(THUNDERSORT_ROWS)
#define AVX512_SORT thundersort_avx512_rows
#define AVX512_PARALLEL_SORT thundersort_avx512_rows_parallel
#elif defined(THUNDERSORT_64)
#define AVX512_SORT thundersort_avx512_64
#define AVX512_PARALLEL_SORT thundersort_avx512_64_parallel
#else
#define AVX512_SORT thundersort_avx512_32
#define AVX512_PARALLEL_SORT thundersort_avx512_32_parallel
#endif
__attribute__((visibility("hidden"))) int AVX512_SORT(void *array, size_t size, int type);
__attribute__((visibility("hidden"))) int AVX512_PARALLEL_SORT(void *array, size_t size, int type, int threads);

#ifdef THUNDERSORT_AVX512_CODE
#define HAS_VECTORS true       /* The other version has looked. */
#ifdef THUNDERSORT_ROWS
#include "../avx512/thundersort_rows_avx512.h"
#else
#include "../avx512/thundersort_avx512.h"
#endif
#else
#define HAS_VECTORS __builtin_cpu_supports("avx2")
#ifdef THUNDERSORT_ROWS
#include "../avx2/thundersort_rows_avx2.h"
#else
#include "../avx2/thundersort_avx2.h"
#endif
#endif

#if defined(THUNDERSORT_AVX512) && !defined(THUNDERSORT_AVX512_CODE)
#ifdef THUNDERSORT_IMITATE_AVX512
#define HAS_AVX512 true
#else
#define HAS_AVX512 (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") \
                    && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl"))
#endif
#else
#define HAS_AVX512 false
#endif

#ifndef THUNDERSORT_WIDE
#ifdef SORTS_WHOLE_ROWS
/* Sorts at most VECTOR_SMALL values in the space, which is aligned for vectors, and puts them back. */
VECTOR_CODE static void sort_in_space(value_t *array, idx size, value_t *space) {
    if (size <= 4 * LANES) {
        vector_small_sort(array, array, size, VALUE_MIN);
        return;
    }
    const idx last = size - LANES;
    for (idx i = 0; i < last; i += LANES) store(space + i, load(array + i));
    store(space + last, load(array + last));
    sort_whole_rows(space, size);
    const vector_t highest = load(space + last);
    for (idx i = 0; i < last; i += LANES) store(array + i, load(space + i));
    store(array + last, highest);
}

/* Sorts more different values. They are split until the parts are small enough. */
VECTOR_CODE static NOT_INLINE void sort_more_tags(value_t *tags, idx size, value_t *space) {
    while (size > VECTOR_SMALL) {
        const idx low = partition_in_place(tags, size, vector_pivot(tags, size, VALUE_MIN, UINT32_MAX), INTEGERS);
        if (low <= size - low) {
            sort_in_space(tags, low, space);
            tags += low;
            size -= low;
        } else {
            sort_in_space(tags + low, size - low, space);
            size = low;
        }
    }
    sort_in_space(tags, size, space);
}
#endif

/*
 * For the other files: sorts a few different values without any order. They are at the start of an array
 * for a multiple of 32 values, which is aligned for vectors. The space has at least twice their size and is
 * only used for more than VECTOR_SMALL values. That saves the stack the room for these.
 */
void sort_tags(value_t *tags, idx size, void *space) {
    if (size > VECTOR_SMALL) {
#ifdef SORTS_WHOLE_ROWS
        const uintptr_t alignment = sizeof(vector_t);
        sort_more_tags(tags, size, (value_t *)(((uintptr_t)space + alignment - 1) / alignment * alignment));
#else
        (void)space;
        quicksort(tags, size, VALUE_MIN, VALUE_MAX, new_part(INTEGERS, max_splits(size), false, 0));
#endif
        return;
    }
#ifdef SORTS_WHOLE_ROWS
    if (size > 4 * LANES) {
        sort_whole_rows(tags, size);
        return;
    }
#endif
    vector_small_sort(tags, tags, size, VALUE_MIN);
}
#endif

/* For pairs that are packed into the first half of their array: their sort is called by another one. */
enum { DEEPER = 8 };

/* Sorts values without any order by vector instructions. The depth tells how much of the stack is in use. */
static void sort_unordered(value_t *array, idx size, int type, const value_t *range, int depth) {
    value_t bounds[2] = {VALUE_MIN, VALUE_MAX};
    if (range) {
        bounds[0] = range[0];
        bounds[1] = range[1];
    } else if (RANGE_HELPS || size > VECTOR_SMALL) {
        vector_range(array, size, bounds);
    }
#ifdef THUNDERSORT_ROWS
    sort_pairs(array, size, key_of(bounds[0]), key_of(bounds[1]), new_part(type, row_bits(bounds), max_splits(size), true, depth, size >= LARGE));
#else
    quicksort(array, size, bounds[0], bounds[1], new_part(type, max_splits(size), true, depth));
#endif
}

/* ------------------------------------------------------------------------ misplaced values */

static bool sort(value_t *array, idx size, int type, const value_t *range, value_t *space);

/*
 * The values that were taken out of the array. If there are too many for the buffer, the first ones are
 * put aside in batches, in the gap that taking them out leaves in the array.
 */
typedef struct {
    value_t *values;
    idx room, batch;           /* for so many values, of which so many are put aside at a time */
    idx count;
    idx aside, aside_end;      /* where the batches are in the array */
} taken_t;

/* Puts the first batch in the space aside, between the kept values and those that are still to be read. */
static NOT_INLINE void put_aside(value_t *array, idx read, taken_t *taken) {
    const idx batch = taken->batch;
    if (taken->aside == taken->aside_end) taken->aside = taken->aside_end = read;
    idx place = taken->aside_end;
    if (read - place >= batch) taken->aside_end += batch;
    else place = taken->aside -= batch;
    copy(array + place, taken->values, batch);
    taken->count -= batch;
    memmove(taken->values, taken->values + batch, (size_t)taken->count * sizeof(*array));
}

/* Fills the gap with all values that were taken out. */
static void put_back(value_t *array, idx kept, const taken_t *taken) {
    bool batches = taken->aside < taken->aside_end;
    idx before = batches ? taken->aside - kept : taken->count;
    copy(array + kept, taken->values, before);
    if (batches) copy(array + taken->aside_end, taken->values + before, taken->count - before);
}

/*
 * Keeps an ascending subsequence at the front of the array and moves the values that break it to the
 * end. Returns the number of values that were kept, or -1 once too many are out of place.
 */
static NOT_INLINE idx take_misplaced(value_t *array, idx size, value_t *space, idx room) {
    taken_t taken;
    taken.values = space;
    taken.room = room;
    taken.batch = room / 2 - 2 * MAX_REJECTED;
    taken.count = taken.aside = taken.aside_end = 0;
    idx read = 1, kept = 1, rejected = 0;
    value_t last = array[0];
    while (read < size) {
        /* The kept values must not reach those that were put aside. */
        idx end = size;
        if (taken.aside < taken.aside_end) {
            if (kept == taken.aside) {
                /* The gap has room for another batch after them. */
                copy(array + taken.aside_end, array + taken.aside, taken.batch);
                taken.aside += taken.batch;
                taken.aside_end += taken.batch;
            }
            end = min_idx(size, read + taken.aside - kept);
        }
        const idx start = read;
#ifdef THUNDERSORT_ROWS
        /* Most values stay, so four of them share a branch. */
        for (; read + 4 <= end; read += 4, kept += 4) {
            const value_t a = array[read], b = array[read + 1], c = array[read + 2], d = array[read + 3];
            if (!((last <= a) & (a <= b) & (b <= c) & (c <= d))) break;
            array[kept] = a;
            array[kept + 1] = b;
            array[kept + 2] = c;
            array[kept + 3] = last = d;
        }
        for (; read < end && array[read] >= last; read++) array[kept++] = last = array[read];
#else
        if (array[read] >= last) {
            const idx count = move_ascending(array + kept, array + read, end - read);
            read += count;
            kept += count;
            last = array[read - 1];
        }
#endif
        if (read > start) rejected = 0;
        if (read == end) continue;
        const value_t value = array[read];
        if (rejected == 0 && kept > 1 && array[kept - 2] <= value) {
            /* The last kept value was the misplaced one. */
            taken.values[taken.count++] = last;
            array[kept - 1] = last = value;
            read++;
        } else if (rejected < MAX_REJECTED) {
            taken.values[taken.count++] = value;
            read++;
            rejected++;
        } else {
            /* The kept values are too large for what follows, so take those out instead. The
               rejected values are still in place just before read. */
            value_t largest = array[read - 1];
            for (idx i = read - rejected; i < read; i++) largest = max_value(largest, array[i]);
            read -= rejected;
            taken.count -= rejected;
            rejected = 0;
            do {
                taken.values[taken.count++] = array[--kept];
                if (taken.count == room) put_aside(array, read, &taken);
            } while (kept > 0 && array[kept - 1] > largest && read - kept <= size / 8);
            last = kept > 0 ? array[kept - 1] : VALUE_MIN;
        }
        if (read - kept > 16 + read / 8) {
            put_back(array, kept, &taken);
            return -1;
        }
        if (taken.count == room) put_aside(array, read - rejected, &taken);
    }
    put_back(array, kept, &taken);
    return kept;
}

static NOT_INLINE idx move_misplaced(value_t *array, idx size) {
    value_t space[TAKEN];
    return take_misplaced(array, size, space, TAKEN);
}

static NOT_INLINE idx move_with_less(value_t *array, idx size) {
    value_t space[LESS_TAKEN];
    return take_misplaced(array, size, space, LESS_TAKEN);
}

#ifndef THUNDERSORT_ROWS
/* Values that are repaired by insertion move fewer places than NEAR, and at most one on average after the free ones. */
enum { NEAR = 64, FREE_MOVES = 4096 };

/*
 * Sorts values that are all near the places where they belong, by insertion. The first ones are ordered already.
 * Returns false as soon as one has to move NEAR places or more, or if they move by more than one place on average.
 * The values then have another order. The moves are counted on from an earlier call for the values before.
 */
ALWAYS_INLINE bool insert_after(value_t *array, idx ordered, idx size, idx *free_moves) {
    idx i = ordered - 1, moves = *free_moves;
    i += move_ascending(array + i, array + i, size - i);
    while (i < size) {
        const value_t value = array[i];
        const idx start = i, end = max_idx(0, i - NEAR);
        do {
            array[i] = array[i - 1];
            i--;
        } while (i > end && array[i - 1] > value);
        array[i] = value;
        if (i == end && i > 0) return false;
        moves += i - start;
        if (moves + start < 0) return false;
        i = start + 1;
        /* The values after a misplaced one are often out of order as well, so the next one comes before a search. */
        if (i < size && array[i - 1] <= array[i]) i += move_ascending(array + i, array + i, size - i);
    }
    *free_moves = moves;
    return true;
}

static NOT_INLINE bool insert_neighbours(value_t *array, idx size) {
    idx free_moves = FREE_MOVES;
    return insert_after(array, 1, size, &free_moves);
}

#ifdef THUNDERSORT_PARALLEL
/* For batches. The version above is faster as a function of its own. */
static NOT_INLINE bool insert_more_neighbours(value_t *array, idx ordered, idx size, idx *free_moves) {
    return insert_after(array, ordered, size, free_moves);
}
#endif
#endif

/* Sorts the array by merging the misplaced values with the others if there are few, else returns false. */
static bool merge_misplaced(value_t *array, idx size, value_t *space) {
    idx kept = size < LARGE ? move_with_less(array, size) : move_misplaced(array, size);
    if (kept < 0) return false;
    sort(array + kept, size - kept, INTEGERS, NULL, space);
    idx starts[] = {0, kept, size};
    merge_all(array, starts, 2, space);
    return true;
}

/* ------------------------------------------------------------------------------------ sort */

/*
 * Sorts values that stand for numbers of the given type. Returns whether these numbers are in the array
 * afterwards, instead of the values. The range is the smallest and the largest value, or NULL. The space is
 * NULL, or has room for as many values as the array, which saves the stack the one for merging.
 */
static bool sort(value_t *array, idx size, int type, const value_t *range, value_t *space) {
    if (size < 2) return false;
    idx run = ascending_run(array, size);
    if (run == size) return false;
    if (size < VECTOR_TINY) {
        insertion_sort(array, 0, run, size);
        return false;
    }
    /* The networks are faster than looking for more order. */
    if (size <= VECTOR_SMALL || (size <= FEW_CHECKS && has_many_runs(array, 8))) {
        sort_unordered(array, size, type, range, space ? DEEPER : 1);
        return true;
    }

    /* Neighbouring pairs spread over the array show how much order there is. */
    enum { PAIRS = 32 };
    int descents = 0;
    for (idx i = 0, step = (size - 1) / PAIRS; i < PAIRS; i++) descents += array[i * step + 1] < array[i * step];
#ifdef THUNDERSORT_WIDE
    int far = far_descents(array, size, PAIRS);
    const bool ordered = (descents <= PAIRS / 8 && far <= PAIRS / 4)
        || (descents >= PAIRS - PAIRS / 8 && far >= PAIRS - PAIRS / 4);
#endif
    if (descents >= PAIRS - PAIRS / 8) {
        reverse(array, 0, size);
        run = ascending_run(array, size);
        if (run == size) return false;
        descents = PAIRS - descents;
#ifdef THUNDERSORT_WIDE
        far = PAIRS - far;
#endif
    }
    if (run == 1) run = ordered_run(array, 0, size);
    bool nearly_sorted = descents <= PAIRS / 8;
    int most_runs = nearly_sorted ? 4 : MAX_RUNS;
#ifdef THUNDERSORT_WIDE
    nearly_sorted = nearly_sorted && ordered;
    if (far > 0) most_runs = MAX_RUNS;
#endif
    if (!has_many_runs(array, most_runs) && merge_few_runs(array, run, size, most_runs, space)) return false;
#ifndef THUNDERSORT_ROWS
    if (nearly_sorted && insert_neighbours(array, size)) return false;
#endif
    if (nearly_sorted && merge_misplaced(array, size, space)) return false;
    sort_unordered(array, size, type, range, space ? DEEPER : 1);
    return true;
}

static int sort_with(void *array, size_t size, int type, value_t *space) {
    if (HAS_AVX512) return AVX512_SORT(array, size, type);
    if (!HAS_VECTORS) return -1;
#ifdef FIRST_NORMAL
    if (type == FLOATS && size >= VECTOR_TINY && size <= VECTOR_SMALL && all_regular(array, (idx)size)) {
        /* With this minimum, the networks add nothing to the numbers. */
        vector_small_sort(array, array, (idx)size, (value_t)FIRST_NORMAL);
        return 0;
    }
#endif
    if (size > FEW_CHECKS && looks_unordered(array, (idx)size, type)
        && vector_sort_numbers(array, (idx)size, type, space ? DEEPER : 0)) return 0;
    if (type != INTEGERS && size > IN_ORDER && numbers_in_order(array, (idx)size, type)) return 0;
    value_t range[2];
    const bool known = type != INTEGERS;
    if (known) vector_to_keys(array, (idx)size, type, range);
    if (!sort(array, (idx)size, type, known ? range : NULL, space)) from_keys(array, (idx)size, type);
    return 0;
}

static int sort_type(void *array, size_t size, int type) { return sort_with(array, size, type, NULL); }

#if defined(THUNDERSORT_64) && !defined(THUNDERSORT_ROWS)
/* For a sample of the keys of rows */
VECTOR_CODE void sort_keys(int64_t *keys) { sort_sample(keys, VALUE_MIN, offset(VALUE_MAX, VALUE_MIN)); }

/* For keys with row numbers that are packed into the first half of their array. The other half is free. */
void sort_packed_values(int64_t *array, idx size) { sort_with(array, (size_t)size, INTEGERS, array + size); }
#endif

#ifdef THUNDERSORT_PARALLEL
#include "thundersort_parallel.h"
#endif

#if defined(THUNDERSORT_AVX512_CODE)
int AVX512_SORT(void *array, size_t size, int type) { return sort_type(array, size, type); }
#ifdef THUNDERSORT_PARALLEL
int AVX512_PARALLEL_SORT(void *array, size_t size, int type, int threads) { return sort_parallel(array, size, type, threads); }
#endif
#elif defined(THUNDERSORT_ROWS)
int thundersort_int64_rows(thundersort_int64_row *array, size_t size) { return sort_type(array, size, INTEGERS); }
int thundersort_uint64_rows(thundersort_uint64_row *array, size_t size) { return sort_type(array, size, UNSIGNED); }
int thundersort_double_rows(thundersort_double_row *array, size_t size) { return sort_type(array, size, FLOATS); }
#ifdef THUNDERSORT_PARALLEL
int thundersort_int64_rows_parallel(thundersort_int64_row *array, size_t size, int threads) { return sort_parallel(array, size, INTEGERS, threads); }
int thundersort_uint64_rows_parallel(thundersort_uint64_row *array, size_t size, int threads) { return sort_parallel(array, size, UNSIGNED, threads); }
int thundersort_double_rows_parallel(thundersort_double_row *array, size_t size, int threads) { return sort_parallel(array, size, FLOATS, threads); }
#endif
#elif defined(THUNDERSORT_64)
int thundersort_int64(int64_t *array, size_t size) { return sort_type(array, size, INTEGERS); }
int thundersort_uint64(uint64_t *array, size_t size) { return sort_type(array, size, UNSIGNED); }
int thundersort_double(double *array, size_t size) { return sort_type(array, size, FLOATS); }
#ifdef THUNDERSORT_PARALLEL
int thundersort_int64_parallel(int64_t *array, size_t size, int threads) { return sort_parallel(array, size, INTEGERS, threads); }
int thundersort_uint64_parallel(uint64_t *array, size_t size, int threads) { return sort_parallel(array, size, UNSIGNED, threads); }
int thundersort_double_parallel(double *array, size_t size, int threads) { return sort_parallel(array, size, FLOATS, threads); }
#endif
#else
int thundersort(int *array, size_t size) { return sort_type(array, size, INTEGERS); }
int thundersort_uint32(uint32_t *array, size_t size) { return sort_type(array, size, UNSIGNED); }
int thundersort_float(float *array, size_t size) { return sort_type(array, size, FLOATS); }
#ifdef THUNDERSORT_PARALLEL
int thundersort_parallel(int *array, size_t size, int threads) { return sort_parallel(array, size, INTEGERS, threads); }
int thundersort_uint32_parallel(uint32_t *array, size_t size, int threads) { return sort_parallel(array, size, UNSIGNED, threads); }
int thundersort_float_parallel(float *array, size_t size, int threads) { return sort_parallel(array, size, FLOATS, threads); }
#endif
#endif
