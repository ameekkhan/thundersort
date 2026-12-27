/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Compares thundersort with qsort on many kinds of data. Includes the source file, to reach the parts
 * that only large arrays use. With -DTHUNDERSORT_64 it tests 64-bit values, and with
 * -DTHUNDERSORT_ROWS 64-bit keys with row numbers.
 *
 * Usage: test_adaptive [seed] [small|large|all|parallel] [shape]
 * With a shape from 0 to 25, it only tests this kind of data. "parallel" tests the sort with several threads,
 * and needs -DTHUNDERSORT_PARALLEL -pthread. With -DTHUNDERSORT_AVX512_CODE it tests the version for AVX-512. To do
 * this on a processor without these instructions, add -DTHUNDERSORT_IMITATE_AVX512 -Itests.
 */
#ifdef THUNDERSORT_PARALLEL
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef THUNDERSORT_PARALLEL
/* Every fail_every-th allocation fails, or none if it is 0. */
static unsigned fail_every, allocations;
static void *test_malloc(size_t size) { return fail_every && ++allocations % fail_every == 0 ? NULL : malloc(size); }
#define THUNDERSORT_MALLOC test_malloc
/* The same for threads that cannot be started */
#include <pthread.h>
static unsigned threads_left = -1u;
static int test_create(pthread_t *thread, const pthread_attr_t *attributes, void *(*function)(void *), void *argument) {
    if (threads_left == 0) return 1;
    threads_left--;
    return pthread_create(thread, attributes, function, argument);
}
#define pthread_create test_create
#endif
#define THUNDERSORT_PAGE 128
#define THUNDERSORT_LARGE 6000
#include "thundersort.c"

static uint64_t state;
static uint32_t next32(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (uint32_t)(state >> 32);
}
static int compare(const void *a, const void *b) {
    value_t x = *(const value_t *)a, y = *(const value_t *)b;
    return (x > y) - (x < y);
}

enum { SHAPES = 26 };
static int value(int shape, uint32_t i, uint32_t n) {
    uint32_t r = next32(), s = next32();
    switch (shape) {
        case 0: return (int)r;
        case 1: return (int)(r % 1000001);
        case 2: return (int)(r % 21) - 10;
        case 3: return (int)(r % n);
        case 4: return 7;
        case 5: return (int)i;
        case 6: return -(int)i;
        case 7: return i % 2 ? INT32_MIN : INT32_MAX;
        case 8: return s % 100 ? (int)i : (int)r;
        case 9: return s % 100 ? -(int)i : (int)r;
        case 10: return i + 20 < n ? (int)i : (int)r;
        case 11: return i < n / 2 ? (int)i : (int)(n - i);
        case 12: return (int)(i % (n / 5 + 1));
        case 13: return (int)(i % (n / 50 + 1));
        case 14: return (int)(r >> (s & 31));
        case 15: return (int)((s & 7) * 500000000u + r % 1000);
        case 16: return s % 100 ? 0 : (int)r;
        case 17: return (int)(1u << (r & 31));
        case 18: return (int)(r & 0xFFFFF000u);
        case 19: return s % 50 ? (int)(r % 1000) : (int)r;
        case 20: return (int)((r & 0x80000001u) | (s % 3) << 16);
        case 21: return (int)(i * 16 + r % 64);
        case 22: return (int)(i / 3);
        case 23: return (int)((i % 3) * 1000000u + i);
        case 24: return s & 1 ? INT32_MAX - (int)(r % 5) : INT32_MIN + (int)(r % 5);
        default: return (int)((r % 16) * 0x10000001u);
    }
}

/*
 * The 64-bit values are the same ones in either half, or in the upper half with their position. So are the
 * keys with row numbers, which are the position, or random, or the value while the keys are nearly all equal.
 */
static value_t wide(int number, uint32_t i, int variant) {
#if defined(THUNDERSORT_ROWS)
    uint64_t v = (uint64_t)(int64_t)number, random = (uint64_t)next32() << 32 | next32();
    uint64_t key = variant == 0 ? v : variant == 1 ? v << 32 | next32() : variant == 2 ? v * UINT64_C(0x100000001) : random % 100 == 0;
    uint64_t row = variant < 2 ? i : variant == 2 ? random : v;
    return (value_t)((uvalue_t)key << 64 | row);
#elif defined(THUNDERSORT_64)
    uint64_t v = (uint64_t)(int64_t)number;
    return (int64_t)(variant == 0 ? v : variant == 1 ? v << 32 | i : variant == 2 ? v * UINT64_C(0x100000001) : v << 32 | next32());
#else
    (void)i; (void)variant;
    return number;
#endif
}

static long checks;
static int variant;
static void check(const value_t *actual, const value_t *expected, uint32_t n, const char *what, int shape) {
    checks++;
    if (!n || !memcmp(actual, expected, n * sizeof(value_t))) return;
    fprintf(stderr, "FAILED: %s, shape %d, n=%u\n", what, shape, n);
    exit(1);
}

/* The same for every order of the values, and practically always different for other values. */
static uint64_t fingerprint(const value_t *array, uint32_t n) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t x = (uint64_t)array[i] + UINT64_C(0x9E3779B97F4A7C15);
#ifdef THUNDERSORT_ROWS
        x += (uint64_t)(array[i] >> 64) * UINT64_C(0xD6E8FEB86659FD93);
#endif
        x = (x ^ x >> 30) * UINT64_C(0xBF58476D1CE4E5B9);
        x = (x ^ x >> 27) * UINT64_C(0x94D049BB133111EB);
        sum += x ^ x >> 31;
    }
    return sum;
}

/* Writes tags into ordered pages of both lengths and reads them back. */
static void test_tags(int shape, uint32_t n, const value_t *expected) {
    value_t page[PAGE];
    for (uint32_t start = 0; start + PAGE <= n; start += 1 + next32() % PAGE) {
        const uint32_t length = next32() % 2 ? PAGE : LESS_PAGE, most = (UINT32_C(1) << tag_bits(length)) - 1;
        /* Also pages with long runs of equal values, wherever these are */
        uint32_t equal = next32() % (length + 1), from = next32() % (length + 1 - equal);
        for (int longer = 0; longer < 2; longer++) {
            const uint32_t tags[] = {0, 1, 1 + next32() % 1000, most, next32() & most};
            for (int i = 0; i < 5; i++) {
                value_t before[PAGE];
                memcpy(before, expected + start, sizeof(before));
                if (longer) for (uint32_t j = 0; j < equal; j++) before[from + j] = before[from];
                memcpy(page, before, sizeof(page));
                write_tag(page, length, tags[i]);
                if (take_tag(page, length) != tags[i]) { printf("take_tag failed for n = %u, shape %d\n", n, shape); exit(1); }
                check(page, before, PAGE, "take_tag", shape);
            }
        }
    }
}

/* Merges two ordered runs of the input, and sorts it by taking out misplaced values if there are few. */
static void test_merge(int shape, uint32_t n, const value_t *input, const value_t *expected, value_t *actual) {
    size_t bytes = n * sizeof(value_t);
    value_t space[SPACE];
    const uint32_t middles[] = {next32() % n, n / 2, n - next32() % min_idx(n, 300), next32() % min_idx(n, 300), next32() % n / PAGE * PAGE};
    for (int i = 0; i < 5; i++) {
        /* Smaller pages have tags for smaller arrays only. */
        const idx page = n < LARGE && next32() % 2 ? LESS_PAGE : PAGE;
        /* One of them is enough for each kind of large data. */
        if (n > 100000 && i != (shape + (int)(n % 5)) % 5) continue;
        memcpy(actual, input, bytes);
        /* Runs that are far apart, or of which one contains the other */
        if (i == 4) qsort(actual, n, sizeof(value_t), compare), reverse(actual, 0, n);
        qsort(actual, middles[i], sizeof(value_t), compare);
        qsort(actual + middles[i], n - middles[i], sizeof(value_t), compare);
        merge_in_place(actual, middles[i], n, space, page);
        check(actual, expected, n, "merge_in_place", shape);
    }
    /* A few values from the right, with little space for them */
    for (idx room = 2; room <= 128 && n > 1; room = room * 3 + 1) {
        const idx count = 1 + (idx)(next32() % min_idx(n - 1, FEW_ROOMS * room)), middle = (idx)n - count;
        value_t *few = malloc((size_t)room * sizeof(*few));
        if (!few) exit(1);
        memcpy(actual, input, bytes);
        qsort(actual, middle, sizeof(value_t), compare);
        qsort(actual + middle, count, sizeof(value_t), compare);
        merge_few_back(actual, middle, count, few, room);
        check(actual, expected, n, "merge_few_back", shape);
        free(few);
        if (n > 100000) break;
    }
    memcpy(actual, input, bytes);
    if (merge_misplaced(actual, n, NULL)) check(actual, expected, n, "merge_misplaced", shape);
    else if (fingerprint(actual, n) != fingerprint(input, n)) { printf("merge_misplaced changed values for n = %u, shape %d\n", n, shape); exit(1); }
}

/* Merges runs of any lengths, and sorts with a space instead of the stack. It has no more room than needed. */
static void test_space(int shape, uint32_t n, const value_t *input, const value_t *expected, value_t *actual) {
    const size_t bytes = n * sizeof(value_t);
    value_t *space = malloc(bytes);
    if (!space) exit(1);
    memcpy(actual, input, bytes);
    if (!sort(actual, n, FLOATS, NULL, space)) from_keys(actual, n, FLOATS);
    to_keys(actual, n, FLOATS);
    check(actual, expected, n, "sort with space", shape);

    const int runs = 1 + (int)(next32() % (uint32_t)min_idx(MAX_RUNS, n));
    idx starts[MAX_RUNS + 1] = {0};
    for (int i = 1; i <= runs; i++) {
        /* At least one value for each run. Every other time, the lengths shrink by half. */
        const idx left = n - starts[i - 1], most = left - (runs - i);
        starts[i] = i == runs ? n : starts[i - 1] + max_idx(1, variant % 2 ? min_idx(left / 2, most) : 1 + (idx)(next32() % (uint32_t)most));
    }
    memcpy(actual, input, bytes);
    for (int i = 0; i < runs; i++) qsort(actual + starts[i], (size_t)(starts[i + 1] - starts[i]), sizeof(value_t), compare);
    merge_all(actual, starts, runs, variant < 2 ? space : NULL);
    check(actual, expected, n, "merge_all", shape);
    free(space);
}

static void test(int shape, uint32_t n, value_t *input, value_t *expected, value_t *actual) {
    size_t bytes = n * sizeof(value_t);
    variant = (variant + 1) % 4;
    for (uint32_t i = 0; i < n; i++) input[i] = wide(value(shape, i, n), i, variant);
    memcpy(expected, input, bytes);
    qsort(expected, n, sizeof(value_t), compare);

    for (int type = INTEGERS; type <= FLOATS; type++) {
        memcpy(actual, input, bytes);
        from_keys(actual, n, type);
        sort_type(actual, n, type);
        to_keys(actual, n, type);
        check(actual, expected, n, "thundersort", shape);
    }
    memcpy(actual, input, bytes);
    if (!sort(actual, n, FLOATS, NULL, NULL)) from_keys(actual, n, FLOATS);
    to_keys(actual, n, FLOATS);
    check(actual, expected, n, "sort", shape);
    if (n < 2) return;
    test_merge(shape, n, input, expected, actual);
    test_space(shape, n, input, expected, actual);
    if (n <= 100000) test_tags(shape, n, expected);
}

#ifdef WORTH_PARTS
/*
 * Splits values into many parts at once and sorts them in this way, from different places within a block
 * on. The first ones must not change.
 */
static void test_parts(int shape, uint32_t n, const value_t *input, value_t *source, value_t *expected, value_t *actual) {
    if (n < 2 * SAMPLE) return;
    const size_t bytes = n * sizeof(value_t);
    for (int way = 0; way < 12; way++) {
        const int type = way % 3;
        const bool most = way / 3 % 2, planned = way / 6;
        const uint32_t skip = next32() % 16;
        const idx size = n - skip;
        value_t *const start = actual + skip;
        uint16_t cuts[PLAN_PARTS + 1];
        /* The real bounds, or those of the type */
        bound_t min = key_at(input + skip), max = min;
        for (uint32_t i = skip; i < n; i++) {
            min = key_at(input + i) < min ? key_at(input + i) : min;
            max = key_at(input + i) > max ? key_at(input + i) : max;
        }
        if (next32() % 4 == 0) {
            min = INT64_MIN;
            max = INT64_MAX;
        }
#ifdef THUNDERSORT_ROWS
        const part_t part = new_part(type, 64, max_splits(n), true, 0, most);
#else
        const part_t part = new_part(type, max_splits(n), true, most ? 0 : DEEP);
#endif
        memcpy(source, input, bytes);
        /* The splits by a sample are for values, the others also for numbers. */
        if (!planned) from_keys(source + skip, size, type);
        memcpy(actual, source, bytes);
        const plan_t plan = planned ? plan_by_sample(start, size, most ? PLAN_PARTS : FEWER_PLAN_PARTS, cuts) : plan_evenly(size, min, max, most ? PART_BITS : FEWER_PART_BITS);
        if (planned && plan.parts > 0) {
            if (most) split_cells(start, size, plan, cuts);
            else split_cells_with_less(start, size, plan, cuts);
        } else if (!planned) {
            if (most) split_evenly(start, size, plan, type);
            else split_evenly_with_less(start, size, plan, type);
        }
        bool right = fingerprint(actual, n) == fingerprint(input, n) && !memcmp(actual, source, skip * sizeof(value_t));
        for (idx i = 0, k = 1; i < size && plan.parts > 0; i++) {
            const bound_t key = key_at(start + i);
            while (k < plan.parts && key >= start_of_cell(plan, planned ? cuts[k] : (int)k)) k++;
            right &= k == 1 || key >= start_of_cell(plan, planned ? cuts[k - 1] : (int)k - 1);
        }
        if (!right) { printf("split %d failed for n = %u, shape %d\n", way, n, shape); exit(1); }
        checks++;

        memcpy(expected, input, bytes);
        qsort(expected + skip, (size_t)size, sizeof(value_t), compare);
        memcpy(actual, source, bytes);
        if (!planned) {
            sort_even_parts(start, size, min, max, part, type);
        } else {
            from_keys(expected + skip, size, type);
            if (!sort_planned_parts(start, size, min, max, part)) continue;
        }
        if (!planned) to_keys(start, size, type);
        check(actual, expected, n, planned ? "sort_planned_parts" : "sort_even_parts", shape);
    }
}
#endif

#ifdef THUNDERSORT_ROWS
static void require(bool right, const char *what, int shape, uint32_t n) {
    checks++;
    if (right) return;
    printf("%s failed for n = %u, shape %d\n", what, n, shape);
    exit(1);
}

/* Pairs whose keys and rows are in ranges next to the limits of the methods, also beside the smallest and the largest number */
static void test_ranges(int shape, uint32_t n, const value_t *input, value_t *source, value_t *expected, value_t *actual) {
    static const int widths[] = {0, 1, 8, 24, 25, 31, 32, 33, 40, 63, 64};
    enum { WIDTHS = sizeof(widths) / sizeof(*widths) };
    const size_t bytes = n * sizeof(value_t);
    static unsigned turns;
    /* A few widths of the keys and of the rows each time */
    for (int times = 0; times < 4; times++) {
        const int i = (int)(turns++ % WIDTHS), turn = (int)(turns % 3);
        const int key_width = widths[i], row_width = turn == 0 ? 64 - key_width : widths[next32() % WIDTHS];
        const uint64_t keys = key_width == 64 ? UINT64_MAX : (UINT64_C(1) << key_width) - 1, rows = row_width == 64 ? UINT64_MAX : (UINT64_C(1) << row_width) - 1;
        const uint64_t first_key = keys == UINT64_MAX || turn == 0 ? UINT64_C(1) << 63 : turn == 1 ? (uint64_t)INT64_MAX - keys : 0 - keys / 2;
        const uint64_t first_row = turn == 0 ? 0 : turn == 1 ? UINT64_MAX - rows : rows == UINT64_MAX ? 0 : (UINT64_C(1) << 63) - rows / 2;
        for (uint32_t j = 0; j < n; j++) {
            uint64_t a = ((uint64_t)(input[j] >> 64) + j % 3) * UINT64_C(0x9E3779B97F4A7C15), b = ((uint64_t)input[j] + a) * UINT64_C(0xD6E8FEB86659FD93);
            a = a % 8 == 0 ? 0 : a % 8 == 1 ? keys : a >> 3 & keys;
            b = b % 8 == 0 ? 0 : b % 8 == 1 ? rows : b >> 3 & rows;
            source[j] = pair_of((int64_t)(first_key + a), first_row + b);
        }
        memcpy(expected, source, bytes);
        qsort(expected, n, sizeof(value_t), compare);
        const int64_t min = (int64_t)first_key, max = (int64_t)(first_key + keys);
        if (key_width + row_width <= 64) {
            memcpy(actual, source, bytes);
            sort_packed(actual, n, min, first_row, row_width);
            check(actual, expected, n, "sort_packed", shape);
        }
        for (int type = INTEGERS; type <= FLOATS; type++) {
            const int splits[] = {max_splits(n), 0, 3};
            memcpy(actual, source, bytes);
            /* The bits of the rows are only known from a sample, so they can be too few. */
            sort_pairs(actual, n, min, max, new_part(type, turn == 2 ? row_width / 2 : row_width, splits[turn], type != UNSIGNED, 0, times % 2));
            to_keys(actual, n, type);
            check(actual, expected, n, "sort_pairs", shape);
            if (n < 8 || n > TAGGED) continue;
            const int unused = (int)max_idx(0, key_width - LEADING_BITS);
            memcpy(actual, source, bytes);
            if (sort_by_tags(actual, n, min, unused, type)) {
                to_keys(actual, n, type);
                check(actual, expected, n, "sort_by_tags", shape);
                continue;
            }
            require(fingerprint(actual, n) == fingerprint(source, n), "sort_by_tags", shape, n);
            sort_alike(actual, n, min, max, unused, new_part(INTEGERS, row_width, 0, false, 0, false));
            check(actual, expected, n, "sort_alike", shape);
        }
    }
}

/* Tests the vector instructions on an array of exactly n values, so that tools notice any access outside. */
static void test_vectors(int shape, uint32_t n, value_t *input, value_t *expected) {
    const size_t bytes = n * sizeof(value_t);
    value_t *actual = malloc(bytes ? bytes : 1), *source = malloc(bytes ? bytes : 1), range[2];
    if (!actual || !source) exit(1);
    for (uint32_t i = 0; i < n; i++) input[i] = wide(value(shape, i, n), i, (int)(n % 4));
    /* Large arrays with every fourth shape */
    if (n <= 5000 || (n <= 70000 && shape % 4 == 0)) test_ranges(shape, n, input, source, expected, actual);
#ifdef WORTH_PARTS
    test_parts(shape, n, input, source, expected, actual);
#endif
    int64_t min = INT64_MAX, max = INT64_MIN;
    uint64_t first_row = UINT64_MAX, last_row = 0;
    for (uint32_t i = 0; i < n; i++) {
        int64_t key = key_of(input[i]);
        uint64_t row = (uint64_t)input[i];
        if (key < min) min = key;
        if (key > max) max = key;
        if (row < first_row) first_row = row;
        if (row > last_row) last_row = row;
    }
    for (int type = INTEGERS; type <= FLOATS && n > 0; type++) {
        memcpy(source, input, bytes);
        from_keys(source, n, type);
        memcpy(actual, input, bytes);
        vector_from_keys(actual, n, type);
        check(actual, source, n, "vector_from_keys", shape);
        if (type == INTEGERS) vector_range(actual, n, range);
        else vector_to_keys(actual, n, type, range);
        check(actual, input, n, "vector_to_keys", shape);
        require(range[0] == pair_of(min, first_row) && range[1] == pair_of(max, last_row), "vector_range", shape, n);
        if (n < 2 * STEP) continue;
        const int64_t pivots[] = {key_of(input[next32() % n]), min, max, vector_pivot(input, n)};
        for (int i = 0; i < 4; i++) {
            const int64_t pivot = pivots[i] == INT64_MAX ? pivots[i] - 1 : pivots[i];
            memcpy(actual, source, bytes);
            const idx count = partition_in_place(actual, n, pivot, type);
            bool right = fingerprint(actual, n) == fingerprint(input, n);
            for (idx j = 0; j < n; j++) right &= (key_of(actual[j]) <= pivot) == (j < count);
            require(right, "partition_in_place", shape, n);
        }
    }
    if (n >= 65) {
        int runs = 0;
        for (idx i = 0; i < 65; i = run_end(input, i, 65)) runs++;
        require(!has_many_runs(input, runs), "has_many_runs", shape, n);
    }
    memcpy(expected, input, bytes);
    qsort(expected, n, sizeof(value_t), compare);
    for (int type = INTEGERS; type <= FLOATS && n >= MANY; type++) {
        memcpy(actual, input, bytes);
        from_keys(actual, n, type);
        if (!vector_sort_numbers(actual, n, type, 0)) continue;
        to_keys(actual, n, type);
        check(actual, expected, n, "vector_sort_numbers", shape);
    }
    free(actual);
    free(source);
}
#else
static void find_range(const value_t *array, uint32_t n, value_t *min, value_t *max) {
    *min = *max = array[0];
    for (uint32_t i = 1; i < n; i++) *min = min_value(*min, array[i]), *max = max_value(*max, array[i]);
}

/* Tests the vector instructions on an array of exactly n values, so that tools notice any access outside. */
static void check_small_sort(int shape, uint32_t n, value_t *input, value_t *expected, value_t *actual, const char *what) {
    value_t min, max;
    size_t bytes = n * sizeof(value_t);
    find_range(input, n ? n : 1, &min, &max);
    if (n == 0) min = 0;
    else if (TOO_WIDE(offset(max, min))) return;
    memcpy(expected, input, bytes);
    qsort(expected, n, sizeof(value_t), compare);
    memcpy(actual, input, bytes);
    vector_small_sort(actual, actual, n, min);
    check(actual, expected, n, what, shape);
}

#ifdef THUNDERSORT_64
#ifndef NORMALS
#define NORMALS UINT64_C(0x7FE0000000000000)  /* only a limit in the version for AVX2 */
#endif
/* Ranges next to the limits of the methods, also beside the smallest and the largest possible value */
static void test_ranges(int shape, uint32_t n, const value_t *input, value_t *expected, value_t *actual) {
    const uvalue_t ranges[] = {0, 1, n, UINT32_MAX - 1, UINT32_MAX, UINT64_C(1) << 32, NORMALS - 1, NORMALS, INT64_MAX, UINT64_MAX};
    size_t bytes = n * sizeof(value_t);
    value_t *source = malloc(bytes ? bytes : 1);
    if (!source) exit(1);
    for (size_t i = 0; i < sizeof(ranges) / sizeof(*ranges); i++) {
        uvalue_t range = ranges[i];
        for (int place = 0; place < (range == UINT64_MAX ? 1 : 3); place++) {
            value_t first = place == 0 ? INT64_MIN : place == 1 ? (value_t)((uvalue_t)INT64_MAX - range) : (value_t)(0 - range / 2);
            for (uint32_t j = 0; j < n; j++) {
                uvalue_t v = (uvalue_t)input[j] * UINT64_C(0x9E3779B97F4A7C15);
                v = v % 8 == 0 ? 0 : v % 8 == 1 ? range : range == UINT64_MAX ? v : v % (range + 1);
                source[j] = (value_t)((uvalue_t)first + v);
            }
            memcpy(expected, source, bytes);
            qsort(expected, n, sizeof(value_t), compare);
            for (int type = INTEGERS; type <= FLOATS; type++) {
                memcpy(actual, source, bytes);
                quicksort(actual, n, first, (value_t)((uvalue_t)first + range), new_part(type, max_splits(n), type != UNSIGNED, 0));
                to_keys(actual, n, type);
                check(actual, expected, n, "quicksort of a range", shape);
#ifdef THUNDERSORT_TAGS
                if (n < 8 || n > TAGGED) continue;
                memcpy(actual, source, bytes);
                int state = sort_by_tags(actual, n, first, range, type);
                if (state == SORTED_NUMBERS) to_keys(actual, n, type);
                if (state != NOT_SORTED) check(actual, expected, n, "sort_by_tags", shape);
                else if (fingerprint(actual, n) != fingerprint(source, n)) { printf("sort_by_tags changed values for n = %u, shape %d\n", n, shape); exit(1); }
#endif
            }
            if (range <= UINT32_MAX) {
                memcpy(actual, source, bytes);
                sort_narrow(actual, n, first);
                check(actual, expected, n, "sort_narrow", shape);
            }
            if (n <= VECTOR_SMALL && !TOO_WIDE(range)) {
                memcpy(actual, source, bytes);
                vector_small_sort(actual, actual, n, first);
                check(actual, expected, n, "vector_small_sort of a range", shape);
            }
        }
    }
    free(source);
}
#endif

/* Moves ascending runs to places near and far before them. Nothing else may change. */
static void test_move_ascending(int shape, uint32_t n, const value_t *input, value_t *expected, value_t *actual) {
    for (int times = 0; times < 4; times++) {
        const uint32_t read = next32() % n, size = 1 + next32() % (n - read), run = 1 + next32() % size;
        const uint32_t kept = times == 0 ? read : read - next32() % (min_idx(read, times == 1 ? n : 40) + 1);
        memcpy(actual, input, n * sizeof(value_t));
        qsort(actual + read, run, sizeof(value_t), compare);
        memcpy(expected, actual, n * sizeof(value_t));
        uint32_t count = 1;
        while (count < size && actual[read + count - 1] <= actual[read + count]) count++;
        memmove(expected + kept, expected + read, count * sizeof(value_t));
        if (move_ascending(actual + kept, actual + read, size) != count) { printf("move_ascending failed for n = %u, shape %d\n", n, shape); exit(1); }
        check(actual, expected, n, "move_ascending", shape);
    }
}

static void test_vectors(int shape, uint32_t n, value_t *input, value_t *expected) {
    size_t bytes = n * sizeof(value_t);
    value_t *actual = malloc(bytes ? bytes : 1), min, max;
    if (!actual) exit(1);
    for (uint32_t i = 0; i < n; i++) input[i] = value(shape, i, n);
#ifdef WORTH_PARTS
    value_t *source = malloc(bytes ? bytes : 1);
    if (!source) exit(1);
    test_parts(shape, n, input, source, expected, actual);
    free(source);
#endif
    if (n > 0) test_move_ascending(shape, n, input, expected, actual);
    memcpy(expected, input, bytes);
    qsort(expected, n, sizeof(value_t), compare);
    if (n <= VECTOR_SMALL) {
        check_small_sort(shape, n, input, expected, actual, "vector_small_sort");
#ifdef THUNDERSORT_64
        test_ranges(shape, n, input, expected, actual);
#endif
        for (uint32_t i = 0; i < n; i++) input[i] = next32() % (n + 1) < next32() % (n + 1);
        check_small_sort(shape, n, input, expected, actual, "vector_small_sort of zeros and ones");
        free(actual);
        return;
    }
    int runs = 0;
    for (idx i = 0; i < 65; i = run_end(input, i, 65)) runs++;
    if (has_many_runs(input, runs)) { printf("has_many_runs failed for n = %u, shape %d\n", n, shape); exit(1); }
    checks++;
    find_range(input, n, &min, &max);
    value_t range[2];
    vector_range(input, n, range);
    if (min != range[0] || max != range[1]) { printf("vector_range failed for n = %u, shape %d\n", n, shape); exit(1); }
    for (int type = UNSIGNED; type <= FLOATS; type++) {
        memcpy(actual, input, bytes);
        from_keys(actual, n, type);
        vector_to_keys(actual, n, type, range);
        check(actual, input, n, "vector_to_keys", shape);
        if (min != range[0] || max != range[1]) { printf("vector_to_keys failed for n = %u, shape %d\n", n, shape); exit(1); }
    }
    /* The first is with a buffer, the others are in place and turn numbers of each type into values. */
    for (int way = n > BUFFERED; way < 4; way++) {
        const int type = way == 0 ? INTEGERS : way - 1;
        value_t pivots[] = {input[next32() % n], min, max, max};
        if (n >= MANY || !TOO_WIDE(offset(max, min))) pivots[3] = vector_pivot(input, n, min, offset(max, min));
        for (int i = 0; i < 4; i++) {
            if (pivots[i] == VALUE_MAX) pivots[i]--;
            memcpy(actual, input, bytes);
            from_keys(actual, n, type);
            idx count = way == 0 ? partition_buffered(actual, n, pivots[i]) : partition_in_place(actual, n, pivots[i], type);
            for (idx j = 0; j < n; j++)
                if ((actual[j] <= pivots[i]) != (j < count)) { printf("partition %d failed for n = %u, shape %d\n", way, n, shape); exit(1); }
            if (fingerprint(actual, n) != fingerprint(input, n)) { printf("partition %d changed values for n = %u, shape %d\n", way, n, shape); exit(1); }
            checks++;
        }
    }
#ifdef THUNDERSORT_64
    if (n <= 100000) {
        test_ranges(shape, n, input, expected, actual);
        memcpy(expected, input, bytes);
        qsort(expected, n, sizeof(value_t), compare);
    }
#else
    /* The same values, brought into a small range, so that many are equal. */
    const uint32_t ranges[] = {0, 1, 31, 32, n / 8, n, 2 * n, 4095, 16383};
    for (size_t i = 0; i < sizeof(ranges) / sizeof(*ranges); i++) {
        if (n > 100000 && i % 3 != 2) continue;
        uint32_t range = ranges[i];
        /* Also next to the smallest and the largest possible value */
        int32_t first = i % 3 == 0 ? INT32_MIN : i % 3 == 1 ? (int32_t)(INT32_MAX - range) : -(int32_t)(range / 2);
        value_t *dense = malloc(bytes), *sorted = malloc(bytes);
        if (!dense || !sorted) exit(1);
        for (uint32_t j = 0; j < n; j++) dense[j] = (int32_t)((uint32_t)first + (uint32_t)input[j] % (range + 1));
        memcpy(sorted, dense, bytes);
        qsort(sorted, n, sizeof(value_t), compare);
        memcpy(actual, dense, bytes);
        quicksort(actual, n, first, (int32_t)((uint32_t)first + range), new_part(INTEGERS, max_splits(n), i % 2, 0));
        check(actual, sorted, n, "quicksort of dense values", shape);
        /* Without knowing the range, as thundersort does */
        memcpy(actual, dense, bytes);
        quicksort(actual, n, INT32_MIN, INT32_MAX, new_part(INTEGERS, max_splits(n), i % 2, 0));
        check(actual, sorted, n, "quicksort of dense values in an unknown range", shape);
        free(dense);
        free(sorted);
    }
#endif
    /* 0 and 3 splits are used up at once or soon, as with input that is made to defeat the pivots. */
    const int splits[] = {0, 3, max_splits(n)};
    for (int i = 0; i < 3; i++) {
        memcpy(actual, input, bytes);
        quicksort(actual, n, min, max, new_part(INTEGERS, splits[i], i > 0, 0));
        check(actual, expected, n, "quicksort", shape);
    }
    for (int type = INTEGERS; type <= FLOATS && n > BUFFERED; type++) {
        memcpy(actual, input, bytes);
        from_keys(actual, n, type);
        if (!vector_sort_numbers(actual, n, type, 0)) continue;
        to_keys(actual, n, type);
        check(actual, expected, n, "vector_sort_numbers", shape);
    }
    free(actual);
}
#endif

#ifdef THUNDERSORT_PARALLEL
/* Sorts with different numbers of threads and parts. Some of the threads cannot be started. */
static void test_parallel(int shape, uint32_t n, value_t *input, value_t *expected, value_t *actual) {
    if (n == 0) return;
    size_t bytes = n * sizeof(value_t);
    variant = (variant + 1) % 4;
    for (uint32_t i = 0; i < n; i++) input[i] = wide(value(shape, i, n), i, variant);
    memcpy(expected, input, bytes);
    qsort(expected, n, sizeof(value_t), compare);
    for (int type = INTEGERS; type <= FLOATS; type++) {
        int threads = 1 + (int)(next32() % 9), parts = 2 << next32() % 8;
        idx limit = next32() % 2 ? n : 1 + next32() % n;
        team_t *team = malloc(sizeof(*team) + (size_t)threads * sizeof(share_t));
        if (!team) exit(1);
        threads_left = next32() % 3 ? -1u : next32() % 4;
        memcpy(actual, input, bytes);
        from_keys(actual, n, type);
        open_team(team, actual, n, type, threads);
        sort_in_parts(team, parts, limit);
        close_team(team);
        to_keys(actual, n, type);
        free(team);
        check(actual, expected, n, "sort_in_parts", shape);
        fail_every = next32() % 8 == 0;
        memcpy(actual, input, bytes);
        from_keys(actual, n, type);
        sort_parallel(actual, n, type, (int)(next32() % 12));
        to_keys(actual, n, type);
        check(actual, expected, n, "thundersort_parallel", shape);
        fail_every = 0;
        threads_left = -1u;
    }
}
#endif

int main(int argc, char **argv) {
    if (!HAS_VECTORS) {
        puts("ThunderSort needs a processor with AVX2, and this one has none.");
        return 1;
    }
    uint64_t seed = argc > 1 ? strtoull(argv[1], NULL, 10) : 1;
    const char *part = argc > 2 ? argv[2] : "all";
    const int first = argc > 3 ? atoi(argv[3]) : 0, last = argc > 3 ? first : SHAPES - 1;
    state = seed * UINT64_C(0x9E3779B97F4A7C15) | 1;
    const uint32_t large[] = {4095, 4096, 65535, 65537, 300000, 1048576, 1048577, 3000000};
    uint32_t capacity = 3000000;
    value_t *input = malloc(capacity * sizeof(value_t)), *expected = malloc(capacity * sizeof(value_t));
    value_t *actual = malloc(capacity * sizeof(value_t));
    if (!input || !expected || !actual) return 1;
    if (!strcmp(part, "small") || !strcmp(part, "all"))
        for (uint32_t n = 0; n <= 1500; n = n < 300 ? n + 1 : n + 1 + next32() % 40)
            for (int shape = first; shape <= last; shape++)
                for (int i = 0; i < 4; i++) {
                    test(shape, n, input, expected, actual);
                    test_vectors(shape, n, input, expected);
                }
#ifdef THUNDERSORT_PARALLEL
    if (!strcmp(part, "parallel")) {
        for (uint32_t n = 1; n <= 1000000; n += 1 + next32() % (n < 1500 ? 40 : n))
            for (int shape = first; shape <= last; shape++) test_parallel(shape, n, input, expected, actual);
    } else
#endif
    if (strcmp(part, "small"))
        for (size_t i = 0; i < sizeof(large) / sizeof(*large); i++)
            for (int shape = first; shape <= last; shape++) {
                test(shape, large[i], input, expected, actual);
                test_vectors(shape, large[i], input, expected);
            }
    const char *kind = sizeof(value_t) == 16 ? "64-bit keys with row numbers" : sizeof(value_t) == 8 ? "64-bit values" : "32-bit values";
    printf("Passed %ld %s comparisons with qsort for %s, seed %s.\n", checks, part, kind, argc > 1 ? argv[1] : "1");
    free(input); free(expected); free(actual);
    return 0;
}
