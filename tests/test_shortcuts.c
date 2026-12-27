/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Compares thundersort with qsort on the data that its shortcuts are for: 64-bit numbers of which only a few bits
 * differ, values near their places, and two ordered runs, with and without values that do not fit. Includes the source
 * file, to reach the code for many numbers with small arrays. With -DTHUNDERSORT_64 it tests 64-bit values, and with
 * -DTHUNDERSORT_PARALLEL -pthread also the same steps with several threads.
 *
 * Usage: test_shortcuts [seed] [rounds]
 */
#ifdef THUNDERSORT_PARALLEL
#define _GNU_SOURCE            /* for the processors that may be used */
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define THUNDERSORT_PAGE 128
#define THUNDERSORT_LARGE 20000
#include "thundersort.c"

static uint64_t state;
static uint64_t next(void) {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state * UINT64_C(0x2545F4914F6CDD1D);
}
static int type_now;
static int compare(const void *a, const void *b) {
    const value_t x = to_key(*(const value_t *)a, type_now), y = to_key(*(const value_t *)b, type_now);
    return (x > y) - (x < y);
}

enum { MOST = 70000, KINDS = 13 };
static value_t input[MOST], expected[MOST], actual[MOST + 2];

/* Keys, so that all types have the same data. Returns how many bits vary or the size of the range. */
static void generate(int kind, idx n) {
    uvalue_t mask = 0;
    const int bits = (int)(next() % 15);
    while (__builtin_popcountll(mask) < bits) mask |= (uvalue_t)1 << next() % (8 * sizeof(value_t));
    if (next() % 2) mask |= SIGN_BIT;
    uvalue_t more = 0;         /* up to 33 bits, which is one too many for smaller values */
    const int more_bits = min_idx(8 * sizeof(value_t), 10 + (idx)(next() % 24));
    while (__builtin_popcountll(more) < more_bits) more |= (uvalue_t)1 << next() % (8 * sizeof(value_t));
    const uvalue_t start = next() % 4 == 0 ? (uvalue_t)VALUE_MIN : next() % 4 == 0 ? (uvalue_t)0 - next() % 3000 : (uvalue_t)next();
    const uint64_t range = 1 + next() % (UINT64_C(1) << next() % 14), near = 1 + next() % 80, step = 1 + next() % 3;
    const idx half = 1 + (idx)(next() % (uint64_t)n);
    for (idx i = 0; i < n; i++) {
        const uint64_t r = next();
        uvalue_t v;
        switch (kind) {
            case 0: case 1: v = start + (uvalue_t)(r % range); break;
            case 2: case 3: v = (start & ~mask) | ((uvalue_t)r & mask); break;
            case 11: case 12: v = (start & ~more) | ((uvalue_t)r & more); break;
            case 4: v = start + (uvalue_t)((r % range) * (r >> 40) % range); break;         /* small ones are more frequent */
            case 5: v = (uvalue_t)(uint64_t)(i / (idx)step) + start / 2; break;
            case 6: v = (uvalue_t)(uint64_t)i * (uvalue_t)step + (r % 40 == 0 ? (uvalue_t)((r >> 20) % near) : 0); break;
            case 7: v = (uvalue_t)(uint64_t)(i < half ? i * (idx)step : (n - i) * 2); break;
            case 9: case 10: /* two runs with many equal values, and a few large ones at the end of each */
                v = start / 2 + (uvalue_t)(uint64_t)((i < half ? i : i - half) * (idx)(range % 20 + 1) / (i < half ? half : n - half));
                if (kind == 10 && (i < half ? half - i : n - i) <= (idx)near) v = (uvalue_t)VALUE_MAX - (uvalue_t)(r % 2);
                break;
            default: v = (uvalue_t)(uint64_t)(i < half ? i : i - half) * (((uvalue_t)-1 >> 1) / (uvalue_t)n * 2) + (uvalue_t)VALUE_MIN;  /* the widest range */
        }
        input[i] = (value_t)v;
    }
    if (kind == 1 || kind == 3 || kind == 12) for (int i = 0; i < 1 + (int)(next() % 3); i++) input[next() % (uint64_t)n] = (value_t)next();
    if (kind == 5) for (idx i = 0; i < n / 50 + 1; i++) {
        const idx a = (idx)(next() % (uint64_t)n), b = min_idx(n - 1, a + (idx)(next() % near));
        swap(input, a, b);
    }
    for (idx i = 0; i < n; i++) input[i] = from_key(input[i], type_now);
}

static void check(const char *what, int kind, idx n) {
    if (memcmp(actual + 1, expected, (size_t)n * sizeof(value_t)) == 0 && actual[0] == 77 && actual[n + 1] == 77) return;
    fprintf(stderr, "FAILED: %s, kind %d, type %d, n=%ld\n", what, kind, type_now, (long)n);
    exit(1);
}
static void prepare(idx n) {
    actual[0] = actual[n + 1] = 77;
    memcpy(actual + 1, input, (size_t)n * sizeof(value_t));
}

/* Which code was reached, so that a change of the conditions does not make this test useless */
static long squeezed, not_squeezed, repaired, not_repaired;

#ifdef THUNDERSORT_PARALLEL
static long shared, not_shared;

/* The steps with several threads. They use more memory than one thread, but are only for large arrays. */
static void test_threads(int kind, idx n) {
    const int threads = (int)min_idx(1 + (idx)(next() % 9), max_idx(1, n / (8 * NEAR)));
    team_t *team = malloc(sizeof(*team) + (size_t)threads * sizeof(share_t));
    if (!team) exit(1);
    prepare(n);
    open_team(team, actual + 1, n, type_now, threads);
    if (repair_in_shares(team)) {
        shared++;
        offer_jobs(team, do_nothing, true);
        finish_jobs(team);
        close_team(team);
        check("repair with threads", kind, n);
    } else {
        /* The same threads go on with the numbers, which must all be there. */
        not_shared++;
        sort_in_parts(team, 2 << next() % 8, n);
        close_team(team);
        check("repair with threads that gave up", kind, n);
    }
    prepare(n);
    open_team(team, actual + 1, n, type_now, threads);
    sort_in_parts(team, 2 << next() % 3, next() % 2 ? n : n / 4 + 1);
    close_team(team);
    check("parts with threads", kind, n);
    free(team);
}
#endif

int main(int argc, char **argv) {
    state = argc > 1 ? strtoull(argv[1], NULL, 10) * UINT64_C(0x9E3779B97F4A7C15) + 1 : 1;
    const int rounds = argc > 2 ? atoi(argv[2]) : 100;
    static const idx sizes[] = {4097, 5000, 8191, 8192, 8193, 12000, 16384, 16385, 19999, 20000, 24576, 40001, MOST};
    long cases = 0;
    for (int round = 0; round < rounds; round++)
        for (int kind = 0; kind < KINDS; kind++)
            for (type_now = INTEGERS; type_now <= FLOATS; type_now++) {
                const idx n = round % 3 ? sizes[next() % (sizeof(sizes) / sizeof(*sizes))] : 300 + (idx)(next() % 9000);
                generate(kind, n);
                memcpy(expected, input, (size_t)n * sizeof(value_t));
                qsort(expected, (size_t)n, sizeof(value_t), compare);
                prepare(n);
                sort_type(actual + 1, (size_t)n, type_now);
                check("sort", kind, n);

#ifdef THUNDERSORT_PARALLEL
                test_threads(kind, n);
                cases += 2;
#endif

                /* The steps alone. If one gives up, the values must still be there. */
#ifdef THUNDERSORT_64
                prepare(n);
                if (sort_by_squeezing(actual + 1, n, type_now)) squeezed++, check("squeezing", kind, n);
                else {
                    not_squeezed++;
                    qsort(actual + 1, (size_t)n, sizeof(value_t), compare);
                    check("squeezing that gave up", kind, n);
                }
#endif
                const int type = type_now;
                type_now = INTEGERS;
                for (idx i = 0; i < n; i++) expected[i] = input[i] = to_key(input[i], type);
                qsort(expected, (size_t)n, sizeof(value_t), compare);
                prepare(n);
                if (insert_neighbours(actual + 1, n)) repaired++;
                else not_repaired++, qsort(actual + 1, (size_t)n, sizeof(value_t), compare);
                check("insertion", kind, n);
                /* Any two ordered runs, with either size of the pages */
                for (int less = 0; less < 2; less++) {
                    static value_t space[SPACE];
                    const idx middle = 1 + (idx)(next() % (uint64_t)(n - 1));
                    prepare(n);
                    qsort(actual + 1, (size_t)middle, sizeof(value_t), compare);
                    qsort(actual + 1 + middle, (size_t)(n - middle), sizeof(value_t), compare);
                    merge_in_place(actual + 1, middle, n, space, less ? LESS_PAGE : PAGE);
                    check("merge", kind, n);
                }
                type_now = type;
                cases += sizeof(value_t) == 8 ? 5 : 4;
            }
    printf("Passed %ld checks. Squeezed %ld, gave up %ld; repaired %ld, gave up %ld.\n", cases, squeezed, not_squeezed, repaired, not_repaired);
#ifdef THUNDERSORT_PARALLEL
    printf("With several threads: repaired %ld, gave up %ld.\n", shared, not_shared);
    if (!shared || !not_shared) return 1;
#endif
    return !(repaired && not_repaired && (sizeof(value_t) == 4 || (squeezed && not_squeezed)));
}
