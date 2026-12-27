/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Checks the sorts for unsigned integers and floating-point numbers, also with NaNs, infinities, denormal
 * numbers and both zeros, and the sorts for 64-bit keys with row numbers. With any argument, the processor treats denormal numbers as zero.
 */
#include "thundersort.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif

static uint64_t state = UINT64_C(0x9E3779B97F4A7C15);
static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }
static long checks;

#define ASCENDS(a, b) ((a) <= (b))
/* NaNs come last, and -0.0 before 0.0. Compares the bits, because a program can treat denormal numbers as zero. */
static uint64_t rank_double(double number) {
    uint64_t bits;
    memcpy(&bits, &number, sizeof(bits));
    uint64_t magnitude = bits << 1 >> 1;
    if (magnitude > UINT64_C(0x7FF0000000000000)) return UINT64_MAX;
    return bits >> 63 ? (UINT64_C(1) << 63) - magnitude : (UINT64_C(1) << 63) + 1 + magnitude;
}
static uint32_t rank_float(float number) {
    uint32_t bits;
    memcpy(&bits, &number, sizeof(bits));
    uint32_t magnitude = bits << 1 >> 1;
    if (magnitude > UINT32_C(0x7F800000)) return UINT32_MAX;
    return bits >> 31 ? (UINT32_C(1) << 31) - magnitude : (UINT32_C(1) << 31) + 1 + magnitude;
}
#define FLOATS_ASCEND(a, b) (rank_float(a) <= rank_float(b))
#define DOUBLES_ASCEND(a, b) (rank_double(a) <= rank_double(b))

#define TEST(name, type, bits_t, sort, ascend, random) \
    static int compare_##name(const void *a, const void *b) { \
        bits_t x, y; \
        memcpy(&x, a, sizeof(x)); \
        memcpy(&y, b, sizeof(y)); \
        return (x > y) - (x < y); \
    } \
    static void test_##name(size_t size, int kind) { \
        size_t bytes = size * sizeof(type); \
        type *actual = malloc(bytes ? bytes : 1), *before = malloc(bytes ? bytes : 1); \
        if (!actual || !before) exit(1); \
        for (size_t i = 0; i < size; i++) actual[i] = random; \
        memcpy(before, actual, bytes); \
        if (sort(actual, size)) { puts(#name " returned an error"); exit(1); } \
        for (size_t i = 1; i < size; i++) \
            if (!(ascend(actual[i - 1], actual[i]))) { printf("%s out of order at %zu of %zu, kind %d\n", #name, i, size, kind); exit(1); } \
        /* The same bits must be there as before. */ \
        qsort(actual, size, sizeof(type), compare_##name); \
        qsort(before, size, sizeof(type), compare_##name); \
        if (memcmp(actual, before, bytes)) { printf("%s changed values for size %zu, kind %d\n", #name, size, kind); exit(1); } \
        checks++; \
        free(actual); \
        free(before); \
    }

static float float_of(uint32_t bits) { float f; memcpy(&f, &bits, sizeof(f)); return f; }
static double double_of(uint64_t bits) { double d; memcpy(&d, &bits, sizeof(d)); return d; }
static float some_float(int kind, size_t i) {
    static const float special[] = {0.0f, -0.0f, INFINITY, -INFINITY, 1.5f, -1.5f, 1e-45f, -1e-45f};
    uint64_t r = next();
    if (kind == 0) return float_of((uint32_t)r);                                  /* any bits */
    if (kind == 1) return (float)((int)(r % 2001) - 1000) / 8;
    if (kind == 2) return r % 4 ? special[r >> 8 & 7] : float_of(((uint32_t)r & UINT32_C(0x80000007)) | UINT32_C(0x7F800000)); /* also NaNs of both signs */
    return kind == 3 ? (float)i : -(float)i;
}
static double some_double(int kind, size_t i) {
    static const double special[] = {0.0, -0.0, INFINITY, -INFINITY, 1.5, -1.5, 4.9e-324, -4.9e-324};
    uint64_t r = next();
    if (kind == 0) return double_of(r);
    if (kind == 1) return (double)((int)(r % 2001) - 1000) / 8;
    if (kind == 2) return r % 4 ? special[r >> 8 & 7] : double_of((r & UINT64_C(0x8000000000000007)) | UINT64_C(0x7FF0000000000000));
    return kind == 3 ? (double)i : -(double)i;
}
static uint64_t some_integer(int kind, size_t i) {
    uint64_t r = next();
    return kind == 0 ? r : kind == 1 ? r % 1000 : kind == 2 ? (r & 1 ? UINT64_MAX - r % 8 : r % 8) : kind == 3 ? i : UINT64_MAX - i;
}

TEST(uint32, uint32_t, uint32_t, thundersort_uint32, ASCENDS, (uint32_t)some_integer(kind, i))
TEST(uint64, uint64_t, uint64_t, thundersort_uint64, ASCENDS, some_integer(kind, i))
TEST(float, float, uint32_t, thundersort_float, FLOATS_ASCEND, some_float(kind, i))
TEST(double, double, uint64_t, thundersort_double, DOUBLES_ASCEND, some_double(kind, i))

/* The keys must be in the same order as without rows, the rows of equal keys must ascend, and each row must have its key. */
#define TEST_ROWS(name, type, sort, ascend, random) \
    static void test_##name##_rows(size_t size, int kind) { \
        char *memory = malloc((size + 1) * sizeof(thundersort_##name##_row)); \
        type *before = malloc((size + 1) * sizeof(*before)); \
        unsigned char *seen = calloc(size + 1, 1); \
        if (!memory || !before || !seen) exit(1); \
        /* The pairs are only aligned for 64-bit numbers, and not always for 128-bit ones. */ \
        thundersort_##name##_row *actual = (thundersort_##name##_row *)(void *)(memory + (size % 2 ? 8 : 0)); \
        for (size_t i = 0; i < size; i++) { \
            before[i] = random; \
            /* The rows of some arrays descend. */ \
            actual[size % 3 ? i : size - 1 - i].row = i; \
            actual[size % 3 ? i : size - 1 - i].key = before[i]; \
        } \
        if (sort(actual, size)) { puts(#name " with rows returned an error"); exit(1); } \
        for (size_t i = 0; i < size; i++) { \
            uint64_t row = actual[i].row; \
            int right = row < size && !seen[row] && !memcmp(&actual[i].key, &before[row], sizeof(type)); \
            if (right) seen[row] = 1; \
            /* NaNs with different bits are different keys. */ \
            if (right && i > 0) right = ascend(actual[i - 1].key, actual[i].key) && (memcmp(&actual[i - 1].key, &actual[i].key, sizeof(type)) || actual[i - 1].row < row); \
            if (!right) { printf("%s with rows is wrong at %zu of %zu, kind %d\n", #name, i, size, kind); exit(1); } \
        } \
        checks++; \
        free(memory); \
        free(before); \
        free(seen); \
    }

TEST_ROWS(int64, int64_t, thundersort_int64_rows, ASCENDS, (int64_t)some_integer(kind, i))
TEST_ROWS(uint64, uint64_t, thundersort_uint64_rows, ASCENDS, some_integer(kind, i))
TEST_ROWS(double, double, thundersort_double_rows, DOUBLES_ASCEND, some_double(kind, i))

/* Some programs treat denormal numbers as zero. The order must not depend on that. */
static void flush_denormals(void) {
#ifdef __SSE2__
    _mm_setcsr(_mm_getcsr() | 0x8040);
#endif
}

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) flush_denormals();
    for (size_t size = 0; size <= 300000; size = size < 300 ? size + 1 : size + size / 3 + next() % 50)
        for (int kind = 0; kind < 5; kind++) {
            test_uint32(size, kind);
            test_uint64(size, kind);
            test_float(size, kind);
            test_double(size, kind);
            test_int64_rows(size, kind);
            test_uint64_rows(size, kind);
            test_double_rows(size, kind);
        }
    printf("Passed %ld checks of unsigned integers, floating-point numbers and keys with row numbers.\n", checks);
    return 0;
}
