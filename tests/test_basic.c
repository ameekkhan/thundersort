/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
#include "thundersort.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int compare(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}
static uint32_t state = 1234567;
static uint32_t next(void) { state = state * 1664525u + 1013904223u; return state; }
int main(void) {
    int actual[2048], expected[2048];
    if (thundersort(NULL, 0)) {
        puts("ThunderSort needs a processor with AVX2, and this one has none.");
        return 1;
    }
    for (size_t length = 1; length <= 2048; length++) {
        for (int pattern = 0; pattern < 5; pattern++) {
            for (size_t i = 0; i < length; i++) {
                actual[i] = pattern == 0 ? (int)i : pattern == 1 ? -(int)i :
                    pattern == 2 ? 7 : pattern == 3 ? (int)(next() % 21) - 10 :
                    (i % 2 ? INT_MIN : INT_MAX);
            }
            memcpy(expected, actual, length * sizeof(*actual));
            qsort(expected, length, sizeof(*expected), compare);
            if (thundersort(actual, length) || memcmp(actual, expected, length * sizeof(*actual))) {
                fprintf(stderr, "Failed length %zu pattern %d\n", length, pattern); return 1;
            }
        }
    }
    puts("Passed 10,241 correctness cases.");
    return 0;
}
