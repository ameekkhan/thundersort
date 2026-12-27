/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/* The sort in thundersort.c for 64-bit keys with row numbers, compiled for processors with AVX-512. */
#define THUNDERSORT_AVX512_CODE
#define THUNDERSORT_ROWS
#include "../src/thundersort.c"
