/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
#ifndef THUNDERSORT_H
#define THUNDERSORT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/*
 * These sort the array in ascending order and return 0. With one thread they allocate nothing. They need a processor
 * with AVX2. On others they return -1 and leave the array as it is.
 */
int thundersort(int *array, size_t size);
int thundersort_uint32(uint32_t *array, size_t size);
int thundersort_float(float *array, size_t size);
/* 64-bit numbers, in thundersort64.c. Fast for keys in the upper half and ascending row numbers in the lower half. */
int thundersort_int64(int64_t *array, size_t size);
int thundersort_uint64(uint64_t *array, size_t size);
int thundersort_double(double *array, size_t size);

/*
 * 64-bit keys with the numbers of their rows, in thundersort_rows.c. They are sorted by the key, and equal
 * keys by the row. So if the rows ascend before, equal keys keep their order. The row may be any 64-bit number.
 */
typedef struct { uint64_t row; int64_t key; } thundersort_int64_row;
typedef struct { uint64_t row; uint64_t key; } thundersort_uint64_row;
typedef struct { uint64_t row; double key; } thundersort_double_row;
int thundersort_int64_rows(thundersort_int64_row *array, size_t size);
int thundersort_uint64_rows(thundersort_uint64_row *array, size_t size);
int thundersort_double_rows(thundersort_double_row *array, size_t size);

/*
 * The same with several threads, for more than 100,000 numbers (200,000 of 32 bits).
 * These functions only exist if the sources are compiled with -DTHUNDERSORT_PARALLEL -pthread. With 0 threads,
 * there is one for every core of the processor.
 */
int thundersort_parallel(int *array, size_t size, int threads);
int thundersort_uint32_parallel(uint32_t *array, size_t size, int threads);
int thundersort_float_parallel(float *array, size_t size, int threads);
int thundersort_int64_parallel(int64_t *array, size_t size, int threads);
int thundersort_uint64_parallel(uint64_t *array, size_t size, int threads);
int thundersort_double_parallel(double *array, size_t size, int threads);
int thundersort_int64_rows_parallel(thundersort_int64_row *array, size_t size, int threads);
int thundersort_uint64_rows_parallel(thundersort_uint64_row *array, size_t size, int threads);
int thundersort_double_rows_parallel(thundersort_double_row *array, size_t size, int threads);

/* Of floating-point numbers, NaNs come last, and -0.0 before 0.0. */
#ifdef __cplusplus
}
#endif
#endif
