/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * The AVX-512 operations that ThunderSort uses, written in C. With them, its AVX-512 version can be tested on
 * processors without these instructions. That only shows whether the results are right, and nothing about the speed.
 *
 * Each function does what the description of the instruction in Intel's manual says, lane by lane.
 */
#ifndef IMITATE_AVX512_H
#define IMITATE_AVX512_H
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef union { int32_t i32[16]; int64_t i64[8]; __m256i half[2]; } imitated_t;

#define IMITATED static inline __attribute__((unused, target("avx2")))
#define EACH(n, lane) do { for (int i = 0; i < (n); i++) lane; } while (0)
/* A function of two vectors, which has the same expression for each lane */
#define LANEWISE(name, n, field, type, expression) \
    IMITATED imitated_t name(imitated_t a, imitated_t b) { \
        imitated_t r; \
        EACH(n, { type x = (type)a.field[i]; type y = (type)b.field[i]; r.field[i] = expression; }); \
        return r; \
    }

/* ------------------------------------------------------------------------------ memory and constants */

IMITATED imitated_t imitated_loadu(const void *from) { imitated_t r; memcpy(&r, from, 64); return r; }
IMITATED void imitated_storeu(void *to, imitated_t a) { memcpy(to, &a, 64); }
IMITATED imitated_t imitated_set1_32(int x) { imitated_t r; EACH(16, r.i32[i] = x); return r; }
IMITATED imitated_t imitated_set1_64(long long x) { imitated_t r; EACH(8, r.i64[i] = x); return r; }
/* Lanes that are not in the mask are never read or written, so that tools notice others outside of an array. */
IMITATED imitated_t imitated_mask_loadu_32(imitated_t r, uint16_t mask, const void *from) {
    EACH(16, if (mask >> i & 1) memcpy(&r.i32[i], (const char *)from + 4 * i, 4)); return r;
}
IMITATED imitated_t imitated_mask_loadu_64(imitated_t r, uint8_t mask, const void *from) {
    EACH(8, if (mask >> i & 1) memcpy(&r.i64[i], (const char *)from + 8 * i, 8)); return r;
}
IMITATED void imitated_mask_storeu_32(void *to, uint16_t mask, imitated_t a) { EACH(16, if (mask >> i & 1) memcpy((char *)to + 4 * i, &a.i32[i], 4)); }
IMITATED void imitated_mask_storeu_64(void *to, uint8_t mask, imitated_t a) { EACH(8, if (mask >> i & 1) memcpy((char *)to + 8 * i, &a.i64[i], 8)); }

/* --------------------------------------------------------------------------------------- arithmetic */

LANEWISE(imitated_min_32, 16, i32, int32_t, x < y ? x : y)
LANEWISE(imitated_max_32, 16, i32, int32_t, x > y ? x : y)
LANEWISE(imitated_min_64, 8, i64, int64_t, x < y ? x : y)
LANEWISE(imitated_max_64, 8, i64, int64_t, x > y ? x : y)
LANEWISE(imitated_sub_32, 16, i32, uint32_t, (int32_t)(x - y))
LANEWISE(imitated_add_64, 8, i64, uint64_t, (int64_t)(x + y))
LANEWISE(imitated_sub_64, 8, i64, uint64_t, (int64_t)(x - y))
LANEWISE(imitated_and, 8, i64, uint64_t, (int64_t)(x & y))
LANEWISE(imitated_or, 8, i64, uint64_t, (int64_t)(x | y))
LANEWISE(imitated_xor, 8, i64, uint64_t, (int64_t)(x ^ y))
/* The distance is taken from each lane, or from the lower half of a small vector. All bits are lost from 64 on. */
LANEWISE(imitated_srlv_64, 8, i64, uint64_t, (int64_t)(y > 63 ? 0 : x >> y))
IMITATED imitated_t imitated_sll_64(imitated_t a, __m128i count) {
    uint64_t n = (uint64_t)_mm_cvtsi128_si64(count); imitated_t r; EACH(8, r.i64[i] = (int64_t)(n > 63 ? 0 : (uint64_t)a.i64[i] << n)); return r;
}
IMITATED imitated_t imitated_srl_64(imitated_t a, __m128i count) {
    uint64_t n = (uint64_t)_mm_cvtsi128_si64(count); imitated_t r; EACH(8, r.i64[i] = (int64_t)(n > 63 ? 0 : (uint64_t)a.i64[i] >> n)); return r;
}
IMITATED imitated_t imitated_srli_32(imitated_t a, unsigned n) { imitated_t r; EACH(16, r.i32[i] = (int32_t)(n > 31 ? 0 : (uint32_t)a.i32[i] >> n)); return r; }
IMITATED imitated_t imitated_srli_64(imitated_t a, unsigned n) { imitated_t r; EACH(8, r.i64[i] = (int64_t)(n > 63 ? 0 : (uint64_t)a.i64[i] >> n)); return r; }
IMITATED imitated_t imitated_srai_32(imitated_t a, unsigned n) { imitated_t r; EACH(16, r.i32[i] = a.i32[i] >> (n > 31 ? 31 : n)); return r; }
IMITATED imitated_t imitated_srai_64(imitated_t a, unsigned n) { imitated_t r; EACH(8, r.i64[i] = a.i64[i] >> (n > 63 ? 63 : n)); return r; }

/* -------------------------------------------------------------------------------------------- masks */

IMITATED uint16_t imitated_cmpgt_32(imitated_t a, imitated_t b) { unsigned r = 0; EACH(16, r |= (unsigned)(a.i32[i] > b.i32[i]) << i); return (uint16_t)r; }
IMITATED uint8_t imitated_cmpgt_64(imitated_t a, imitated_t b) { unsigned r = 0; EACH(8, r |= (unsigned)(a.i64[i] > b.i64[i]) << i); return (uint8_t)r; }
IMITATED imitated_t imitated_mask_max_32(imitated_t r, uint16_t mask, imitated_t a, imitated_t b) {
    EACH(16, if (mask >> i & 1) r.i32[i] = a.i32[i] > b.i32[i] ? a.i32[i] : b.i32[i]); return r;
}
IMITATED imitated_t imitated_mask_max_64(imitated_t r, uint8_t mask, imitated_t a, imitated_t b) {
    EACH(8, if (mask >> i & 1) r.i64[i] = a.i64[i] > b.i64[i] ? a.i64[i] : b.i64[i]); return r;
}
/* The lanes in the mask move together to the front, and zeros follow them. */
IMITATED imitated_t imitated_compress_32(uint16_t mask, imitated_t a) {
    imitated_t r = {{0}}; int n = 0; EACH(16, if (mask >> i & 1) r.i32[n++] = a.i32[i]); return r;
}
IMITATED imitated_t imitated_compress_64(uint8_t mask, imitated_t a) {
    imitated_t r = {{0}}; int n = 0; EACH(8, if (mask >> i & 1) r.i64[n++] = a.i64[i]); return r;
}

/* ------------------------------------------------------------------------------------- permutations */

/* Two bits for each of four lanes, the same in all groups of four */
IMITATED imitated_t imitated_shuffle_32(imitated_t a, int order) { imitated_t r; EACH(16, r.i32[i] = a.i32[i / 4 * 4 + (order >> 2 * (i % 4) & 3)]); return r; }
IMITATED imitated_t imitated_permutex_64(imitated_t a, int order) { imitated_t r; EACH(8, r.i64[i] = a.i64[i / 4 * 4 + (order >> 2 * (i % 4) & 3)]); return r; }
/* Two of the four parts of a, and then two of b */
IMITATED imitated_t imitated_shuffle_parts(imitated_t a, imitated_t b, int order) {
    imitated_t r; EACH(8, r.i64[i] = (i < 4 ? a : b).i64[2 * (order >> i / 2 * 2 & 3) + i % 2]); return r;
}
/* Only the lowest bits of an index count. */
IMITATED imitated_t imitated_permutexvar_32(imitated_t index, imitated_t a) { imitated_t r; EACH(16, r.i32[i] = a.i32[index.i32[i] & 15]); return r; }
IMITATED imitated_t imitated_permutexvar_64(imitated_t index, imitated_t a) { imitated_t r; EACH(8, r.i64[i] = a.i64[index.i64[i] & 7]); return r; }
IMITATED imitated_t imitated_permutex2var_64(imitated_t a, imitated_t index, imitated_t b) {
    imitated_t r; EACH(8, r.i64[i] = (index.i64[i] & 8 ? b : a).i64[index.i64[i] & 7]); return r;
}

/* -------------------------------------------------------------------------------------- other sizes */

IMITATED __m256i imitated_narrow(imitated_t a) { int32_t r[8]; EACH(8, r[i] = (int32_t)a.i64[i]); return _mm256_loadu_si256((const __m256i *)(const void *)r); }
IMITATED imitated_t imitated_widen(__m256i a) { int32_t x[8]; imitated_t r; _mm256_storeu_si256((__m256i *)(void *)x, a); EACH(8, r.i64[i] = x[i]); return r; }
/* The upper half is undefined, so something is put there that nobody should use. */
IMITATED imitated_t imitated_cast_256(__m256i a) { imitated_t r; r.half[0] = a; r.half[1] = _mm256_set1_epi8(0x5A); return r; }
IMITATED imitated_t imitated_insert_half(imitated_t a, __m256i b, int upper) { a.half[upper] = b; return a; }

/* Some of them are macros in immintrin.h. */
#undef _mm512_setr_epi32
#undef _mm512_setr_epi64
#undef _mm512_srli_epi32
#undef _mm512_srli_epi64
#undef _mm512_srai_epi32
#undef _mm512_srai_epi64
#undef _mm512_cmpgt_epi32_mask
#undef _mm512_cmpgt_epi64_mask
#undef _mm512_shuffle_epi32
#undef _mm512_permutex_epi64
#undef _mm512_shuffle_i32x4
#undef _mm512_inserti64x4

#define __m512i imitated_t
#define _mm512_loadu_si512 imitated_loadu
#define _mm512_storeu_si512 imitated_storeu
#define _mm512_set1_epi32 imitated_set1_32
#define _mm512_set1_epi64 imitated_set1_64
#define _mm512_setr_epi32(...) ((imitated_t){.i32 = {__VA_ARGS__}})
#define _mm512_setr_epi64(...) ((imitated_t){.i64 = {__VA_ARGS__}})
#define _mm512_mask_loadu_epi32 imitated_mask_loadu_32
#define _mm512_mask_loadu_epi64 imitated_mask_loadu_64
#define _mm512_mask_storeu_epi32 imitated_mask_storeu_32
#define _mm512_mask_storeu_epi64 imitated_mask_storeu_64
#define _mm512_min_epi32 imitated_min_32
#define _mm512_max_epi32 imitated_max_32
#define _mm512_min_epi64 imitated_min_64
#define _mm512_max_epi64 imitated_max_64
#define _mm512_sub_epi32 imitated_sub_32
#define _mm512_add_epi64 imitated_add_64
#define _mm512_sub_epi64 imitated_sub_64
#define _mm512_and_si512 imitated_and
#define _mm512_or_si512 imitated_or
#define _mm512_xor_si512 imitated_xor
#define _mm512_srlv_epi64 imitated_srlv_64
#define _mm512_sll_epi64 imitated_sll_64
#define _mm512_srl_epi64 imitated_srl_64
#define _mm512_srli_epi32 imitated_srli_32
#define _mm512_srli_epi64 imitated_srli_64
#define _mm512_srai_epi32 imitated_srai_32
#define _mm512_srai_epi64 imitated_srai_64
#define _mm512_cmpgt_epi32_mask imitated_cmpgt_32
#define _mm512_cmpgt_epi64_mask imitated_cmpgt_64
#define _mm512_mask_max_epi32 imitated_mask_max_32
#define _mm512_mask_max_epi64 imitated_mask_max_64
#define _mm512_maskz_compress_epi32 imitated_compress_32
#define _mm512_maskz_compress_epi64 imitated_compress_64
#define _mm512_shuffle_epi32(a, order) imitated_shuffle_32(a, (int)(order))
#define _mm512_permutex_epi64 imitated_permutex_64
#define _mm512_shuffle_i32x4 imitated_shuffle_parts
#define _mm512_permutexvar_epi32 imitated_permutexvar_32
#define _mm512_permutexvar_epi64 imitated_permutexvar_64
#define _mm512_permutex2var_epi64 imitated_permutex2var_64
#define _mm512_cvtepi64_epi32 imitated_narrow
#define _mm512_cvtepi32_epi64 imitated_widen
#define _mm512_castsi256_si512 imitated_cast_256
#define _mm512_inserti64x4 imitated_insert_half
#endif
