/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Sorting networks for the rows of a matrix, whose columns are the lanes of vectors, and a merge of two runs with
 * them. Included by avx2/thundersort_avx2.h and avx512/thundersort_avx512.h, which have the operations on vectors.
 */
#define ORDER(x, y) do { vector_t low = smaller(x, y); y = larger(x, y); x = low; } while (0)

/*
 * Optimal networks that sort each column of 4, 8, 12 or 16 rows. The steps are those in Bert Dobbelaere's
 * list of sorting networks: https://bertdobbelaere.github.io/sorting_networks.html
 */
VECTOR_INLINE void sort_columns_4(vector_t *v) {
    ORDER(v[0], v[2]); ORDER(v[1], v[3]);
    ORDER(v[0], v[1]); ORDER(v[2], v[3]);
    ORDER(v[1], v[2]);
}

VECTOR_INLINE void sort_columns_8(vector_t *v) {
    ORDER(v[0], v[2]); ORDER(v[1], v[3]); ORDER(v[4], v[6]); ORDER(v[5], v[7]);
    ORDER(v[0], v[4]); ORDER(v[1], v[5]); ORDER(v[2], v[6]); ORDER(v[3], v[7]);
    ORDER(v[0], v[1]); ORDER(v[2], v[3]); ORDER(v[4], v[5]); ORDER(v[6], v[7]);
    ORDER(v[2], v[4]); ORDER(v[3], v[5]);
    ORDER(v[1], v[4]); ORDER(v[3], v[6]);
    ORDER(v[1], v[2]); ORDER(v[3], v[4]); ORDER(v[5], v[6]);
}

VECTOR_INLINE void sort_columns_12(vector_t *v) {
    ORDER(v[0], v[8]); ORDER(v[1], v[7]); ORDER(v[2], v[6]); ORDER(v[3], v[11]); ORDER(v[4], v[10]); ORDER(v[5], v[9]);
    ORDER(v[0], v[1]); ORDER(v[2], v[5]); ORDER(v[3], v[4]); ORDER(v[6], v[9]); ORDER(v[7], v[8]); ORDER(v[10], v[11]);
    ORDER(v[0], v[2]); ORDER(v[1], v[6]); ORDER(v[5], v[10]); ORDER(v[9], v[11]);
    ORDER(v[0], v[3]); ORDER(v[1], v[2]); ORDER(v[4], v[6]); ORDER(v[5], v[7]); ORDER(v[8], v[11]); ORDER(v[9], v[10]);
    ORDER(v[1], v[4]); ORDER(v[3], v[5]); ORDER(v[6], v[8]); ORDER(v[7], v[10]);
    ORDER(v[1], v[3]); ORDER(v[2], v[5]); ORDER(v[6], v[9]); ORDER(v[8], v[10]);
    ORDER(v[2], v[3]); ORDER(v[4], v[5]); ORDER(v[6], v[7]); ORDER(v[8], v[9]);
    ORDER(v[4], v[6]); ORDER(v[5], v[7]);
    ORDER(v[3], v[4]); ORDER(v[5], v[6]); ORDER(v[7], v[8]);
}

VECTOR_INLINE void sort_columns_16(vector_t *v) {
    ORDER(v[0], v[13]); ORDER(v[1], v[12]); ORDER(v[2], v[15]); ORDER(v[3], v[14]); ORDER(v[4], v[8]); ORDER(v[5], v[6]); ORDER(v[7], v[11]); ORDER(v[9], v[10]);
    ORDER(v[0], v[5]); ORDER(v[1], v[7]); ORDER(v[2], v[9]); ORDER(v[3], v[4]); ORDER(v[6], v[13]); ORDER(v[8], v[14]); ORDER(v[10], v[15]); ORDER(v[11], v[12]);
    ORDER(v[0], v[1]); ORDER(v[2], v[3]); ORDER(v[4], v[5]); ORDER(v[6], v[8]); ORDER(v[7], v[9]); ORDER(v[10], v[11]); ORDER(v[12], v[13]); ORDER(v[14], v[15]);
    ORDER(v[0], v[2]); ORDER(v[1], v[3]); ORDER(v[4], v[10]); ORDER(v[5], v[11]); ORDER(v[6], v[7]); ORDER(v[8], v[9]); ORDER(v[12], v[14]); ORDER(v[13], v[15]);
    ORDER(v[1], v[2]); ORDER(v[3], v[12]); ORDER(v[4], v[6]); ORDER(v[5], v[7]); ORDER(v[8], v[10]); ORDER(v[9], v[11]); ORDER(v[13], v[14]);
    ORDER(v[1], v[4]); ORDER(v[2], v[6]); ORDER(v[5], v[8]); ORDER(v[7], v[10]); ORDER(v[9], v[13]); ORDER(v[11], v[14]);
    ORDER(v[2], v[4]); ORDER(v[3], v[6]); ORDER(v[9], v[12]); ORDER(v[11], v[13]);
    ORDER(v[3], v[5]); ORDER(v[6], v[8]); ORDER(v[7], v[9]); ORDER(v[10], v[12]);
    ORDER(v[3], v[4]); ORDER(v[5], v[6]); ORDER(v[7], v[8]); ORDER(v[9], v[10]); ORDER(v[11], v[12]);
    ORDER(v[6], v[7]); ORDER(v[8], v[9]);
}

/* Compares row i with the reversed row j. */
#define MIRROR(i, j, lanes) do { \
        vector_t opposite = reverse_lanes(v[j], lanes); \
        v[j] = larger(v[i], opposite); \
        v[i] = smaller(v[i], opposite); \
    } while (0)

/*
 * Bitonic merges of neighbouring groups of columns, until groups of the given number of lanes are
 * sorted. Each row is compared with the reversed row on the other side of the middle, in halves that
 * get smaller, and the lanes within a row come last. All steps are written out, because compilers leave
 * some of the loops otherwise, and then keep the rows in memory instead of registers.
 */
VECTOR_INLINE void merge_2_rows(vector_t *v, const int lanes) {
    MIRROR(0, 1, lanes);
#ifdef PAIRED_ROWS
    merge_paired_columns(v, v + 1, lanes);
#else
    _Pragma("GCC unroll 2") for (int i = 0; i < 2; i++) v[i] = merge_mirrored_lanes(v[i], lanes);
#endif
}
VECTOR_INLINE void merge_4_rows(vector_t *v, const int lanes) {
    MIRROR(0, 3, lanes); MIRROR(1, 2, lanes);
    merge_2_rows(v, lanes);
    merge_2_rows(v + 2, lanes);
}
VECTOR_INLINE void merge_8_rows(vector_t *v, const int lanes) {
    MIRROR(0, 7, lanes); MIRROR(1, 6, lanes); MIRROR(2, 5, lanes); MIRROR(3, 4, lanes);
    merge_4_rows(v, lanes);
    merge_4_rows(v + 4, lanes);
}
/* If there are 12 rows, the missing four would hold the largest values and stay at the end. */
VECTOR_INLINE void merge_columns(vector_t *v, const int rows, const int lanes) {
    if (rows <= 4) {
        if (rows == 2) merge_2_rows(v, lanes);
        else merge_4_rows(v, lanes);
        return;
    }
    if (rows == 16) { MIRROR(0, 15, lanes); MIRROR(1, 14, lanes); MIRROR(2, 13, lanes); MIRROR(3, 12, lanes); }
    if (rows > 8) { MIRROR(4, 11, lanes); MIRROR(5, 10, lanes); MIRROR(6, 9, lanes); MIRROR(7, 8, lanes); }
    merge_8_rows(v, lanes);
    if (rows == 12) merge_4_rows(v + 8, lanes);
    if (rows == 16) merge_8_rows(v + 8, lanes);
}

/* Sorts 2, 4, 8, 12 or 16 rows, which have the type row_t at the target. If a merge follows, the lanes may have another order. */
VECTOR_INLINE void sort_block(row_t *to, const value_t *from, const int rows, const bool last) {
    vector_t v[16];
    _Pragma("GCC unroll 16") for (int i = 0; i < rows; i++) v[i] = load(from + i * LANES);
    if (rows == 2) ORDER(v[0], v[1]);
    else if (rows == 4) sort_columns_4(v);
    else if (rows == 8) sort_columns_8(v);
    else if (rows == 12) sort_columns_12(v);
    else sort_columns_16(v);
    merge_columns(v, rows, 2);
    merge_columns(v, rows, 4);
    if (LANES >= 8) merge_columns(v, rows, 8);
    if (LANES >= 16) merge_columns(v, rows, 16);
#ifdef PAIRED_ROWS
    _Pragma("GCC unroll 8") for (int i = 0; i < rows; i += 2) part_rows(v + i, v + i + 1);
    if (last) { _Pragma("GCC unroll 16") for (int i = 0; i < rows; i++) v[i] = order_row(v[i]); }
#else
    (void)last;
#endif
    _Pragma("GCC unroll 16") for (int i = 0; i < rows; i++) to[i] = v[i];
}

/* The steps of a merge of blocks after the mirrored one and the distance of 8 rows, for 4 or 8 rows */
VECTOR_INLINE void merge_rows(value_t *to, const row_t *from, const int rows) {
    vector_t v[8];
    _Pragma("GCC unroll 8") for (int i = 0; i < rows; i++) v[i] = from[i];
    if (rows == 8) { ORDER(v[0], v[4]); ORDER(v[1], v[5]); ORDER(v[2], v[6]); ORDER(v[3], v[7]); }
    ORDER(v[0], v[2]); ORDER(v[1], v[3]); ORDER(v[0], v[1]); ORDER(v[2], v[3]);
    if (rows == 8) { ORDER(v[4], v[6]); ORDER(v[5], v[7]); ORDER(v[4], v[5]); ORDER(v[6], v[7]); }
#ifdef PAIRED_ROWS
    _Pragma("GCC unroll 4") for (int i = 0; i < rows; i += 2) merge_paired_rows(v + i, v + i + 1);
    _Pragma("GCC unroll 8") for (int i = 0; i < rows; i++) store(to + i * LANES, v[i]);
#else
    _Pragma("GCC unroll 8") for (int i = 0; i < rows; i++) store(to + i * LANES, merge_lanes(v[i]));
#endif
}

/* Bitonic merge of 16 sorted rows with the 4, 8, 12 or 16 sorted rows behind them. The first ones go to the target, the others stay. */
VECTOR_INLINE void merge_blocks(value_t *to, row_t *rows_of_both, const int rows, const int direct) {
#ifdef TWO_STEPS_AT_ONCE
    /* The mirrored step and the one for the distance of 8 rows. Missing rows would hold the largest values. */
    _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) {
        vector_t v[4] = {rows_of_both[i], rows_of_both[i + 8]};
        if (23 - i < rows) { v[2] = rows_of_both[23 - i]; MIRROR(1, 2, LANES); }
        if (31 - i < rows) { v[3] = rows_of_both[31 - i]; MIRROR(0, 3, LANES); ORDER(v[2], v[3]); }
        ORDER(v[0], v[1]);
        rows_of_both[i] = v[0];
        rows_of_both[i + 8] = v[1];
        if (23 - i < rows) rows_of_both[23 - i] = v[2];
        if (31 - i < rows) rows_of_both[31 - i] = v[3];
    }
#else
    row_t *const v = rows_of_both;
    _Pragma("GCC unroll 16") for (int i = 32 - rows; i < 16; i++) MIRROR(i, 31 - i, LANES);
    _Pragma("GCC unroll 8") for (int i = 0; i < 8; i++) ORDER(v[i], v[i + 8]);
    if (rows > 24) { _Pragma("GCC unroll 8") for (int i = 16; i < rows - 8; i++) ORDER(v[i], v[i + 8]); }
#endif
    _Pragma("GCC unroll 4") for (int i = 0; i < rows; i += 8)
        merge_rows(i < direct ? to + i * LANES : (value_t *)(rows_of_both + i), rows_of_both + i, rows - i < 8 ? 4 : 8);
}
#undef MIRROR

#define FOR_ROWS(rows) \
    VECTOR_CODE __attribute__((noinline)) static void sort_block_##rows(row_t *v, const value_t *from) { sort_block(v, from, rows, true); }
FOR_ROWS(2) FOR_ROWS(4) FOR_ROWS(8) FOR_ROWS(12) FOR_ROWS(16)
#undef FOR_ROWS
#ifdef PAIRED_ROWS
#define FOR_ROWS(rows) \
    VECTOR_CODE __attribute__((noinline)) static void sort_part_##rows(row_t *v, const value_t *from) { sort_block(v, from, rows, false); }
FOR_ROWS(4) FOR_ROWS(8) FOR_ROWS(12) FOR_ROWS(16)
#undef FOR_ROWS
#else
#define sort_part_4 sort_block_4
#define sort_part_8 sort_block_8
#define sort_part_12 sort_block_12
#define sort_part_16 sort_block_16
#endif

/*
 * Sorts 8 to 32 rows. If there are more than 16, the first 16 can be read from another place, and the given number of
 * the sorted ones goes to the target. This saves copies of them.
 */
VECTOR_INLINE void sort_matrix(value_t *to, const value_t *from, row_t *v, const int rows, const int direct) {
    const value_t *const others = (const value_t *)(v + 16);
    if (rows == 8) sort_block_8(v, from);
    else if (rows == 12) sort_block_12(v, from);
    else if (rows == 16) sort_block_16(v, from);
    else sort_part_16(v, from);
    if (rows == 20) sort_part_4(v + 16, others);
    else if (rows == 24) sort_part_8(v + 16, others);
    else if (rows == 28) sort_part_12(v + 16, others);
    else if (rows == 32) sort_part_16(v + 16, others);
    if (rows > 16) merge_blocks(to, v, rows, direct);
}

/*
 * Merges two ordered runs, one vector at a time. The next vector always comes from the run whose next value is
 * smaller. The lower half of it and the larger values that are left from before is the next part of the target.
 * Both halves of the target are merged at the same time, because one alone would mostly wait for its last step.
 * Of equal values, those from the right run come first, as in count_from_left. With another order, the values that
 * are read could be far beyond the merged ones. Now they are less than BEYOND_MERGE values after them. Returns
 * false if the range is too wide for the networks.
 */
VECTOR_CODE static NOT_INLINE bool merge_vectors(const value_t *left, idx lefts, const value_t *right, idx rights, value_t *target) {
    const value_t min = min_value(left[0], right[0]);
    if (TOO_WIDE(offset(max_value(left[lefts + BEYOND_MERGE - 1], right[rights + BEYOND_MERGE - 1]), min))) return false;
    const idx half = (lefts + rights) / 2, first_lefts = count_from_left(left, lefts, right, rights, half);
    const value_t *next_left[2] = {left, left + first_lefts}, *next_right[2] = {right, right + half - first_lefts};
    vector_t highs[2];
#define NEXT_VECTOR(k) __extension__ ({ \
        const value_t *const a = next_left[k], *const b = next_right[k]; \
        const bool from_left = *a < *b; \
        next_left[k] = a + (from_left ? LANES : 0); \
        next_right[k] = b + (from_left ? 0 : LANES); \
        enter(load(from_left ? a : b), min); \
    })
    _Pragma("GCC unroll 2") for (int k = 0; k < 2; k++) highs[k] = NEXT_VECTOR(k);
    for (idx i = 0; i < half; i += LANES)
        _Pragma("GCC unroll 2") for (int k = 0; k < 2; k++) {
            const vector_t next = reverse_lanes(NEXT_VECTOR(k), LANES);
            store(target + k * half + i, leave(merge_lanes(smaller(highs[k], next)), min));
            highs[k] = merge_lanes(larger(highs[k], next));
        }
#undef NEXT_VECTOR
    return true;
}
