/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Splitting into up to 64 parts at once, in place and with less than 10 KB of the stack. This takes one
 * pass over the array and one over the blocks, where splitting in two takes six. Included by
 * thundersort_quicksort.h and thundersort_rows_quicksort.h, which use it for large parts.
 *
 * The leading bits of the distance to the smallest key tell the part of a value. This is done in three steps:
 *
 *   1. Every part has an open block of 128 bytes that its values are written to. The first ones are on the
 *      stack. When a block is full, the next free one of the array takes its place. There always is one,
 *      because the values that were read leave at least as much space as those in full blocks need.
 *   2. The full blocks are moved to their parts. Each one takes the place of another, which is moved next.
 *   3. The values that did not fill a block go to the ends of their parts.
 *
 * Nothing but the end of a block depends on the data, and that is no branch, so there is nothing to predict.
 */

enum {
    BLOCK_BYTES = 128,
    BLOCK = BLOCK_BYTES / (int)sizeof(value_t),
    PART_BITS = 6,             /* up to 64 parts if there are LARGE values, */
    FEWER_PART_BITS = 5,       /* and up to 32 otherwise */
    PLAN_CELLS = 512,          /* for keys that are not spread evenly, the parts are put together from these. */
    PLAN_PARTS = 56,           /* The table for them takes the place of some parts. */
    FEWER_PLAN_PARTS = 28,
    UNROLLED = 8,              /* values in one step of the loop that writes blocks */
    FETCH = 2048               /* distance in bytes of the values that are fetched early for it */
};

#ifdef THUNDERSORT_ROWS
typedef int64_t bound_t;
typedef uint64_t distance_t;
static inline int64_t key_at(const value_t *from) { return ((const int64_t ANY_NUMBER *)(const void *)from)[1]; }
VECTOR_INLINE void move_value(void *to, const value_t *from) {
    _mm_storeu_si128((__m128i *)to, _mm_loadu_si128((const __m128i *)(const void *)from));
}
#else
typedef value_t bound_t;
typedef uvalue_t distance_t;
static inline value_t key_at(const value_t *from) { return *from; }
VECTOR_INLINE void move_value(void *to, const value_t *from) { *(value_t *)to = *from; }
#endif
static inline int max_int(int a, int b) { return a > b ? a : b; }
static inline distance_t distance(bound_t key, bound_t min) { return (distance_t)key - (distance_t)min; }

typedef struct { __m256i quarters[BLOCK_BYTES / 32]; } block_t;
VECTOR_INLINE block_t load_block(const void *from) {
    block_t block;
    _Pragma("GCC unroll 4") for (int i = 0; i < BLOCK_BYTES / 32; i++) block.quarters[i] = _mm256_loadu_si256((const __m256i *)from + i);
    return block;
}
VECTOR_INLINE void store_block(void *to, block_t block) {
    _Pragma("GCC unroll 4") for (int i = 0; i < BLOCK_BYTES / 32; i++) _mm256_storeu_si256((__m256i *)to + i, block.quarters[i]);
}

/*
 * The place for the next value of a part: its address in the lower 48 bits, and how many blocks of the
 * array were opened for the part above them. The addresses of programs on x86-64 have at most 47 bits, unless
 * they ask the system for more. Both change in one step when a block is full. The place is
 * a multiple of the size of a block + the part of the block that is used, so skew is added for the address.
 * In the second step, it is the number of the next block to be written and of the end of those to be moved.
 */
typedef union {
    uint64_t place;
    struct { uint32_t write, read; } blocks;
} open_t;
#define PLACE_BITS 48
#define PLACE_OF(open) ((open) & ((UINT64_C(1) << PLACE_BITS) - 1))
enum { MOST_OPENED = 1 << (63 - PLACE_BITS) };
/* More values than this are split in another way first, because the counts would not be large enough. */
#define MOST_AT_ONCE ((idx)MOST_OPENED * UINT16_MAX * BLOCK)

/*
 * How to split: a key belongs to the cell (key - low) >> shift. If the keys are spread evenly, each cell is
 * a part, and no key is less than low. If not, a part has the cells from its cut up to the next one, and
 * keys beyond the first or the last cell belong to these.
 */
typedef struct {
    bound_t low;
    int shift, parts;
} plan_t;

static inline uint32_t cell_of(bound_t key, bound_t low, int shift) {
    key = key < low ? low : key;
    const distance_t cell = distance(key, low) >> shift;
    return (uint32_t)(cell < PLAN_CELLS ? cell : PLAN_CELLS - 1);
}

/* What is needed on the stack to split into so many parts */
#define WORK_FOR(so_many) struct { \
        char space[((so_many) + 1) * BLOCK_BYTES]; \
        open_t open[so_many]; \
        union { \
            uint16_t opened[so_many];       /* in units of MOST_OPENED blocks */ \
            value_t beyond[BLOCK]; \
        } first_or_last;                    /* only for the first step, and for the others */ \
        uint8_t rest[so_many];              /* values of a part that did not fill a block */ \
    } work __attribute__((aligned(64)))
#define SPLIT(type) split_by_plan(array, size, plan, work.space, work.open, work.first_or_last.opened, work.first_or_last.beyond, work.rest, part_of_cell, type)

/* Moves the values to their parts. The space has room for a block of each part and one more. */
VECTOR_INLINE void split_by_plan(value_t *array, const idx size, const plan_t plan, char *space, open_t *open, uint16_t *opened, value_t *beyond,
                                 uint8_t *rest, const uint8_t *part_of_cell, const int type) {
    const bound_t low = plan.low;
    const int shift = plan.shift, parts = plan.parts;
    const uint64_t skew = (uintptr_t)array % BLOCK_BYTES;
    char *const first_blocks = space + (skew - (uintptr_t)space) % BLOCK_BYTES;
    uint32_t full;
#define PART_OF(from) (part_of_cell ? (distance_t)part_of_cell[cell_of(key_at(from), low, shift)] : distance(key_at(from), low) >> shift)
    {
        memset(opened, 0, (size_t)parts * sizeof(*opened));
        for (int k = 0; k < parts; k++) open[k].place = (uintptr_t)first_blocks - skew + (uint64_t)k * BLOCK_BYTES;
        uint64_t next = ((uintptr_t)array - skew) | UINT64_C(1) << PLACE_BITS;
#define WRITE(from) do { \
            const distance_t part = PART_OF(from); \
            uint64_t now = open[part].place; \
            const uint64_t place = PLACE_OF(now), opening = now - place + next, after = next + BLOCK_BYTES; \
            move_value((void *)(uintptr_t)(place + skew), from); \
            now += sizeof(value_t); \
            __asm__("testb %4, %b0\n\tcmove %2, %0\n\tcmove %3, %1" : "+q"(now), "+r"(next) : "r"(opening), "r"(after), "i"(BLOCK_BYTES - 1) : "cc"); \
            open[part].place = now; \
        } while (0)
        idx i = 0;
        while (i < size) {
            const idx stop = min_idx(size, i + (idx)MOST_OPENED * BLOCK);
            for (; i <= stop - UNROLLED; i += UNROLLED) {
                value_t *const from = array + i;
                _Pragma("GCC unroll 2") for (size_t j = 0; j < UNROLLED * sizeof(value_t); j += 64) _mm_prefetch((const char *)from + FETCH + j, _MM_HINT_T0);
                if (type != INTEGERS) _Pragma("GCC unroll 4") for (int j = 0; j < UNROLLED; j += LANES) store(from + j, vector_key(load(from + j), type));
                _Pragma("GCC unroll 8") for (int j = 0; j < UNROLLED; j++) WRITE(from + j);
            }
            for (; i < stop; i++) {
                if (type != INTEGERS) array[i] = to_key(array[i], type);
                WRITE(array + i);
            }
            /* The highest bit of the number of opened blocks is moved, so that there is room for the next ones. */
            for (int k = 0; k < parts; k++) {
                opened[k] = (uint16_t)(opened[k] + (open[k].place >> 63));
                open[k].place &= ~(UINT64_C(1) << 63);
            }
        }
#undef WRITE
        full = (uint32_t)((PLACE_OF(next) + skew - (uintptr_t)array) / BLOCK_BYTES);
        /* The first block of a part completes the one that is open. What it had there is the rest. */
        idx start = 0;
        uint32_t block = 0;
        for (int k = 0; k < parts; k++) {
            const uint64_t place = PLACE_OF(open[k].place);
            const size_t used = (size_t)(place % BLOCK_BYTES);
            const idx blocks = (idx)opened[k] * MOST_OPENED + (idx)(open[k].place >> PLACE_BITS);
            rest[k] = (uint8_t)(used / sizeof(value_t));
            if (blocks > 0) memcpy((char *)(uintptr_t)place + skew, first_blocks + k * BLOCK_BYTES + used, BLOCK_BYTES - used);
            start += blocks * BLOCK + rest[k];
            const uint32_t end = (uint32_t)((start + BLOCK - 1) / BLOCK);
            open[k].blocks.write = block;
            open[k].blocks.read = end < full ? end : full > block ? full : block;
            block = end;
        }
    }

    /* The last block of a part may go beyond its end, and that of the last part beyond the array. */
    const uint32_t fitting = (uint32_t)(size / BLOCK);
    for (int k = 0; k < parts; k++) {
        while (open[k].blocks.write < open[k].blocks.read) {
            if (PART_OF(array + (idx)open[k].blocks.write * BLOCK) == (distance_t)k) {
                open[k].blocks.write++;
                continue;
            }
            const value_t *last = array + (idx)--open[k].blocks.read * BLOCK;
            distance_t part = PART_OF(last);
            block_t moving = load_block(last);
            for (;;) {
                const uint32_t to = open[part].blocks.write++;
                value_t *place = array + (idx)to * BLOCK;
                _mm_prefetch((const char *)(place + 2 * BLOCK), _MM_HINT_T0);
                _mm_prefetch((const char *)(place + 2 * BLOCK) + 64, _MM_HINT_T0);
                if (to >= open[part].blocks.read) {
                    store_block(to < fitting ? place : beyond, moving);
                    break;
                }
                const block_t next = load_block(place);
                part = PART_OF(place);
                store_block(place, moving);
                moving = next;
            }
        }
    }

    idx start = 0;
    for (int k = 0; k < parts; k++) {
        const uint32_t first = (uint32_t)((start + BLOCK - 1) / BLOCK), last = open[k].blocks.write;
        const idx end = start + (idx)(last - first) * BLOCK + rest[k], blocks_end = (idx)last * BLOCK;
        const value_t *left = (const value_t *)(const void *)(first_blocks + k * BLOCK_BYTES);
        if (last > first && blocks_end > end) {
            const idx over = blocks_end - end;
            if (last > fitting) {
                copy(array + blocks_end - BLOCK, beyond, BLOCK - over);
                copy(array + start, beyond + BLOCK - over, over);
            } else {
                copy(array + start, array + end, over);
            }
            copy(array + start + over, left, rest[k]);
        } else {
            const idx room = min_idx((idx)first * BLOCK - start, rest[k]);
            copy(array + start, left, room);
            copy(array + blocks_end, left + room, rest[k] - room);
        }
        start = end;
    }
#undef PART_OF
}

#define SPLIT_EVENLY(so_many) do { \
        WORK_FOR(so_many); \
        const uint8_t *const part_of_cell = NULL; \
        if (type == INTEGERS) SPLIT(INTEGERS); \
        else if (type == UNSIGNED) SPLIT(UNSIGNED); \
        else SPLIT(FLOATS); \
    } while (0)
VECTOR_CODE static NOT_INLINE void split_evenly(value_t *array, idx size, plan_t plan, int type) { SPLIT_EVENLY(1 << PART_BITS); }
VECTOR_CODE static NOT_INLINE void split_evenly_with_less(value_t *array, idx size, plan_t plan, int type) { SPLIT_EVENLY(1 << FEWER_PART_BITS); }
#undef SPLIT_EVENLY

#define SPLIT_CELLS(so_many) do { \
        WORK_FOR(so_many); \
        uint8_t part_of_cell[PLAN_CELLS]; \
        for (int k = 0; k < plan.parts; k++) memset(part_of_cell + cuts[k], k, (size_t)(cuts[k + 1] - cuts[k])); \
        SPLIT(INTEGERS); \
    } while (0)
VECTOR_CODE static NOT_INLINE void split_cells(value_t *array, idx size, plan_t plan, const uint16_t *cuts) { SPLIT_CELLS(PLAN_PARTS); }
VECTOR_CODE static NOT_INLINE void split_cells_with_less(value_t *array, idx size, plan_t plan, const uint16_t *cuts) { SPLIT_CELLS(FEWER_PLAN_PARTS); }
#undef SPLIT_CELLS
#undef SPLIT
#undef WORK_FOR

/*
 * Whether the keys seem to be spread evenly from min to max. The range is divided into 8 to 16 cells. None
 * of them may have many more keys of a sample than it should, and most of them must have one.
 */
static NOT_INLINE bool seems_even(const value_t *array, idx size, bound_t min, bound_t max) {
    uint8_t counts[16] = {0};
    const distance_t range = distance(max, min);
    const int shift = max_int(0, bit_length(range) - 4);
    const idx step = size / SAMPLE;
    for (int i = 0; i < SAMPLE; i++)
        counts[distance(key_at(array + i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32)), min) >> shift]++;
    const int cells = (int)(range >> shift) + 1;
    int most = 0, empty = 0;
    for (int i = 0; i < cells; i++) {
        most = max_int(most, counts[i]);
        empty += counts[i] == 0;
    }
    return empty <= cells / 4 && most <= 10 + 1.5 * SAMPLE * (double)((distance_t)1 << shift) / (double)range;
}

/* The plan for values whose keys are spread evenly from min to max. The parts have at least LEAST_GROUP values on average. */
static plan_t plan_evenly(idx size, bound_t min, bound_t max, int most_bits) {
    const distance_t range = distance(max, min);
    int shift = max_int(0, bit_length(range) - most_bits);
    while (shift < 8 * (int)sizeof(range) - 1 && size / (idx)((range >> shift) + 1) < LEAST_GROUP) shift++;
    return (plan_t){min, shift, (int)(range >> shift) + 1};
}

/*
 * The plan for values that are spread in any other way. A sample tells how many are in each cell, and
 * neighbouring cells are put together until they have their share. If more than half of the values are in
 * one cell, only this one is divided into cells. The plan has no parts if there would be few, or one with
 * a quarter of the values.
 */
static NOT_INLINE plan_t plan_by_sample(const value_t *array, idx size, int most, uint16_t *cuts) {
    uint16_t counts[PLAN_CELLS];
    const int count = (int)min_idx(PLAN_CELLS, size / 32), share = (count + most - 1) / most;
    const idx step = size / count;
#define SAMPLE_KEY(i) key_at(array + i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32))
    bound_t low = key_at(array), high = low;
    for (int i = 0; i < count; i++) {
        const bound_t key = SAMPLE_KEY(i);
        low = key < low ? key : low;
        high = key > high ? key : high;
    }
    plan_t plan = {low, 0, 0};
    for (;;) {
        int largest = 0;
        plan.shift = max_int(0, bit_length(distance(high, plan.low)) - 9);
        memset(counts, 0, sizeof(counts));
        for (int i = 0; i < count; i++) counts[cell_of(SAMPLE_KEY(i), plan.low, plan.shift)]++;
        for (int i = 1; i < PLAN_CELLS; i++) if (counts[i] > counts[largest]) largest = i;
        if (counts[largest] < count / 4) break;
        if (counts[largest] <= count / 2 || plan.shift == 0) return plan;
        plan.low = (bound_t)((distance_t)plan.low + ((distance_t)largest << plan.shift));
        high = (bound_t)((distance_t)plan.low + (((distance_t)1 << plan.shift) - 1));
    }
#undef SAMPLE_KEY
    int sum = 0;
    cuts[0] = 0;
    for (int i = 0; i < PLAN_CELLS; i++) {
        if (sum > 0 && sum + counts[i] / 2 >= share && plan.parts < most - 1) {
            cuts[++plan.parts] = (uint16_t)i;
            sum = 0;
        }
        sum += counts[i];
    }
    cuts[++plan.parts] = PLAN_CELLS;
    /* A few parts are found faster by pivots. */
    if (plan.parts < 8) plan.parts = 0;
    return plan;
}

/* The first key of a cell */
static inline bound_t start_of_cell(plan_t plan, int cell) { return (bound_t)((distance_t)plan.low + ((distance_t)cell << plan.shift)); }

/* How many of the first values have a key up to the limit, if all of these come first. The guess saves most of the search. */
static idx end_of_part(const value_t *array, idx size, bound_t limit, idx guess) {
    idx low = 0, high = size, step = (idx)1 << (bit_length((uint64_t)guess) / 2 + 1);
    if (guess < size && key_at(array + guess) <= limit) {
        low = guess + 1;
        while (high - low > step && key_at(array + low + step) <= limit) {
            low += step + 1;
            step *= 2;
        }
        high = min_idx(high, low + step);
    } else {
        high = min_idx(guess, size);
        while (high > step && key_at(array + high - step) > limit) {
            high -= step;
            step *= 2;
        }
        low = max_idx(0, high - step);
    }
    while (low < high) {
        const idx middle = low + (high - low) / 2;
        if (key_at(array + middle) <= limit) low = middle + 1;
        else high = middle;
    }
    return low;
}

/* ---------------------------------------------------------------------------- sort the parts */

/* Splits numbers of a type, whose keys are spread evenly from min to max, into many parts and sorts these. */
VECTOR_CODE static NOT_INLINE void sort_even_parts(value_t *array, idx size, bound_t min, bound_t max, part_t part, int type) {
    const bool most = HAS_SPACE(part);
    const plan_t plan = plan_evenly(size, min, max, most ? PART_BITS : FEWER_PART_BITS);
    if (most) split_evenly(array, size, plan, type);
    else split_evenly_with_less(array, size, plan, type);
    const idx expected = size / plan.parts;
    part.depth++;
    for (int k = 1; k <= plan.parts; k++) {
        const bound_t last = k == plan.parts ? max : start_of_cell(plan, k) - 1;
        const idx count = k == plan.parts ? size : end_of_part(array, size, last, expected);
        part.even = count <= 2 * expected;
        if (count > 0) SORT_BETWEEN(array, count, start_of_cell(plan, k - 1), last, part);
        array += count;
        size -= count;
    }
}

/* The same for keys that are spread in any other way. Returns false if there is no good way to do this. */
VECTOR_CODE static NOT_INLINE bool sort_planned_parts(value_t *array, idx size, bound_t min, bound_t max, part_t part) {
    uint16_t cuts[PLAN_PARTS + 1];
    const bool most = HAS_SPACE(part);
    const plan_t plan = plan_by_sample(array, size, most ? PLAN_PARTS : FEWER_PLAN_PARTS, cuts);
    if (plan.parts == 0) return false;
    if (most) split_cells(array, size, plan, cuts);
    else split_cells_with_less(array, size, plan, cuts);
    const idx expected = size / plan.parts;
    part.depth += 2;
    part.splits--;
    for (int k = 1; k <= plan.parts; k++) {
        const bound_t last = k == plan.parts ? max : start_of_cell(plan, cuts[k]) - 1;
        const idx count = k == plan.parts ? size : end_of_part(array, size, last, expected);
        /* The outer parts may go far beyond the cells. */
        part.even = k > 1 && k < plan.parts && count <= 2 * expected;
        if (count > 0) SORT_BETWEEN(array, count, min, last, part);
        array += count;
        size -= count;
        min = (bound_t)((distance_t)last + 1);
    }
    return true;
}
