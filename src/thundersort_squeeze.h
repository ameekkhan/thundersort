/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Squeezing 64-bit numbers of which only a few bits differ, at any places. Included by thundersort_quicksort.h.
 *
 * Keys made of several small fields are an example, or whole numbers of the type double. The range of such numbers can
 * be wide, but the bits that are the same in all of them do not matter for the order. Without these, 32 bits are enough.
 */
enum {
    MOST_SQUEEZED = 32,        /* So many bits may differ. */
    CHECKED_AT_ONCE = 4096,    /* numbers before the next look whether there are more */
    LEAST_DIFFERENT = 20       /* A sample must have so many different values. Fewer are split faster. */
};

/* The instructions that take the bits out of a number and put them back need many times as long on some older processors. */
static bool can_squeeze(uvalue_t different) {
    return __builtin_popcountll(different) <= MOST_SQUEEZED && __builtin_cpu_supports("bmi2")
        && !__builtin_cpu_is("znver1") && !__builtin_cpu_is("znver2") && !__builtin_cpu_is("bdver4");
}

/* Whether a sorted sample looks as if this is possible and worth it. */
VECTOR_CODE static bool seem_squeezable(const value_t *sample) {
    /* If the range has at most 32 bits, the values become 32-bit values without this. */
    if (offset(sample[SAMPLE - 1], sample[0]) <= UINT32_MAX) return false;
    int values = 1;
    uvalue_t different = 0;
    for (int i = 1; i < SAMPLE; i++) {
        values += sample[i] != sample[i - 1];
        different |= (uvalue_t)sample[i] ^ (uvalue_t)sample[0];
    }
    return values >= LEAST_DIFFERENT && can_squeeze(different);
}

/* The bits in which the values of some numbers differ from the first value */
VECTOR_INLINE uvalue_t find_differences(const value_t *array, idx size, value_t first, const int type) {
    const vector_t firsts = fill(first);
    vector_t bits[4];
    idx i = 0;
    _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) bits[j] = fill(0);
    for (; i <= size - 4 * LANES; i += 4 * LANES)
        _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++)
            bits[j] = either(bits[j], differences(vector_key(load(array + i + j * LANES), type), firsts));
    value_t found[LANES];
    store(found, either(either(bits[0], bits[1]), either(bits[2], bits[3])));
    uvalue_t different = 0;
    for (int j = 0; j < LANES; j++) different |= (uvalue_t)found[j];
    for (; i < size; i++) different |= (uvalue_t)to_key(array[i], type) ^ (uvalue_t)first;
    return different;
}

/*
 * Sorts 64-bit numbers of which at most 32 bits differ as 32-bit values, for which twice as many fit into the caches
 * and the vectors. Only these bits are kept, next to each other, in the first half of the array. The others are the
 * same in all numbers. Their order stays the same, because it only depends on the bits that differ. All accesses here
 * may have any type, so the compiler keeps their order to those of the 32-bit values in thundersort.
 */
__attribute__((target("avx2,popcnt,bmi2"))) static NOT_INLINE void sort_squeezed(value_t *array, idx size, uint64_t mask, int type) {
    /* With the highest bit turned, the bits of the values have the order of unsigned numbers. */
    const uint64_t turned = type == UNSIGNED ? 0 : SIGN_BIT, middle = UINT64_C(1) << 31;
    const uint64_t others = ((uint64_t)(type == FLOATS ? to_key(array[0], FLOATS) : array[0]) ^ turned) & ~mask;
    char *bytes = (char *)array;
    uint64_t number;
    int32_t squeezed;
#define SQUEEZE(KEY) for (idx i = 0; i < size; i++) { \
        memcpy(&number, bytes + 8 * i, sizeof(number)); \
        squeezed = (int32_t)(uint32_t)(_pext_u64((uint64_t)KEY(number) ^ turned, mask) ^ middle); \
        memcpy(bytes + 4 * i, &squeezed, sizeof(squeezed)); \
    }
#define PUT_BACK(NUMBER) for (idx i = size - 1; i >= 0; i--) { \
        memcpy(&squeezed, bytes + 4 * i, sizeof(squeezed)); \
        number = (uint64_t)NUMBER((_pdep_u64((uint32_t)squeezed ^ middle, mask) | others) ^ turned); \
        memcpy(bytes + 8 * i, &number, sizeof(number)); \
    }
#define AS_IT_IS(number) (number)
#define KEY_OF_FLOAT(number) to_key((value_t)(number), FLOATS)
#define FLOAT_OF_KEY(key) from_key((value_t)(key), FLOATS)
    if (type == FLOATS) SQUEEZE(KEY_OF_FLOAT) else SQUEEZE(AS_IT_IS)
    thundersort((int *)(void *)array, (size_t)size);
    if (type == FLOATS) PUT_BACK(FLOAT_OF_KEY) else PUT_BACK(AS_IT_IS)
#undef SQUEEZE
#undef PUT_BACK
}

/* Returns false without changing the numbers if too many bits differ. */
VECTOR_CODE static NOT_INLINE bool sort_by_squeezing(value_t *array, idx size, int type) {
    const value_t first = to_key(array[0], type);
    uvalue_t different = 0;
    /* In small steps, because it often shows soon that there are too many. */
    for (idx i = 0; i < size; i += CHECKED_AT_ONCE) {
        const idx count = min_idx(CHECKED_AT_ONCE, size - i);
        different |= type == INTEGERS ? find_differences(array + i, count, first, INTEGERS)
            : type == UNSIGNED ? find_differences(array + i, count, first, UNSIGNED) : find_differences(array + i, count, first, FLOATS);
        if (!can_squeeze(different)) return false;
    }
    sort_squeezed(array, size, different, type);
    return true;
}
