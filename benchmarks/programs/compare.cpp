/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Compares thundersort with two published sorts, each one from its own repository, with one thread:
 *
 *   vqsort     vectorised quicksort of Google Highway
 *   x86-simd   vectorised quicksort of Intel's x86-simd-sort
 *
 * "values" are 32-bit integers. "rows" are 64-bit integers with a key in the upper half and the number
 * of its row in the lower half. Every sort gets the same integers and must give the same result, which
 * is checked with their order and a checksum.
 *
 * "rows64" are 64-bit keys with 64-bit row numbers. vqsort gets them as K64V64, and x86-simd-sort as two
 * arrays for keyvalue_qsort, for which it was made. Only thundersort and std::sort also order equal keys by
 * their rows here, the others may leave them in any order.
 *
 * For fewer than 4 million values, that many are sorted in pieces of the given size, and the time is
 * for all of them. Prints nanoseconds for each value.
 *
 * If the values take more than 2 GB, there is no second copy of them. They are generated again before
 * each sort, which is not a part of its time. So a billion values of "values" need 4 GB of memory, and
 * 10 billion of "rows64" 160 GB. Only "rows" are limited to 2^32 values, as their row numbers have 32 bits.
 *
 * compare_threads is the same program with "threads" as another sort, which is thundersort_parallel. There x86-simd
 * also uses several threads, by its option XSS_USE_OPENMP. OMP_NUM_THREADS sets their number for both.
 *
 * Usage: compare values|rows|rows64|uint32|float|int64|uint64|double size [shape,shape,...] [sort,sort,...]
 * An empty argument "" for the shapes means all of them.
 */
#include "data.hpp"
#include "thundersort.h"
#include "hwy/contrib/sort/vqsort.h"
#include "x86simdsort-static-incl.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <type_traits>

static void thunder_sort(int32_t *a, size_t n) { thundersort(a, n); }
static void thunder_sort(int64_t *a, size_t n) { thundersort_int64(a, n); }
static void thunder_sort(uint32_t *a, size_t n) { thundersort_uint32(a, n); }
static void thunder_sort(uint64_t *a, size_t n) { thundersort_uint64(a, n); }
static void thunder_sort(float *a, size_t n) { thundersort_float(a, n); }
static void thunder_sort(double *a, size_t n) { thundersort_double(a, n); }

#ifdef THUNDERSORT_PARALLEL
#include <omp.h>
static void parallel_sort(int32_t *a, size_t n) { thundersort_parallel(a, n, omp_get_max_threads()); }
static void parallel_sort(int64_t *a, size_t n) { thundersort_int64_parallel(a, n, omp_get_max_threads()); }
static void parallel_sort(uint32_t *a, size_t n) { thundersort_uint32_parallel(a, n, omp_get_max_threads()); }
static void parallel_sort(uint64_t *a, size_t n) { thundersort_uint64_parallel(a, n, omp_get_max_threads()); }
static void parallel_sort(float *a, size_t n) { thundersort_float_parallel(a, n, omp_get_max_threads()); }
static void parallel_sort(double *a, size_t n) { thundersort_double_parallel(a, n, omp_get_max_threads()); }
#endif

/* The same layout as K64V64 of vqsort */
struct alignas(16) Pair { uint64_t row, key; };
static bool operator<(const Pair &a, const Pair &b) { return a.key != b.key ? a.key < b.key : a.row < b.row; }

template <class T>
static void sort_with(const std::string &name, T *a, size_t n) {
    if (name == "thundersort") thunder_sort(a, n);
#ifdef THUNDERSORT_PARALLEL
    else if (name == "threads") parallel_sort(a, n);
#endif
    else if (name == "vqsort") hwy::VQSort(a, n, hwy::SortAscending());
    else if (name == "x86-simd") x86simdsortStatic::qsort(a, n);
    else if (name == "std::sort") std::sort(a, a + n);
    else { std::fprintf(stderr, "Unknown sort %s\n", name.c_str()); std::exit(1); }
}

template <>
void sort_with<Pair>(const std::string &name, Pair *a, size_t n) {
    if (name == "thundersort") thundersort_uint64_rows(reinterpret_cast<thundersort_uint64_row *>(a), n);
#ifdef THUNDERSORT_PARALLEL
    else if (name == "threads") thundersort_uint64_rows_parallel(reinterpret_cast<thundersort_uint64_row *>(a), n, omp_get_max_threads());
#endif
    else if (name == "vqsort") hwy::VQSort(reinterpret_cast<hwy::K64V64 *>(a), n, hwy::SortAscending());
    else if (name == "x86-simd") {
        /* The keys and then the rows, see run */
        uint64_t *keys = reinterpret_cast<uint64_t *>(a);
        x86simdsortStatic::keyvalue_qsort(keys, keys + n, n);
    }
    else if (name == "std::sort") std::sort(a, a + n);
    else { std::fprintf(stderr, "Unknown sort %s\n", name.c_str()); std::exit(1); }
}

static uint64_t mix(uint64_t h) {
    h = (h ^ h >> 30) * UINT64_C(0xBF58476D1CE4E5B9);
    h = (h ^ h >> 27) * UINT64_C(0x94D049BB133111EB);
    return h ^ h >> 31;
}

/* A sum that does not depend on the order, and whether the values are in order */
struct Check { uint64_t sum; bool ordered; };

template <class T>
static Check check(const std::string &, const T *a, size_t n) {
    uint64_t sum = 0;
    bool ordered = true;
#ifdef _OPENMP
#pragma omp parallel for num_threads(helpers()) if (n > LARGE) reduction(+ : sum) reduction(&& : ordered)
#endif
    for (size_t i = 0; i < n; i++) {
        uint64_t bits = 0;
        std::memcpy(&bits, a + i, sizeof(T));
        sum += mix(bits);
        ordered = ordered && (i == 0 || !(a[i] < a[i - 1]));
    }
    return {sum, ordered};
}

/* x86-simd-sort needs all keys and then all rows. */
static bool is_separate(const std::string &name) { return name == "x86-simd"; }

template <>
Check check<Pair>(const std::string &name, const Pair *a, size_t n) {
    const bool separate = is_separate(name), rows_ordered = name == "thundersort" || name == "threads" || name == "std::sort";
    const uint64_t *keys = reinterpret_cast<const uint64_t *>(a);
    auto get = [=](size_t i) { return separate ? Pair{keys[n + i], keys[i]} : a[i]; };
    uint64_t sum = 0;
    bool ordered = true;
#ifdef _OPENMP
#pragma omp parallel for num_threads(helpers()) if (n > LARGE) reduction(+ : sum) reduction(&& : ordered)
#endif
    for (size_t i = 0; i < n; i++) {
        const Pair pair = get(i), last = i > 0 ? get(i - 1) : pair;
        sum += mix(pair.key + mix(pair.row));
        ordered = ordered && last.key <= pair.key && !(rows_ordered && pair < last);
    }
    return {sum, ordered};
}

/* Ends the program if these are not the same values as before, in order. */
template <class T>
static void demand_right(const std::string &name, uint64_t before, const T *a, size_t n) {
    const Check after = check(name, a, n);
    if (after.ordered && after.sum == before) return;
    std::fprintf(stderr, "\n%s: wrong result, %s, %s\n", name.c_str(), after.ordered ? "in order" : "not in order",
                 after.sum == before ? "same values" : "other values");
    std::exit(1);
}

/* Fills the array that is sorted next. */
template <class T>
static void prepare(const std::string &, const T *input, T *a, size_t n) { std::memcpy(a, input, n * sizeof(T)); }
template <>
void prepare<Pair>(const std::string &name, const Pair *input, Pair *a, size_t n) {
    if (!is_separate(name)) {
        std::memcpy(a, input, n * sizeof(Pair));
        return;
    }
    uint64_t *keys = reinterpret_cast<uint64_t *>(a);
    for (size_t i = 0; i < n; i++) keys[i] = input[i].key, keys[n + i] = input[i].row;
}

/* The same for large data, which is sorted where it was generated. */
template <class T>
static double run_once(const std::string &name, T *a, size_t size) {
    const uint64_t before = check(name, a, size).sum;
    auto start = std::chrono::steady_clock::now();
    sort_with(name, a, size);
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    demand_right(name, before, a, size);
    return seconds * 1e9 / static_cast<double>(size);
}

template <class T>
static double run(const std::string &name, const std::vector<T> &input, T *a, size_t size) {
    size_t pieces = input.size() / size;
    for (size_t i = 0; i < pieces; i++) prepare(name, input.data() + i * size, a + i * size, size);
    auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < pieces; i++) sort_with(name, a + i * size, size);
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (size_t i = 0; i < pieces; i++) demand_right(name, check("", input.data() + i * size, size).sum, a + i * size, size);
    return seconds * 1e9 / static_cast<double>(input.size());
}

/* A value of the type for a key. 64-bit integers have the key in the upper half and a hash of it in the lower one. */
static uint64_t wide(int key) {
    return static_cast<uint64_t>(static_cast<uint32_t>(key)) << 32 | mix(static_cast<uint32_t>(key)) >> 32;
}
static void convert(int key, int64_t &v) { v = static_cast<int64_t>(wide(key)); }
static void convert(int key, uint64_t &v) { v = wide(key) ^ UINT64_C(1) << 63; }
static void convert(int key, uint32_t &v) { v = static_cast<uint32_t>(key) ^ UINT32_C(1) << 31; }
static void convert(int key, float &v) { v = static_cast<float>(key) / 1000; }
static void convert(int key, double &v) { v = static_cast<double>(key) / 1000; }

/* Every bit moves to three times its place. */
static uint64_t spread(uint64_t bits) {
    uint64_t result = 0;
    for (int i = 0; i < 21; i++) result |= (bits >> i & 1) << 3 * i;
    return result;
}

/*
 * Data that depends on the type. Returns false for all other kinds.
 *   database-keys       a country (8 bits), a day (16) and a status (4), each in its own field of a 64-bit key
 *   map-positions       three coordinates with 7 bits each, whose bits take turns (Morton codes)
 *   whole-numbers       from -50,000 to 50,000, as double
 *   swapped-neighbours  ascending numbers. In each 100 of them, two that are at most 31 places apart are swapped.
 *   late-values         ascending times. One in 20 is up to 19 places late.
 */
template <class T>
static bool generate_special(const std::string &shape, T *a, size_t n) {
    const std::vector<std::string> kinds = {"database-keys", "map-positions", "whole-numbers", "swapped-neighbours", "late-values"};
    const size_t kind = static_cast<size_t>(std::find(kinds.begin(), kinds.end(), shape) - kinds.begin());
    if (kind == kinds.size()) return false;
    if ((kind < 2 && !std::is_same_v<T, int64_t>) || (kind == 2 && !std::is_same_v<T, double>)) { std::fprintf(stderr, "Not for this type: %s\n", shape.c_str()); std::exit(1); }
#ifdef _OPENMP
#pragma omp parallel for num_threads(helpers()) if (n > LARGE)
#endif
    for (size_t i = 0; i < n; i++) {
        const uint64_t r = mix(i);
        int64_t v = 0;
        if (kind == 0) v = static_cast<int64_t>((r & 255) << 52 | (r >> 8 & 65535) << 24 | (r >> 24 & 15));
        else if (kind == 1) v = static_cast<int64_t>(UINT64_C(1) << 61 | spread((r & 127) << 10) | spread((r >> 7 & 127) << 5) << 1 | spread(r >> 14 & 127) << 2);
        else if (kind == 2) v = static_cast<int64_t>(r % 100001) - 50000;
        else if (kind == 3) {
            const uint64_t pair = mix(~(i / 100));
            const size_t first = pair % 69, second = first + 1 + (pair >> 32) % 31, place = i % 100;
            const size_t other = place == first ? i + second - first : place == second ? i - (second - first) : i;
            v = static_cast<int64_t>(other < n ? other : i) - (sizeof(T) == 4 ? INT32_MAX / 2 : 0);
        } else {
            v = static_cast<int64_t>(i) - (r % 20 == 0 ? static_cast<int64_t>(r >> 8 & 1023) % 20 : 0);
            v = sizeof(T) == 4 ? v - INT32_MAX / 2 : INT64_C(1767225600000000) + v * 1000 + static_cast<int64_t>(r >> 20 & 1023);
        }
        a[i] = static_cast<T>(v);
    }
    return true;
}

/* The values of a shape */
template <class T, bool rows>
static void generate_values(const std::string &shape, T *a, size_t n, bool separate = false) {
    uint64_t *keys = reinterpret_cast<uint64_t *>(a);
    if constexpr (!rows && (std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t> || std::is_same_v<T, double>))
        if (generate_special(shape, a, n)) return;
    generate(shape, n, [=](size_t i, int key) {
        if constexpr (rows) a[i] = static_cast<T>(static_cast<uint64_t>(static_cast<uint32_t>(key)) << 32 | i);
        else if constexpr (std::is_same_v<T, Pair>) {
            Pair pair;
            convert(key, pair.key), pair.row = i;
            if (separate) keys[i] = pair.key, keys[n + i] = pair.row;
            else a[i] = pair;
        }
        else if constexpr (std::is_same_v<T, int32_t>) a[i] = key;
        else convert(key, a[i]);
    });
    (void)separate, (void)keys;
}

template <class T, bool rows = false>
static void compare(size_t size, const std::vector<std::string> &shapes, const std::vector<std::string> &sorts) {
    size_t total = std::max<size_t>(1, 4000000 / size) * size;
    const bool large = total * sizeof(T) > size_t{2} << 30;
    std::vector<T> input(large ? 0 : total);
    const std::unique_ptr<T[]> a(new T[total]);  /* not filled with zeros first */
    std::printf("| Data |");
    for (auto &sort : sorts) std::printf(" %s |", sort.c_str());
    std::printf("\n| --- |");
    for (size_t i = 0; i < sorts.size(); i++) std::printf(" ---: |");
    std::printf("\n");
    for (auto &shape : shapes) {
        if (!large) generate_values<T, rows>(shape, input.data(), total);
        std::printf("| %s |", shape.c_str());
        for (auto &sort : sorts) {
            if (large) generate_values<T, rows>(shape, a.get(), total, is_separate(sort));
            std::printf(" %.3f |", large ? run_once(sort, a.get(), total) : run(sort, input, a.get(), size));
            std::fflush(stdout);
        }
        std::printf("\n");
    }
}

int main(int argc, char **argv) {
    std::string kind = argc > 1 ? argv[1] : "";
    size_t size = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 0;
    const std::vector<std::string> kinds = {"values", "rows", "rows64", "uint32", "float", "int64", "uint64", "double"};
    if (std::find(kinds.begin(), kinds.end(), kind) == kinds.end() || !size || (kind == "rows" && size > UINT32_MAX)) {
        std::fprintf(stderr, "Usage: %s values|rows|rows64|uint32|float|int64|uint64|double size [shapes] [sorts]\n", argv[0]);
        return 1;
    }
    auto shapes = split_names(argc > 3 && *argv[3] ? argv[3] : ALL_SHAPES);
    auto sorts = split_names(argc > 4 ? argv[4] : "thundersort,vqsort,x86-simd,std::sort");
    if (kind == "values") compare<int32_t>(size, shapes, sorts);
    else if (kind == "rows") compare<int64_t, true>(size, shapes, sorts);
    else if (kind == "rows64") compare<Pair>(size, shapes, sorts);
    else if (kind == "uint32") compare<uint32_t>(size, shapes, sorts);
    else if (kind == "float") compare<float>(size, shapes, sorts);
    else if (kind == "int64") compare<int64_t>(size, shapes, sorts);
    else if (kind == "uint64") compare<uint64_t>(size, shapes, sorts);
    else compare<double>(size, shapes, sorts);
    return 0;
}
