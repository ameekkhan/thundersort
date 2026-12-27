/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/* Compares thundersort.hpp with std::sort, for all types and for each kind of array that knows its size */
#include "thundersort.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#if __cplusplus >= 202002L
#include <span>
#endif

static std::mt19937_64 numbers(1);
static long checks;

static void check(bool passed, const char *what, std::size_t size) {
    checks++;
    if (!passed) { std::fprintf(stderr, "Failed: %s with %zu values\n", what, size); std::exit(1); }
}

template <class T> struct Number {
    static T next() { return static_cast<T>(static_cast<int64_t>(numbers())); }
    static bool less(T a, T b) { return a < b; }
};
/* Few different keys, so that the rows decide often */
template <class Row> struct Pair {
    static Row next() { Row row; row.row = numbers(); row.key = static_cast<decltype(row.key)>(numbers() % 100); return row; }
    static bool less(const Row &a, const Row &b) { return a.key < b.key || (!(b.key < a.key) && a.row < b.row); }
};

/* Any class with data() and size() */
template <class T> struct Part {
    T *first; std::size_t count;
    T *data() const { return first; }
    std::size_t size() const { return count; }
};

template <class T, class Kind> void test(const char *name) {
    for (std::size_t size : {0, 1, 2, 3, 16, 100, 1000, 5000, 300000}) {
        std::vector<T> values(size);
        for (T &value : values) value = Kind::next();
        std::vector<T> expected = values, part = values;
        std::sort(expected.begin(), expected.end(), Kind::less);
        auto same = [&](const std::vector<T> &sorted) { return !size || !std::memcmp(sorted.data(), expected.data(), size * sizeof(T)); };
#ifdef THUNDERSORT_PARALLEL
        std::vector<T> cores = values, four = values;
        check(thundersort_parallel(cores) == 0 && same(cores), name, size);
        check(thundersort_parallel(four, 4) == 0 && same(four), name, size);
#endif
        check(thundersort(values) == 0 && same(values), name, size);
        check(thundersort(Part<T>{part.data(), size}) == 0 && same(part), name, size);
    }
    T plain[100], expected[100];
    std::array<T, 100> array;
    for (int i = 0; i < 100; i++) plain[i] = array[i] = expected[i] = Kind::next();
    std::sort(expected, expected + 100, Kind::less);
    check(thundersort(plain) == 0 && !std::memcmp(plain, expected, sizeof plain), name, 100);
    check(thundersort(array) == 0 && !std::memcmp(array.data(), expected, sizeof expected), name, 100);
#if __cplusplus >= 202002L
    std::shuffle(plain, plain + 100, numbers);
    check(thundersort(std::span<T>(plain)) == 0 && !std::memcmp(plain, expected, sizeof plain), name, 100);
#endif
}

int main() {
    if (thundersort(nullptr, 0)) { std::puts("ThunderSort needs a processor with AVX2, and this one has none."); return 1; }
    test<int, Number<int>>("int");
    test<uint32_t, Number<uint32_t>>("uint32_t");
    test<float, Number<float>>("float");
    test<int64_t, Number<int64_t>>("int64_t");
    test<uint64_t, Number<uint64_t>>("uint64_t");
    test<double, Number<double>>("double");
    test<thundersort_int64_row, Pair<thundersort_int64_row>>("int64_t with row numbers");
    test<thundersort_uint64_row, Pair<thundersort_uint64_row>>("uint64_t with row numbers");
    test<thundersort_double_row, Pair<thundersort_double_row>>("double with row numbers");
    std::printf("Passed %ld checks of the C++ header.\n", checks);
}
