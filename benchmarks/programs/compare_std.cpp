/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Compares thundersort with std::sort of C++ and qsort of C on generated arrays, which needs no other
 * software. There is only one array, which is generated again for each sort. Results are checked for
 * order and by two checksums over all values.
 *
 * Usage: compare_std size [shape,shape,...] [sort,sort,...]
 */
#include "data.hpp"
#include "thundersort.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static int compare(const void *a, const void *b) {
    int x = *static_cast<const int *>(a), y = *static_cast<const int *>(b);
    return (x > y) - (x < y);
}

struct Checksums {
    uint64_t sum = 0, mixed = 0;
    bool operator==(const Checksums &other) const { return sum == other.sum && mixed == other.mixed; }
};

static Checksums checksums(const int *a, size_t n) {
    Checksums c;
    for (size_t i = 0; i < n; i++) {
        uint64_t value = static_cast<uint64_t>(static_cast<int64_t>(a[i])), h = value * 0x9E3779B97F4A7C15ULL;
        c.sum += value;
        c.mixed += (h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ULL;
    }
    return c;
}

static double run(const std::string &sort, const std::string &shape, int *a, size_t n) {
    generate(shape, a, n);
    Checksums expected = checksums(a, n);
    auto start = std::chrono::steady_clock::now();
    if (sort == "thundersort") thundersort(a, n);
    else if (sort == "std::sort") std::sort(a, a + n);
    else if (sort == "qsort") std::qsort(a, n, sizeof(int), compare);
    else { std::fprintf(stderr, "Unknown sort %s\n", sort.c_str()); std::exit(1); }
    std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
    for (size_t i = 1; i < n; i++) {
        if (a[i - 1] <= a[i]) continue;
        std::fprintf(stderr, "%s, %s: out of order at %zu\n", sort.c_str(), shape.c_str(), i);
        std::exit(1);
    }
    if (!(checksums(a, n) == expected)) {
        std::fprintf(stderr, "%s, %s: values changed\n", sort.c_str(), shape.c_str());
        std::exit(1);
    }
    return seconds.count();
}

int main(int argc, char **argv) {
    size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 0;
    if (!n) { std::fprintf(stderr, "Usage: %s size [shapes] [sorts]\n", argv[0]); return 1; }
    auto shapes = split_names(argc > 2 && *argv[2] ? argv[2] : ALL_SHAPES);
    auto sorts = split_names(argc > 3 ? argv[3] : "thundersort,std::sort,qsort");
    std::unique_ptr<int, void (*)(void *)> a(static_cast<int *>(std::malloc(n * sizeof(int))), std::free);
    if (!a) { std::fprintf(stderr, "Not enough memory\n"); return 1; }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("%zu ints, seconds\n\n| Data |", n);
    for (auto &sort : sorts) std::printf(" %s |", sort.c_str());
    std::printf("\n| --- |");
    for (size_t i = 0; i < sorts.size(); i++) std::printf(" ---: |");
    for (auto &shape : shapes) {
        std::printf("\n| %s |", shape.c_str());
        for (auto &sort : sorts) std::printf(" %.2f |", run(sort, shape, a.get(), n));
    }
    std::printf("\n");
}
