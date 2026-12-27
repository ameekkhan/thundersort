/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/* The generated data for the benchmarks. The same shape and size always gives the same values. */
#ifndef DATA_HPP
#define DATA_HPP
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

static const char *const ALL_SHAPES = "full-range,bell-curve,skewed,clusters,nearly-sorted,sorted-blocks";

static std::vector<std::string> split_names(const std::string &text) {
    std::vector<std::string> names;
    std::stringstream stream(text);
    for (std::string name; std::getline(stream, name, ',');) names.push_back(name);
    return names;
}

/* The threads that generate and check large data. The values are the same with any number of them. */
static const size_t LARGE = size_t{1} << 28;
#ifdef _OPENMP
#include <omp.h>
static int helpers() { return omp_get_num_procs(); }
#endif

static uint64_t next_random(uint64_t x) {
    x ^= x << 13; x ^= x >> 7;
    return x ^ x << 17;
}

/* The random number after so many steps. A step is linear in the bits, so that two, four and more can be done at once. */
static uint64_t skip_random(uint64_t x, size_t steps) {
    uint64_t step[64], twice[64];  /* what becomes of each bit */
    auto apply = [&step](uint64_t v) {
        uint64_t result = 0;
        for (int i = 0; i < 64; i++) result ^= v >> i & 1 ? step[i] : 0;
        return result;
    };
    for (int i = 0; i < 64; i++) step[i] = next_random(UINT64_C(1) << i);
    for (; steps; steps >>= 1) {
        if (steps & 1) x = apply(x);
        for (int i = 0; i < 64; i++) twice[i] = apply(step[i]);
        for (int i = 0; i < 64; i++) step[i] = twice[i];
    }
    return x;
}

template <class Put, class Next> static void fill(size_t n, Put put, Next next) {
    const size_t block = size_t{1} << 24;
#ifdef _OPENMP
#pragma omp parallel for num_threads(helpers()) if (n > LARGE)
#endif
    for (size_t start = 0; start < n; start += block) {
        uint64_t x = skip_random(88172645463325252ULL, start);
        for (size_t i = start; i < n && i < start + block; i++) {
            x = next_random(x);
            put(i, static_cast<int>(next(i, x, static_cast<int32_t>(x >> 32), static_cast<uint32_t>(x))));
        }
    }
}

/* Calls put(i, key) for every key of a shape. */
template <class Put> static void generate(const std::string &shape, size_t n, Put put) {
    double step = 4.0e9 / n;
    if (shape == "full-range") {
        fill(n, put, [](size_t, uint64_t, int32_t r, uint32_t) { return r; });
    } else if (shape == "bell-curve") {
        fill(n, put, [](size_t, uint64_t x, int32_t r, uint32_t low) {
            return (r >> 2) + (static_cast<int32_t>(low) >> 2) + (static_cast<int32_t>(x >> 16) >> 2)
                    + (static_cast<int32_t>(x >> 9) >> 2);
        });
    } else if (shape == "skewed") {
        fill(n, put, [](size_t, uint64_t, int32_t r, uint32_t low) { return static_cast<uint32_t>(r) >> (low & 31); });
    } else if (shape == "clusters") {
        fill(n, put, [](size_t, uint64_t, int32_t r, uint32_t low) {
            return (low & 7) * 500000000u + ((static_cast<uint32_t>(r) >> 1) % 100000000u >> (low >> 8 & 7));
        });
    } else if (shape == "nearly-sorted") {
        fill(n, put, [step](size_t i, uint64_t, int32_t r, uint32_t low) {
            return r % 100 == 0 ? static_cast<int32_t>(low) : static_cast<int32_t>(i * step - 2.0e9);
        });
    } else if (shape == "sorted-blocks") {
        fill(n, put, [](size_t i, uint64_t, int32_t r, uint32_t) {
            return static_cast<int32_t>(static_cast<int64_t>(i % 1000000) * 4000 - 2000000000) + (r & 1023);
        });
    } else {
        std::fprintf(stderr, "Unknown shape %s\n", shape.c_str());
        std::exit(1);
    }
}

inline void generate(const std::string &shape, int *a, size_t n) {
    generate(shape, n, [a](size_t i, int key) { a[i] = key; });
}

#endif
