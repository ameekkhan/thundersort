/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
#ifndef THUNDERSORT_HPP
#define THUNDERSORT_HPP
#include "thundersort.h"
#include <cstddef>
/*
 * Optional, for programs in C++11 or later. Programs in C only need thundersort.h.
 * Here the size and the type of the values come from the array itself, so one name is enough for all types:
 *
 *     std::vector<int> numbers = {5, -3, 9, 0};
 *     thundersort(numbers);
 *
 * This works for std::vector, std::array, std::span, arrays such as int numbers[4], and everything else that has
 * data() and size(). It calls the function in thundersort.h for the type of the values, and returns the same: 0, or -1
 * on a processor without AVX2, which leaves the values as they are.
 */
namespace thundersort_detail {
template <class Values> auto data(Values &values) -> decltype(values.data()) { return values.data(); }
template <class Values> auto size(const Values &values) -> decltype(values.size()) { return values.size(); }
template <class T, std::size_t N> T *data(T (&values)[N]) { return values; }
template <class T, std::size_t N> std::size_t size(const T (&)[N]) { return N; }

#define THUNDERSORT_TYPE(type, name) \
    inline int sort(type *values, std::size_t size) { return ::name(values, size); } \
    inline int sort(type *values, std::size_t size, int threads) { return ::name##_parallel(values, size, threads); }
THUNDERSORT_TYPE(int, thundersort)
THUNDERSORT_TYPE(uint32_t, thundersort_uint32)
THUNDERSORT_TYPE(float, thundersort_float)
THUNDERSORT_TYPE(int64_t, thundersort_int64)
THUNDERSORT_TYPE(uint64_t, thundersort_uint64)
THUNDERSORT_TYPE(double, thundersort_double)
THUNDERSORT_TYPE(thundersort_int64_row, thundersort_int64_rows)
THUNDERSORT_TYPE(thundersort_uint64_row, thundersort_uint64_rows)
THUNDERSORT_TYPE(thundersort_double_row, thundersort_double_rows)
#undef THUNDERSORT_TYPE

/* All other types, and values that are const */
template <class T, class... Rest> int sort(T *, Rest...) {
    static_assert(sizeof(T) == 0, "ThunderSort sorts int, uint32_t, float, int64_t, uint64_t, double and the pairs with row numbers of "
                                  "thundersort.h, and they must not be const");
    return -1;
}
}

template <class Values> int thundersort(Values &&values) {
    return thundersort_detail::sort(thundersort_detail::data(values), static_cast<std::size_t>(thundersort_detail::size(values)));
}
/* With several threads, if the sources are compiled with -DTHUNDERSORT_PARALLEL -pthread. With 0, one for every core. */
template <class Values> int thundersort_parallel(Values &&values, int threads = 0) {
    return thundersort_detail::sort(thundersort_detail::data(values), static_cast<std::size_t>(thundersort_detail::size(values)), threads);
}
#endif
