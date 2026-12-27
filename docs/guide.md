# Guide

[The first steps](../README.md#get-started) are on the front page.

## Numbers

| Type | Function | Files in `src` |
| --- | --- | --- |
| `int` | `thundersort` | `thundersort.c` |
| `uint32_t` | `thundersort_uint32` | the same |
| `float` | `thundersort_float` | the same |
| `int64_t` | `thundersort_int64` | `thundersort.c` and `thundersort64.c` |
| `uint64_t` | `thundersort_uint64` | the same |
| `double` | `thundersort_double` | the same |
| `int64_t` with row numbers | `thundersort_int64_rows` | these two and `thundersort_rows.c` |
| `uint64_t` with row numbers | `thundersort_uint64_rows` | the same |
| `double` with row numbers | `thundersort_double_rows` | the same |

It is easiest to compile all three files. If you only need some types, the last column has the necessary ones.

The functions sort in ascending order and return 0. NaNs come last, and -0.0 comes before 0.0. The program finds out itself whether the processor has AVX2, so no compiler option is necessary. Without AVX2 the functions return -1 and leave the array as it is.

## Keys with row numbers

A database index needs to know which row each key came from. For 64-bit keys, use an array of pairs:

```c
#include <stdio.h>
#include "thundersort.h"

int main(void) {
    int64_t prices[] = {500, -20, 500, 7};
    thundersort_int64_row index[4];
    for (int i = 0; i < 4; i++) {
        index[i].key = prices[i];
        index[i].row = (uint64_t)i;
    }
    thundersort_int64_rows(index, 4);
    for (int i = 0; i < 4; i++) printf("%lld in row %llu\n", (long long)index[i].key, (unsigned long long)index[i].row);
    return 0;
}
```

This prints -20 in row 1, 7 in row 3, 500 in row 0 and 500 in row 2. Equal keys are ordered by their rows, so the result is always the same. The row can be any 64-bit number, for example an identifier or a pointer to a larger record.

For 32-bit keys, `thundersort_int64` is enough and needs half the space: put the key in the upper half of each 64-bit value and the row number in the lower half, `(int64_t)((uint64_t)(uint32_t)key << 32 | row)`.

## Programs in C++

ThunderSort is written in C, and an array in C does not know its size, so you always pass it. In C++ you can call the same functions. If you include the optional header `thundersort.hpp` instead of `thundersort.h`, the size is not needed:

```cpp
#include <cstdio>
#include <vector>
#include "thundersort.hpp"

int main() {
    std::vector<int> numbers = {5, -3, 9, 0};
    thundersort(numbers);
    for (int number : numbers) std::printf("%d ", number);
    std::printf("\n");
}
```

The C files are compiled as C, and the program as C++11 or later:

```sh
cc -O3 -Isrc -c src/*.c
c++ -O3 -std=c++11 -Isrc example.cpp thundersort*.o -o example && ./example
```

It prints `-3 0 5 9`. `thundersort(numbers)` is enough for all types in the first table, and `thundersort_parallel(numbers)` for [several threads](#several-threads). It works for `std::vector`, `std::array`, `std::span` and arrays such as `int numbers[4]`. An address alone, such as from `malloc`, has no size. For that, use `thundersort(address, size)` as in C.

## Several threads

ThunderSort uses one thread, unless you turn on the others when you compile it. This adds a second version of each function, which sorts one array with several threads:

```c
thundersort_parallel(numbers, 4, 0);
```

```sh
cc -O3 -DTHUNDERSORT_PARALLEL -pthread -Isrc example.c src/*.c -o example && ./example
```

The other functions get the same ending, such as `thundersort_double_parallel` and `thundersort_int64_rows_parallel`. The last argument is the number of threads, up to 64. With 0 there is one for each core of the processor.

It is worth it for large arrays, [mostly from a few million values on](../benchmarks/README.md#8-threads). Arrays of up to 100,000 values (200,000 for 32-bit types) and those in descending order are still sorted by one thread, and so are somewhat larger ones that are nearly in order. Each thread needs 0.3 MB of memory, whatever the size of the array is. If this memory is not available, one thread sorts the array.

## AVX-512

Some processors, mostly in servers, have AVX-512 instructions, which handle twice as many values at a time as AVX2. There is a separate version of the sort for them in the folder `avx512`. To use it, copy this folder too, add `-DTHUNDERSORT_AVX512` and compile its files with the others:

```sh
cc -O3 -DTHUNDERSORT_AVX512 -Isrc example.c src/*.c avx512/*.c -o example && ./example
```

The functions stay the same, also those for several threads. They use AVX2 if the processor has no AVX-512.

On a server with an Intel Xeon processor, this version was 1.1 to 1.4 times as fast as the better one of Google's and Intel's sorts for 100 million random values, and 1.2 to 1.3 times for 1 billion. With 8 threads, it was 1.8 to 1.9 times as fast as Intel's sort for 100 million random values, and 1.6 to 1.9 times for 1 billion. [The report](../benchmarks/avx512.md) has all results, also those where it was not the fastest.

## Supported systems

| Computer | State |
| --- | --- |
| Linux on an Intel processor with AVX2 | Tested with GCC 14 |
| macOS on an Intel processor with AVX2 | Tested with Apple Clang 17 |
| AMD processor with AVX2, such as Ryzen and EPYC | Should work, because it has the same instructions. Neither tested nor timed yet |
| Intel or AMD processor without AVX2 | Compiles, but the functions return -1 and do not sort |
| ARM processor, such as Apple M1 and later, AWS Graviton or Raspberry Pi | Does not compile |
| Windows | Not tested. The compiler of Visual Studio is not supported |

For Intel processors of the 6th to 10th generation, the option `-Wa,-mbranches-within-32B-boundaries` can save 1 to 3% of the time with GCC on Linux.

## Programs for every processor

ThunderSort only sorts on processors with AVX2. If your program also has to run on others, this example uses `qsort` of the C library there. `qsort` is slower, but it is available everywhere:

```c
#include <stdio.h>
#include <stdlib.h>
#if defined(__x86_64__)
#include "thundersort.h"
#endif

static int compare(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void sort(int *numbers, size_t size) {
#if defined(__x86_64__)
    if (thundersort(numbers, size) == 0) return;    /* the processor has AVX2 */
#endif
    qsort(numbers, size, sizeof(int), compare);
}

int main(void) {
    int numbers[] = {5, -3, 9, 0};
    sort(numbers, 4);
    for (int i = 0; i < 4; i++) printf("%d ", numbers[i]);
    printf("\n");
    return 0;
}
```

Compile it with ThunderSort on Intel and AMD processors, also if they may not have AVX2:

```sh
cc -O3 -Isrc example.c src/*.c -o example && ./example
```

On ARM processors, leave out ThunderSort's files:

```sh
cc -O3 example.c -o example && ./example
```

Both print `-3 0 5 9`.
