<h1 align="center">⚡ ThunderSort</h1>

<p align="center">
  <b>A fast sort in C for arrays of numbers, and for keys with row numbers as in a database index.</b>
</p>

<p align="center">
  <a href="#get-started"><img alt="Language: C" src="https://img.shields.io/badge/C-11-00599C"></a>
  <a href="#which-processors-does-it-work-on"><img alt="Instructions: AVX2 and AVX-512" src="https://img.shields.io/badge/SIMD-AVX2_%7C_AVX--512-f59e0b"></a>
  <a href="#why-thundersort"><img alt="Additional memory: less than 10 KB" src="https://img.shields.io/badge/extra_memory-%3C_10_KB-16a34a"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-6b7280"></a>
</p>

**It was raced against the sorts of Google and Intel on datasets from 1 million to 1 billion values.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/avx512/billion-overview-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion integers with AVX-512 by ThunderSort, Google vqsort and Intel x86-simd-sort, for 8 threads and for one thread" src="benchmarks/charts/avx512/billion-overview-light.svg">
</picture>

## Contents

1. [Why ThunderSort](#why-thundersort): what you get, and what was measured
2. [Results](#results)
   - [AVX-512 benchmarks](benchmarks/avx512.md)
   - [AVX2 benchmarks](benchmarks/README.md)
3. [Get started](#get-started): download it, and sort your first array
   - [Which processors does it work on?](#which-processors-does-it-work-on)
4. [Functions](#functions) for each type of number
5. [How it works](#how-it-works)
6. [Learn more](#learn-more): the guide, all steps with diagrams, and the tests
7. [From MergeSort++ to ThunderSort](#from-mergesort-to-thundersort)
8. [Related work](#related-work)
9. [License](#license)

## Why ThunderSort

| | What you get | What was measured |
| :---: | --- | --- |
| 🚀 | **Fast on random data.** It sorts whole vectors of numbers at once, with the AVX2 or AVX-512 instructions of the processor | 1 billion random values with AVX-512: 1.6 to 1.9 times as fast as Intel's sort with 8 threads, and 1.2 to 1.3 times as fast as the better one of Google's and Intel's with one |
| 🧠 | **It uses the order that your data already has,** instead of sorting it all again | 1 billion slightly unsorted values with AVX-512 and 8 threads: 7 to 20 times as fast as Intel's sort |
| 🪶 | **Hardly any additional memory.** It sorts inside your array and allocates nothing | At most 7.4 KB with AVX-512 and one thread, for up to 100 million values |
| 🧵 | **Several threads,** if you turn them on | 1 billion `int` values in 0.78 seconds with AVX-512 and 8 threads |
| 📦 | **Easy to add.** You include one header and compile three C files, with no other library | Tested with GCC on Linux and Clang on macOS |

## Results

These are average seconds of 10 runs with 1 billion random values, on Amazon servers with 8 cores of an Intel Xeon Platinum 8488C. All three sorts use AVX-512. For ThunderSort, this version is [an option](docs/guide.md#avx-512), and otherwise it uses AVX2. [What the types and the kinds of data are](benchmarks/avx512.md#kinds-of-data)

### With 8 threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/charts/avx512/billion-threads-types-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion random values of five types with AVX-512 for 8 threads and for one thread" src="benchmarks/charts/avx512/billion-threads-types-light.svg">
</picture>

If the values are only slightly unsorted, ThunderSort sorts 1 billion `int` values in **0.12 to 0.21 seconds**, and Intel's sort needs 1.54.

With 8 threads, ThunderSort is about 6 to 7 times as fast as with one. Several threads are [an option](docs/guide.md#several-threads) too. Google's vqsort sorts an array with one thread only, so it is in the next table.

### With only one thread

<!-- table avx512 summary -->
| Type | Input size | ThunderSort | Google vqsort | Intel x86-simd-sort | Faster than the better one |
| --- | --- | ---: | ---: | ---: | ---: |
| int | 1 billion | **5.37** | 6.95 | 6.92 | **1.3×** |
| int64_t | 1 billion | **11.03** | 14.06 | 14.10 | **1.3×** |
| double | 1 billion | **11.35** | 13.58 | 13.08 | **1.2×** |
| 32-bit keys + rows | 1 billion | **11.04** | 14.04 | 14.09 | **1.3×** |
| 64-bit keys + rows | 1 billion | **22.29** | 38.12 | 29.65 | **1.3×** |
<!-- end -->

This race ran on another server of the same type, so its times can only roughly be compared with those for 8 threads.

Intel's sort was ahead in 8 of 120 comparisons with one thread, by [less than 10%](benchmarks/avx512.md#six-kinds-of-data). Google's sort is often faster on data with only a few different values. [More about the limits](benchmarks/README.md#limits)

### AVX2 compared with AVX-512

AVX-512 is Intel's newer and more advanced set of instructions, which handles twice as many values at once as AVX2. With it and 8 threads, ThunderSort sorted 1 billion random values **1.5 to 1.6 times as fast** as on an older Amazon server with AVX2. The processor and memory of the newer server are faster too, so not all of this comes from AVX-512. With only one thread the gain is smaller, and 64-bit keys with row numbers even take longer. [All numbers of this comparison](benchmarks/avx512.md#compared-with-avx2)

📊 **All results with charts and tables: [AVX-512 benchmarks](benchmarks/avx512.md) · [AVX2 benchmarks](benchmarks/README.md)**

[↑ Contents](#contents)

## Get started

You need GCC or Clang on Linux or macOS, and an Intel or AMD processor with at least AVX2. [Does yours have it?](#which-processors-does-it-work-on) If it also has the newer AVX-512, you can turn on [the version for AVX-512](docs/guide.md#avx-512).

**1. Download it**

```sh
git clone https://github.com/ameekkhan/thundersort.git
cd thundersort
```

**2. Save this as `example.c`**

```c
#include <stdio.h>
#include "thundersort.h"

int main(void) {
    int numbers[] = {5, -3, 9, 0};
    thundersort(numbers, 4);
    for (int i = 0; i < 4; i++) printf("%d ", numbers[i]);
    printf("\n");
    return 0;
}
```

**3. Compile and run it**

```sh
cc -O3 -Isrc example.c src/*.c -o example && ./example
```

It prints `-3 0 5 9`.

> [!TIP]
> **For your own project,** copy the folders `src` and `avx2` next to each other, and compile the three `.c` files in `src` with it.

### Which processors does it work on?

| Processor | Does it work? |
| --- | --- |
| Intel with AVX-512: most Xeon servers since 2017 | **Yes, with AVX2 and with AVX-512.** The version for AVX-512 is [an option](docs/guide.md#avx-512). It was tested and raced on a Xeon Platinum 8488C |
| Intel with AVX2: most since 2013 | **Yes.** All tests and races with AVX2 ran on these |
| AMD with AVX2: all Ryzen and EPYC. Those since Zen 4 also have AVX-512 | **It should.** They have the same instructions, but it was not tested there yet |
| Intel or AMD without AVX2: older ones, and some Pentium, Celeron and Atom models | **No, but it does no harm.** Every function returns -1 and leaves the array as it is |
| Others: Apple M1 and later, Raspberry Pi, all other ARM processors | **No.** It does not compile there |

This shows if yours has AVX2:

```sh
grep -m1 -ow avx2 /proc/cpuinfo      # Linux: prints avx2
sysctl -n hw.optional.avx2_0         # macOS: prints 1
```

**If it does not work on yours**, use `qsort` of the C library there. [This example](docs/guide.md#programs-for-every-processor) sorts with ThunderSort where it can, and with `qsort` everywhere else.

[↑ Contents](#contents)

## Functions

| Type | Function |
| --- | --- |
| `int`, `uint32_t`, `float` | `thundersort`, `thundersort_uint32`, `thundersort_float` |
| `int64_t`, `uint64_t`, `double` | `thundersort_int64`, `thundersort_uint64`, `thundersort_double` |
| The same 64-bit types with row numbers | `thundersort_int64_rows`, `thundersort_uint64_rows`, `thundersort_double_rows` |

Each one takes the array and the number of values, sorts in ascending order and returns 0. [In C++](docs/guide.md#programs-in-c), the number of values is not needed.

## How it works

ThunderSort first looks for order that is already there, because using it is much faster than sorting again:

```mermaid
flowchart LR
    classDef question fill:#fff3cd,stroke:#b8860b,color:#222
    A["Your array"] --> B(["Is there already<br>some order?"]):::question
    B -- "yes" --> C["Use it: reverse,<br>merge or repair"]
    B -- "no" --> D["Split and sort with<br>AVX2 or AVX-512"]
    C --> E["Sorted array"]
    D --> E
```

- **Ordered data** needs only one scan. A few ordered parts are merged, and values near their places are repaired.
- **Large arrays of 64-bit values** are split into up to 64 parts at once with AVX2, so they pass through the slow main memory less often.
- **64-bit numbers of which at most 32 bits differ** are squeezed, and sorted as 32-bit numbers.
- **Parts of at most 256 values** are sorted by networks, which compare whole vectors of values at once.

**[All steps with diagrams](docs/how-it-works.md)**

[↑ Contents](#contents)

## Learn more

| Page | What it has |
| --- | --- |
| **[Guide](docs/guide.md)** | Keys with row numbers, several threads, AVX-512, supported systems |
| **[How it works](docs/how-it-works.md)** | The steps with diagrams, and the ideas and papers behind them |
| **[AVX2 benchmarks](benchmarks/README.md)** | All results with one and with 8 threads, and how to repeat the races |
| **[AVX-512 benchmarks](benchmarks/avx512.md)** | The same for processors with AVX-512 |
| **[Tests](tests/README.md)** | What is tested, and how to run it |

[↑ Contents](#contents)

## From MergeSort++ to ThunderSort

In 2020 I wrote [MergeSort++](https://github.com/ameekkhan/ameeqsort), a small merge sort in Java. In December 2026 I opened it again and asked Claude Opus 5.6 <img alt="Claude icon" src="https://cdn.simpleicons.org/claude" height="16">&nbsp;:

*Can it be faster than the sorts that already exist?*

Claude answered in code. Idea by idea and race by race, the little merge sort became ThunderSort.

## Related work

ThunderSort is a new implementation that combines known ideas and refines some of them. It contains no code from other sorts. The most important sources are the vectorized quicksorts of Bramas, of Blacher, Giesen and Kühne, Google's [vqsort](https://github.com/google/highway), Intel's [x86-simd-sort](https://github.com/intel/x86-simd-sort) and [VxSort](https://bits.houmus.org/2020-01-30/this-goes-to-eleven-pt3), and the splits into many parts of [IPS4o and IPS2Ra](https://arxiv.org/abs/2009.13569). **[The full list with all papers](docs/how-it-works.md#related-work)**

## License

**You can use ThunderSort freely, but you have to give credit to its author.** It has the [MIT license](LICENSE):

- **You may** use, change and share the code, also in commercial products.
- **You have to** keep the copyright notice with the author's name and the text of the license in every copy. This also applies if you only use a large part of the code, change it or translate it into another programming language.

Please also name ThunderSort where people can see it, such as in the README of your project. You can copy this line:

```text
This project uses ThunderSort by Ameeq Hanzlah Sohail: https://github.com/ameekkhan/thundersort
```

[↑ Contents](#contents)
