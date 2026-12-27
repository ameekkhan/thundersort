# AVX2 benchmarks

ThunderSort against Google's [vqsort](https://github.com/google/highway) and Intel's [x86-simd-sort](https://github.com/intel/x86-simd-sort). All three use AVX2 on the same server, with an Intel Xeon E5-2686 v4. Every time is the average of 10 runs, and the fastest one is bold.

**The report for AVX-512 is on its own page: [AVX-512 benchmarks](avx512.md)**

## Contents

1. [How it was measured](#how-it-was-measured)
2. [Kinds of data](#kinds-of-data)
3. [Input sizes](#input-sizes)
4. [Summary](#summary)
5. [One thread](#one-thread), 1 to 100 million values
   - [Random values](#random-values)
   - [Six kinds of data](#six-kinds-of-data)
   - [Slightly unsorted data and special keys](#slightly-unsorted-data-and-special-keys)
   - [Small arrays](#small-arrays)
6. [8 threads](#8-threads), 1 to 100 million values
   - [Random values](#random-values-with-8-threads)
   - [Six kinds of data](#six-kinds-of-data-with-8-threads)
   - [Slightly unsorted data and special keys](#slightly-unsorted-data-and-special-keys-with-8-threads)
7. [1 billion values](#1-billion-values)
   - [One thread](#1-billion-values-with-one-thread)
   - [8 threads](#1-billion-values-with-8-threads)
8. [Memory](#memory)
9. [Limits](#limits)
10. [Run it yourself](#run-it-yourself)

## How it was measured

- On an `m4.4xlarge` of Amazon EC2: Intel Xeon E5-2686 v4 (AVX2, no AVX-512), 8 cores, 64 GB of memory. The system was Ubuntu 24.04 with GCC 14.2, and large pages of memory were on for all sorts.
- Each sort ran 10 times with every size, type and kind of data. The sorts took turns, and another one came first in each pass.
- All sorts got the same values, and only the sorting is timed. Every result was checked for order and with a checksum, and none was wrong.
- For fewer than 4 million values, that many were sorted in pieces of the given size.
- For 64-bit keys with row numbers, vqsort got the pairs as its type `K64V64`, and x86-simd-sort got two arrays for its function `keyvalue_qsort`. Both order the pairs only by their keys. ThunderSort also orders equal keys by their rows.
- For the race with 8 threads, x86-simd-sort was compiled with its option `XSS_USE_OPENMP`. [build.sh](scripts/build.sh) names the commits of the other sorts and the compiler options.
- The time of every run is in [runs.csv](data/avx2/runs.csv) and, for 1 billion values, in [billion-runs.csv](data/avx2/billion-runs.csv). The memory is in [memory.csv](data/avx2/memory.csv).

## Kinds of data

The six kinds of data are the same in both reports:

| Name | Values |
| --- | --- |
| Random | Uniform over all 32-bit integers |
| Bell curve | Sums of four uniform values |
| Skewed | Uniform values shifted right by 0 to 31 bits, so small ones are frequent |
| Clusters | 8 groups, each of them denser towards its smallest value |
| Nearly sorted | Ascending, with one value in 100 replaced by a random one |
| Sorted blocks | Ascending blocks of a million values, so completely sorted at one million values |

These are 32-bit integers. `int64_t` has such a number in the upper half and a hash of it in the lower half, and `double` is a thousandth of it. "Row numbers" have the number of the row in the lower half, as for a database index. For 64-bit keys, the keys are the values of `int64_t` in the same order as `uint64_t`, and each one has a row number of 64 bits.

These kinds are only for some of the types:

| Name | Types | Values |
| --- | --- | --- |
| Swapped neighbours | `int`, `int64_t`, `double` | Ascending. In each 100 values, two that are at most 31 places apart are swapped |
| Late values | `int`, `int64_t` | Ascending, for `int64_t` times in microseconds. One value in 20 comes up to 19 places too late |
| Database keys | `int64_t` | A country, a day and a status, each in its own field of the key. 28 bits differ |
| Map positions | `int64_t` | Three coordinates whose bits take turns (Morton codes). 21 bits differ |
| Whole numbers | `double` | Uniform from -50,000 to 50,000 |

## Input sizes

The input size in all tables is the number of values. This is the memory that the values themselves take, whatever the kind of data is:

<!-- table sizes -->
| Type | One value or pair | 1 million | 10 million | 100 million | 1 billion |
| --- | ---: | ---: | ---: | ---: | ---: |
| int | 4 bytes | 4 MB | 40 MB | 400 MB | 4 GB |
| int64_t | 8 bytes | 8 MB | 80 MB | 800 MB | 8 GB |
| double | 8 bytes | 8 MB | 80 MB | 800 MB | 8 GB |
| 32-bit keys + rows | 8 bytes | 8 MB | 80 MB | 800 MB | 8 GB |
| 64-bit keys + rows | 16 bytes | 16 MB | 160 MB | 1.6 GB | 16 GB |
<!-- end -->

The sorts work inside this array. What they need in addition is under [Memory](#memory).

## Summary

**One thread:** how many times as fast ThunderSort was as the better one of the two, for random values. It was first in every round from 1 million values on.

<!-- table leads -->
| Type | 1 million | 10 million | 100 million | 1 billion |
| --- | ---: | ---: | ---: | ---: |
| int | 1.6× | 1.6× | 1.5× | 1.4× |
| int64_t | 2.1× | 1.9× | 1.9× | 1.9× |
| double | 1.6× | 1.5× | 1.3× | 1.4× |
| 32-bit keys + rows | 2.1× | 1.9× | 2.1× | 2.1× |
| 64-bit keys + rows | 3.7× | 3.0× | 2.9× | 2.8× |
<!-- end -->

**8 threads:** how many times as fast it was as x86-simd-sort. It was faster in every round from 10 million values on.

<!-- table threads leads -->
| Type | 100 million | 1 billion |
| --- | ---: | ---: |
| int | 1.9× | 1.9× |
| int64_t | 1.9× | 2.0× |
| double | 1.6× | 1.7× |
| 32-bit keys + rows | 2.1× | 2.1× |
| 64-bit keys + rows | 1.8× | 1.5× |
<!-- end -->

**Memory:** at most 8.0 KB in addition to the array with one thread, and 2.1 MB with 8.

**Where others are faster:** on [small arrays](#small-arrays) of up to about 64 values, and with vqsort on some data with [only a few different values](#limits).

## One thread

### Random values

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/types-dark.svg">
  <img alt="Bar chart: seconds to sort 100 million random values of five types" src="charts/avx2/types-light.svg">
</picture>

Average seconds:

<!-- table random -->
| Type | Input size | ThunderSort | Google vqsort | Intel x86-simd-sort |
| --- | --- | ---: | ---: | ---: |
| int | 1 million | **0.0037** | 0.0060 | 0.0069 |
|  | 10 million | **0.0456** | 0.0708 | 0.0813 |
|  | 100 million | **0.569** | 0.845 | 0.973 |
| int64_t | 1 million | **0.0068** | 0.0142 | 0.0164 |
|  | 10 million | **0.0846** | 0.164 | 0.190 |
|  | 100 million | **1.03** | 1.93 | 2.22 |
| double | 1 million | **0.0077** | 0.0155 | 0.0124 |
|  | 10 million | **0.0945** | 0.177 | 0.145 |
|  | 100 million | **1.30** | 2.07 | 1.74 |
| 32-bit keys + rows | 1 million | **0.0068** | 0.0142 | 0.0165 |
|  | 10 million | **0.0844** | 0.164 | 0.190 |
|  | 100 million | **0.925** | 1.93 | 2.22 |
| 64-bit keys + rows | 1 million | **0.0089** | 0.0348 | 0.0331 |
|  | 10 million | **0.128** | 0.402 | 0.379 |
|  | 100 million | **1.50** | 4.65 | 4.28 |
<!-- end -->

### Six kinds of data

ThunderSort was first in all 90 comparisons and in all 900 rounds. The leads are largest for data that already has some order, and smallest for `double`. The six kinds are [described above](#kinds-of-data).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/leads-dark.svg">
  <img alt="Table with colors: how many times as fast ThunderSort was for five types, six kinds of data and three sizes" src="charts/avx2/leads-light.svg">
</picture>

Average seconds for each type:

**`int`**

<!-- table time values -->
| Input size | Kind of data | ThunderSort | Google | Intel |
| --- | --- | ---: | ---: | ---: |
| 1 million | Random | **0.0037** | 0.0060 | 0.0069 |
| 1 million | Bell curve | **0.0037** | 0.0059 | 0.0068 |
| 1 million | Skewed | **0.0032** | 0.0049 | 0.0056 |
| 1 million | Clusters | **0.0039** | 0.0059 | 0.0068 |
| 1 million | Nearly sorted | **0.0010** | 0.0060 | 0.0065 |
| 1 million | Sorted blocks | **0.0002** | 0.0056 | 0.0063 |
| 10 million | Random | **0.0456** | 0.0708 | 0.0813 |
| 10 million | Bell curve | **0.0460** | 0.0709 | 0.0810 |
| 10 million | Skewed | **0.0366** | 0.0546 | 0.0634 |
| 10 million | Clusters | **0.0465** | 0.0708 | 0.0814 |
| 10 million | Nearly sorted | **0.0237** | 0.0728 | 0.0791 |
| 10 million | Sorted blocks | **0.0515** | 0.0745 | 0.0861 |
| 100 million | Random | **0.569** | 0.845 | 0.973 |
| 100 million | Bell curve | **0.571** | 0.842 | 0.968 |
| 100 million | Skewed | **0.438** | 0.620 | 0.717 |
| 100 million | Clusters | **0.601** | 0.846 | 0.971 |
| 100 million | Nearly sorted | **0.292** | 0.912 | 0.970 |
| 100 million | Sorted blocks | **0.630** | 0.925 | 1.23 |
<!-- end -->

**`int64_t`**

<!-- table time int64 -->
| Input size | Kind of data | ThunderSort | Google | Intel |
| --- | --- | ---: | ---: | ---: |
| 1 million | Random | **0.0068** | 0.0142 | 0.0164 |
| 1 million | Bell curve | **0.0074** | 0.0142 | 0.0164 |
| 1 million | Skewed | **0.0073** | 0.0115 | 0.0132 |
| 1 million | Clusters | **0.0092** | 0.0141 | 0.0164 |
| 1 million | Nearly sorted | **0.0026** | 0.0139 | 0.0165 |
| 1 million | Sorted blocks | **0.0008** | 0.0133 | 0.0164 |
| 10 million | Random | **0.0846** | 0.164 | 0.190 |
| 10 million | Bell curve | **0.0951** | 0.164 | 0.190 |
| 10 million | Skewed | **0.0821** | 0.124 | 0.142 |
| 10 million | Clusters | **0.110** | 0.164 | 0.190 |
| 10 million | Nearly sorted | **0.0461** | 0.164 | 0.193 |
| 10 million | Sorted blocks | **0.121** | 0.167 | 0.207 |
| 100 million | Random | **1.03** | 1.93 | 2.22 |
| 100 million | Bell curve | **1.24** | 1.93 | 2.21 |
| 100 million | Skewed | **1.05** | 1.38 | 1.57 |
| 100 million | Clusters | **1.26** | 1.93 | 2.22 |
| 100 million | Nearly sorted | **0.521** | 2.01 | 2.28 |
| 100 million | Sorted blocks | **1.53** | 2.08 | 2.72 |
<!-- end -->

**`double`**

<!-- table time double -->
| Input size | Kind of data | ThunderSort | Google | Intel |
| --- | --- | ---: | ---: | ---: |
| 1 million | Random | **0.0077** | 0.0155 | 0.0124 |
| 1 million | Bell curve | **0.0077** | 0.0154 | 0.0124 |
| 1 million | Skewed | **0.0075** | 0.0125 | 0.0100 |
| 1 million | Clusters | **0.0090** | 0.0153 | 0.0123 |
| 1 million | Nearly sorted | **0.0035** | 0.0150 | 0.0125 |
| 1 million | Sorted blocks | **0.0015** | 0.0143 | 0.0122 |
| 10 million | Random | **0.0945** | 0.177 | 0.145 |
| 10 million | Bell curve | **0.0972** | 0.177 | 0.144 |
| 10 million | Skewed | **0.0886** | 0.135 | 0.109 |
| 10 million | Clusters | **0.109** | 0.178 | 0.144 |
| 10 million | Nearly sorted | **0.0614** | 0.177 | 0.148 |
| 10 million | Sorted blocks | **0.129** | 0.179 | 0.159 |
| 100 million | Random | **1.30** | 2.07 | 1.74 |
| 100 million | Bell curve | **1.32** | 2.06 | 1.73 |
| 100 million | Skewed | **1.05** | 1.50 | 1.27 |
| 100 million | Clusters | **1.34** | 2.07 | 1.75 |
| 100 million | Nearly sorted | **0.708** | 2.16 | 1.82 |
| 100 million | Sorted blocks | **1.67** | 2.20 | 2.20 |
<!-- end -->

**32-bit keys with row numbers**

<!-- table time rows -->
| Input size | Kind of data | ThunderSort | Google | Intel |
| --- | --- | ---: | ---: | ---: |
| 1 million | Random | **0.0068** | 0.0142 | 0.0165 |
| 1 million | Bell curve | **0.0075** | 0.0142 | 0.0164 |
| 1 million | Skewed | **0.0083** | 0.0142 | 0.0164 |
| 1 million | Clusters | **0.0092** | 0.0142 | 0.0163 |
| 1 million | Nearly sorted | **0.0025** | 0.0139 | 0.0166 |
| 1 million | Sorted blocks | **0.0007** | 0.0133 | 0.0164 |
| 10 million | Random | **0.0844** | 0.164 | 0.190 |
| 10 million | Bell curve | **0.0943** | 0.164 | 0.190 |
| 10 million | Skewed | **0.0905** | 0.164 | 0.189 |
| 10 million | Clusters | **0.106** | 0.164 | 0.190 |
| 10 million | Nearly sorted | **0.0456** | 0.164 | 0.192 |
| 10 million | Sorted blocks | **0.121** | 0.167 | 0.207 |
| 100 million | Random | **0.925** | 1.93 | 2.22 |
| 100 million | Bell curve | **1.13** | 1.93 | 2.21 |
| 100 million | Skewed | **1.16** | 1.94 | 2.21 |
| 100 million | Clusters | **1.18** | 1.93 | 2.23 |
| 100 million | Nearly sorted | **0.520** | 2.00 | 2.28 |
| 100 million | Sorted blocks | **1.43** | 2.05 | 2.73 |
<!-- end -->

**64-bit keys with row numbers**

<!-- table time rows64 -->
| Input size | Kind of data | ThunderSort | Google | Intel |
| --- | --- | ---: | ---: | ---: |
| 1 million | Random | **0.0089** | 0.0348 | 0.0331 |
| 1 million | Bell curve | **0.0118** | 0.0347 | 0.0333 |
| 1 million | Skewed | **0.0160** | 0.0275 | 0.0260 |
| 1 million | Clusters | **0.0143** | 0.0347 | 0.0331 |
| 1 million | Nearly sorted | **0.0097** | 0.0325 | 0.0322 |
| 1 million | Sorted blocks | **0.0021** | 0.0314 | 0.0318 |
| 10 million | Random | **0.128** | 0.402 | 0.379 |
| 10 million | Bell curve | **0.145** | 0.403 | 0.373 |
| 10 million | Skewed | **0.183** | 0.299 | 0.273 |
| 10 million | Clusters | **0.170** | 0.401 | 0.374 |
| 10 million | Nearly sorted | **0.149** | 0.390 | 0.370 |
| 10 million | Sorted blocks | **0.188** | 0.391 | 0.397 |
| 100 million | Random | **1.50** | 4.65 | 4.28 |
| 100 million | Bell curve | **1.78** | 4.65 | 4.27 |
| 100 million | Skewed | **2.05** | 3.24 | 2.89 |
| 100 million | Clusters | **2.08** | 4.64 | 4.26 |
| 100 million | Nearly sorted | **1.60** | 4.60 | 4.28 |
| 100 million | Sorted blocks | **2.20** | 4.74 | 5.12 |
<!-- end -->

### Slightly unsorted data and special keys

ThunderSort **repairs** data in which some values are only a few places away from where they belong. It **squeezes** 64-bit numbers of which at most 32 bits differ, and sorts them as 32-bit numbers. [How it works](../docs/how-it-works.md) explains both.

How many times as fast ThunderSort was as the better one of the two:

<!-- table more -->
| Kind of data | Type | 1 million | 10 million | 100 million |
| --- | --- | ---: | ---: | ---: |
| Swapped neighbours | int | 5.7× | 6.3× | 8.1× |
|  | int64_t | 9.9× | 11.2× | 14.3× |
|  | double | 4.8× | 4.9× | 5.8× |
| Late values | int | 3.0× | 3.7× | 4.6× |
|  | int64_t | 6.2× | 7.5× | 9.2× |
| Database keys | int64_t | 2.3× | 2.3× | 2.2× |
| Map positions | int64_t | 2.3× | 2.3× | 2.2× |
| Whole numbers | double | 1.8× | 1.3× | 1.3× |
<!-- end -->

Average seconds:

<!-- table more time -->
| Kind of data | Type | Input size | ThunderSort | Google | Intel |
| --- | --- | --- | ---: | ---: | ---: |
| Swapped neighbours | int | 1 million | **0.0010** | 0.0058 | 0.0064 |
|  | int | 10 million | **0.0112** | 0.0708 | 0.0766 |
|  | int | 100 million | **0.110** | 0.888 | 0.954 |
|  | int64_t | 1 million | **0.0014** | 0.0135 | 0.0165 |
|  | int64_t | 10 million | **0.0140** | 0.157 | 0.192 |
|  | int64_t | 100 million | **0.137** | 1.95 | 2.32 |
|  | double | 1 million | **0.0026** | 0.0144 | 0.0123 |
|  | double | 10 million | **0.0299** | 0.172 | 0.147 |
|  | double | 100 million | **0.324** | 2.12 | 1.87 |
| Late values | int | 1 million | **0.0019** | 0.0058 | 0.0064 |
|  | int | 10 million | **0.0194** | 0.0719 | 0.0779 |
|  | int | 100 million | **0.194** | 0.890 | 0.958 |
|  | int64_t | 1 million | **0.0022** | 0.0136 | 0.0165 |
|  | int64_t | 10 million | **0.0215** | 0.160 | 0.192 |
|  | int64_t | 100 million | **0.217** | 1.99 | 2.33 |
| Database keys | int64_t | 1 million | **0.0061** | 0.0142 | 0.0164 |
|  | int64_t | 10 million | **0.0713** | 0.164 | 0.191 |
|  | int64_t | 100 million | **0.870** | 1.92 | 2.19 |
| Map positions | int64_t | 1 million | **0.0062** | 0.0142 | 0.0164 |
|  | int64_t | 10 million | **0.0714** | 0.164 | 0.189 |
|  | int64_t | 100 million | **0.880** | 1.93 | 2.08 |
| Whole numbers | double | 1 million | **0.0069** | 0.0155 | 0.0125 |
|  | double | 10 million | **0.0780** | 0.126 | 0.103 |
|  | double | 100 million | **0.798** | 1.23 | 1.06 |
<!-- end -->

### Small arrays

At least one of the other two is faster up to 128 values for `int`, 64 for `double`, 32 for `int64_t` and 16 for 64-bit keys with row numbers. From 256 values on, ThunderSort was first for all types.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/growth-dark.svg">
  <img alt="Line charts: nanoseconds for each random value, from 16 to 1 billion values" src="charts/avx2/growth-light.svg">
</picture>

Average nanoseconds for each value:

**`int`**

<!-- table small values -->
| Input size | ThunderSort | Google | Intel |
| ---: | ---: | ---: | ---: |
| 16 | 2.2 | 2.5 | **1.7** |
| 32 | 1.7 | 1.6 | **1.2** |
| 64 | 1.3 | 1.4 | **1.1** |
| 128 | 1.1 | **1.0** | 1.1 |
| 256 | **1.2** | 2.7 | 1.7 |
| 1,000 | **2.0** | 3.5 | 3.7 |
| 10,000 | **2.5** | 4.3 | 4.7 |
| 100,000 | **3.1** | 5.0 | 5.7 |
<!-- end -->

**`int64_t`**

<!-- table small int64 -->
| Input size | ThunderSort | Google | Intel |
| ---: | ---: | ---: | ---: |
| 16 | 8.4 | 3.6 | **3.2** |
| 32 | 3.7 | 3.0 | **2.7** |
| 64 | **2.5** | 2.9 | 2.8 |
| 128 | **2.3** | 6.1 | 6.4 |
| 256 | **2.4** | 7.4 | 8.0 |
| 1,000 | **4.4** | 8.6 | 9.6 |
| 10,000 | **4.8** | 10.2 | 11.7 |
| 100,000 | **5.9** | 12.1 | 13.9 |
<!-- end -->

**`double`**

<!-- table small double -->
| Input size | ThunderSort | Google | Intel |
| ---: | ---: | ---: | ---: |
| 16 | 2.7 | 5.3 | **2.5** |
| 32 | 2.4 | 3.9 | **2.1** |
| 64 | 2.2 | 3.5 | **1.8** |
| 128 | **2.8** | 7.0 | 4.5 |
| 256 | **4.0** | 8.1 | 6.0 |
| 1,000 | **5.2** | 9.4 | 7.2 |
| 10,000 | **5.7** | 11.2 | 8.7 |
| 100,000 | **6.3** | 13.1 | 10.4 |
<!-- end -->

**64-bit keys with row numbers**

<!-- table small rows64 -->
| Input size | ThunderSort | Google | Intel |
| ---: | ---: | ---: | ---: |
| 16 | 6.7 | 7.2 | **6.3** |
| 32 | **4.6** | 7.2 | 7.8 |
| 64 | **3.6** | 14.4 | 10.0 |
| 128 | **3.5** | 17.5 | 13.3 |
| 256 | **5.0** | 19.4 | 21.1 |
| 1,000 | **6.8** | 21.3 | 23.5 |
| 10,000 | **7.4** | 25.4 | 26.1 |
| 100,000 | **9.3** | 30.0 | 29.7 |
<!-- end -->

[↑ Contents](#contents)

## 8 threads

ThunderSort and x86-simd-sort both got 8 threads, one for each core. vqsort is not here, because it sorts an array with one thread only.

### Random values with 8 threads

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/threads-types-dark.svg">
  <img alt="Bar chart: seconds to sort 100 million random values of five types with 8 threads" src="charts/avx2/threads-types-light.svg">
</picture>

Average seconds:

<!-- table threads types -->
| Type | Input size | ThunderSort | Intel | ThunderSort, 1 thread | Compared with Intel |
| --- | --- | ---: | ---: | ---: | ---: |
| int | 100 million | **0.108** | 0.202 | 0.570 | 1.9× |
| int64_t | 100 million | **0.226** | 0.436 | 1.03 | 1.9× |
| double | 100 million | **0.234** | 0.380 | 1.30 | 1.6× |
| 32-bit keys + rows | 100 million | **0.212** | 0.436 | 0.933 | 2.1× |
| 64-bit keys + rows | 100 million | **0.458** | 0.806 | 1.51 | 1.8× |
<!-- end -->

8 threads are not 8 times as fast as one, because all cores share the bandwidth of the memory, and the processor lowers its clock speed when all of them are busy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/threads-speed-dark.svg">
  <img alt="Line chart: million integers sorted in each second with 8 threads, for 1 million to 1 billion values" src="charts/avx2/threads-speed-light.svg">
</picture>

### Six kinds of data with 8 threads

From 10 million values on, ThunderSort was faster in every round. At 1 million, the lead is small, with 51 of 60 rounds: ThunderSort starts new threads for each sort, while OpenMP keeps its threads ready.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/threads-kinds-dark.svg">
  <img alt="Bar chart: seconds to sort 100 million integers of six kinds of data with 8 threads" src="charts/avx2/threads-kinds-light.svg">
</picture>

Average seconds for `int`:

<!-- table threads kinds -->
| Input size | Kind of data | ThunderSort | Intel | ThunderSort, 1 thread | Compared with Intel |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 million | Random | **0.0022** | 0.0027 | 0.0037 | 1.2× |
| 1 million | Bell curve | **0.0023** | 0.0025 | 0.0037 | 1.1× |
| 1 million | Skewed | **0.0022** | 0.0024 | 0.0032 | 1.1× |
| 1 million | Clusters | **0.0022** | 0.0028 | 0.0039 | 1.3× |
| 1 million | Nearly sorted | 0.0018 | 0.0026 | **0.0010** | 1.5× |
| 1 million | Sorted blocks | **0.0002** | 0.0026 | **0.0002** | 13.0× |
| 10 million | Random | **0.0118** | 0.0179 | 0.0461 | 1.5× |
| 10 million | Bell curve | **0.0122** | 0.0184 | 0.0462 | 1.5× |
| 10 million | Skewed | **0.0111** | 0.0161 | 0.0368 | 1.5× |
| 10 million | Clusters | **0.0119** | 0.0180 | 0.0469 | 1.5× |
| 10 million | Nearly sorted | **0.0091** | 0.0182 | 0.0248 | 2.0× |
| 10 million | Sorted blocks | **0.0155** | 0.0190 | 0.0522 | 1.2× |
| 100 million | Random | **0.108** | 0.202 | 0.570 | 1.9× |
| 100 million | Bell curve | **0.108** | 0.206 | 0.570 | 1.9× |
| 100 million | Skewed | **0.0910** | 0.177 | 0.434 | 1.9× |
| 100 million | Clusters | **0.110** | 0.205 | 0.597 | 1.9× |
| 100 million | Nearly sorted | **0.0891** | 0.215 | 0.291 | 2.4× |
| 100 million | Sorted blocks | **0.144** | 0.394 | 0.634 | 2.7× |
<!-- end -->

### Slightly unsorted data and special keys with 8 threads

All threads repair slightly unsorted data [together](../docs/how-it-works.md#several-threads). For 100 million such values, they were 8 to 22 times as fast as x86-simd-sort.

How many times as fast ThunderSort was as x86-simd-sort:

<!-- table threads more -->
| Kind of data | Type | 1 million | 10 million | 100 million |
| --- | --- | ---: | ---: | ---: |
| Swapped neighbours | int | 2.9× | 6.6× | 13.5× |
|  | int64_t | 5.4× | 12.6× | 22.3× |
|  | double | 3.4× | 8.0× | 12.9× |
| Late values | int | 2.0× | 4.7× | 7.8× |
|  | int64_t | 3.9× | 8.9× | 15.5× |
| Database keys | int64_t | 1.6× | 1.9× | 2.1× |
| Map positions | int64_t | 1.6× | 1.9× | 2.1× |
| Whole numbers | double | 1.4× | 1.3× | 1.5× |
<!-- end -->

Average seconds:

<!-- table threads more time -->
| Kind of data | Type | Input size | ThunderSort | Intel | ThunderSort, 1 thread |
| --- | --- | --- | ---: | ---: | ---: |
| Swapped neighbours | int | 1 million | **0.0009** | 0.0027 | 0.0010 |
|  | int | 10 million | **0.0027** | 0.0182 | 0.0109 |
|  | int | 100 million | **0.0165** | 0.223 | 0.110 |
|  | int64_t | 1 million | **0.0010** | 0.0055 | 0.0014 |
|  | int64_t | 10 million | **0.0034** | 0.0429 | 0.0137 |
|  | int64_t | 100 million | **0.0218** | 0.486 | 0.138 |
|  | double | 1 million | **0.0013** | 0.0045 | 0.0027 |
|  | double | 10 million | **0.0045** | 0.0361 | 0.0306 |
|  | double | 100 million | **0.0328** | 0.423 | 0.323 |
| Late values | int | 1 million | **0.0012** | 0.0025 | 0.0019 |
|  | int | 10 million | **0.0039** | 0.0183 | 0.0193 |
|  | int | 100 million | **0.0285** | 0.222 | 0.195 |
|  | int64_t | 1 million | **0.0014** | 0.0054 | 0.0022 |
|  | int64_t | 10 million | **0.0047** | 0.0423 | 0.0215 |
|  | int64_t | 100 million | **0.0311** | 0.482 | 0.217 |
| Database keys | int64_t | 1 million | **0.0034** | 0.0054 | 0.0062 |
|  | int64_t | 10 million | **0.0201** | 0.0380 | 0.0724 |
|  | int64_t | 100 million | **0.208** | 0.440 | 0.886 |
| Map positions | int64_t | 1 million | **0.0034** | 0.0055 | 0.0063 |
|  | int64_t | 10 million | **0.0205** | 0.0398 | 0.0724 |
|  | int64_t | 100 million | **0.200** | 0.426 | 0.897 |
| Whole numbers | double | 1 million | **0.0034** | 0.0046 | 0.0071 |
|  | double | 10 million | **0.0205** | 0.0275 | 0.0790 |
|  | double | 100 million | **0.189** | 0.293 | 0.790 |
<!-- end -->

[↑ Contents](#contents)

## 1 billion values

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-overview-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion integers with ThunderSort, Google vqsort and Intel x86-simd-sort, for 8 threads and for one thread" src="charts/avx2/billion-overview-light.svg">
</picture>

### 1 billion values with one thread

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-race-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion random integers" src="charts/avx2/billion-race-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-types-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion random values of five types" src="charts/avx2/billion-types-light.svg">
</picture>

Average seconds for random values:

<!-- table billion types -->
| Type | Input size | ThunderSort | Google | Intel | Lead |
| --- | --- | ---: | ---: | ---: | ---: |
| int | 1 billion | **6.93** | 9.85 | 11.29 | 1.4× |
| int64_t | 1 billion | **12.02** | 22.25 | 25.31 | 1.9× |
| double | 1 billion | **14.71** | 23.56 | 20.41 | 1.4× |
| 32-bit keys + rows | 1 billion | **10.71** | 22.24 | 25.44 | 2.1× |
| 64-bit keys + rows | 1 billion | **17.28** | 53.07 | 48.10 | 2.8× |
<!-- end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-kinds-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion integers of six kinds of data" src="charts/avx2/billion-kinds-light.svg">
</picture>

Average seconds for `int`:

<!-- table billion kinds -->
| Kind of data | Input size | ThunderSort | Google | Intel | Lead |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | 1 billion | **6.93** | 9.85 | 11.29 | 1.4× |
| Bell curve | 1 billion | **6.98** | 9.87 | 11.31 | 1.4× |
| Skewed | 1 billion | **5.10** | 6.85 | 7.93 | 1.3× |
| Clusters | 1 billion | **7.11** | 9.88 | 11.23 | 1.4× |
| Nearly sorted | 1 billion | **3.06** | 10.81 | 11.75 | 3.5× |
| Sorted blocks | 1 billion | **8.03** | 11.05 | 14.19 | 1.4× |
<!-- end -->

ThunderSort was first in all 100 rounds, and its slowest run was always faster than the fastest run of the other two:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-runs-dark.svg">
  <img alt="Dot plots: the seconds of all runs" src="charts/avx2/billion-runs-light.svg">
</picture>

### 1 billion values with 8 threads

ThunderSort was faster than x86-simd-sort in all 50 rounds.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-threads-race-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion random integers with 8 threads" src="charts/avx2/billion-threads-race-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/billion-threads-types-dark.svg">
  <img alt="Bar chart: seconds to sort 1 billion random values of five types with 8 threads" src="charts/avx2/billion-threads-types-light.svg">
</picture>

Average seconds for random values:

<!-- table billion threads -->
| Type | Input size | ThunderSort | Intel | ThunderSort, 1 thread | Compared with Intel |
| --- | --- | ---: | ---: | ---: | ---: |
| int | 1 billion | **1.21** | 2.27 | 6.92 | 1.9× |
| int64_t | 1 billion | **2.46** | 4.84 | 11.92 | 2.0× |
| double | 1 billion | **2.56** | 4.25 | 14.63 | 1.7× |
| 32-bit keys + rows | 1 billion | **2.33** | 4.80 | 10.71 | 2.1× |
| 64-bit keys + rows | 1 billion | **5.83** | 8.89 | 17.27 | 1.5× |
<!-- end -->

[↑ Contents](#contents)

## Memory

With one thread, ThunderSort allocates nothing, and its stack needs at most 5.1 KB below a million values and 8.0 KB from there on. x86-simd-sort mostly needs less, and vqsort about as much. With several threads, ThunderSort allocates 0.3 MB for each of them, or 2.1 MB for 8, whatever the size of the array is.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/avx2/memory-dark.svg">
  <img alt="Line charts: additional memory in KB, from 1,000 to 100 million values" src="charts/avx2/memory-light.svg">
</picture>

The most that any of 8 kinds of data needed with one thread, in KB:

<!-- table memory -->
| Type | Input size | ThunderSort | Google | Intel |
| --- | --- | ---: | ---: | ---: |
| int | 1,000 to 999,999 | 3.2 | 4.4 | 2.0 |
|  | 1 million to 1 billion | 7.2 | 8.2 | 4.7 |
| int64_t | 1,000 to 999,999 | 4.1 | 5.1 | 2.4 |
|  | 1 million to 1 billion | 8.0 | 9.2 | 5.5 |
| double | 1,000 to 999,999 | 4.2 | 4.9 | 2.0 |
|  | 1 million to 100 million | 7.7 | 7.5 | 4.9 |
| 32-bit keys + rows | 1,000 to 999,999 | 4.1 | 5.4 | 2.4 |
|  | 1 million to 100 million | 7.9 | 7.8 | 4.9 |
| 64-bit keys + rows | 1,000 to 999,999 | 5.1 | 3.9 | 5.8 |
|  | 1 million to 100 million | 8.0 | 5.4 | 7.7 |
<!-- end -->

By size and kind of data, in KB:

<!-- table memory of all -->
| Type | Input size | ThunderSort: no order | Nearly sorted | Ordered blocks | Google | Intel |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| int | 1,000 | 0.7 | 3.1 | 3.2 | 1.7 | 0.3 |
|  | 10,000 | 1.0 | 3.1 | 3.2 | 2.2 | 0.9 |
|  | 100,000 | 1.2 | 3.1 | 3.2 | 3.7 | 1.6 |
|  | 999,999 | 1.7 | 3.1 | 3.2 | 4.4 | 2.0 |
|  | 1 million | 1.6 | 7.1 | 7.2 | 4.3 | 2.0 |
|  | 10 million | 2.1 | 7.1 | 7.2 | 5.9 | 2.5 |
|  | 100 million | 2.5 | 7.1 | 7.2 | 7.1 | 4.0 |
|  | 1 billion | 3.0 | 7.1 | 7.2 | 8.2 | 4.7 |
| int64_t | 1,000 | 2.9 | 3.1 | 3.4 | 1.9 | 0.7 |
|  | 10,000 | 3.2 | 3.1 | 3.4 | 3.4 | 1.2 |
|  | 100,000 | 3.7 | 3.2 | 3.4 | 4.4 | 2.0 |
|  | 999,999 | 4.1 | 3.6 | 3.4 | 5.1 | 2.4 |
|  | 1 million | 7.7 | 7.1 | 7.3 | 5.0 | 3.0 |
|  | 10 million | 7.7 | 7.1 | 7.9 | 6.4 | 3.3 |
|  | 100 million | 7.9 | 7.1 | 7.9 | 7.8 | 4.9 |
|  | 1 billion | 7.9 | 8.0 | 7.9 | 9.2 | 5.5 |
| double | 1,000 | 3.0 | 3.2 | 3.4 | 1.6 | 0.3 |
|  | 10,000 | 3.2 | 3.2 | 3.4 | 2.7 | 0.6 |
|  | 100,000 | 3.6 | 3.3 | 3.4 | 3.8 | 1.5 |
|  | 999,999 | 4.2 | 3.6 | 3.4 | 4.9 | 2.0 |
|  | 1 million | 4.2 | 7.2 | 7.4 | 5.0 | 2.6 |
|  | 10 million | 4.7 | 7.2 | 7.4 | 6.3 | 3.0 |
|  | 100 million | 7.7 | 7.2 | 7.4 | 7.5 | 4.9 |
| 32-bit keys + rows | 1,000 | 2.9 | 3.1 | 3.4 | 1.7 | 0.7 |
|  | 10,000 | 3.1 | 3.1 | 3.4 | 2.8 | 1.2 |
|  | 100,000 | 3.6 | 3.2 | 3.4 | 4.4 | 2.0 |
|  | 999,999 | 4.1 | 3.6 | 3.4 | 5.4 | 2.4 |
|  | 1 million | 7.7 | 7.1 | 7.3 | 5.4 | 3.0 |
|  | 10 million | 7.7 | 7.1 | 7.9 | 6.5 | 3.3 |
|  | 100 million | 7.9 | 7.1 | 7.9 | 7.8 | 4.9 |
| 64-bit keys + rows | 1,000 | 4.3 | 3.9 | 4.2 | 1.2 | 3.7 |
|  | 10,000 | 4.5 | 3.7 | 4.2 | 2.2 | 4.2 |
|  | 100,000 | 4.9 | 4.2 | 4.6 | 3.3 | 5.1 |
|  | 999,999 | 5.1 | 4.3 | 4.6 | 3.9 | 5.8 |
|  | 1 million | 8.0 | 7.1 | 8.0 | 3.9 | 5.8 |
|  | 10 million | 8.0 | 7.1 | 8.0 | 4.9 | 6.3 |
|  | 100 million | 8.0 | 7.1 | 8.0 | 5.4 | 7.7 |
<!-- end -->

[↑ Contents](#contents)

## Limits

- This is one server, and its machine is shared with other customers. Differences of a few percent are not reliable, and other computers can give other results.
- vqsort was built with GCC. Its authors recommend Clang, with which it may be faster.
- Data with only a few different values is not in this report, and vqsort is often faster there. In an older comparison on another computer, with five different values, it was 1.9 to 2.1 times as fast for arrays of 1,000 numbers. From 10,000 on, both were about equal or ThunderSort was ahead, except for `int` at 10,000, with 10% more time. For 1,000 or more 64-bit keys with row numbers, vqsort was 2.2 to 2.8 times as fast with five different keys, and 4 to 5.4 times with two. It leaves the row numbers of equal keys in any order, and ThunderSort sorts them.
- `float`, `uint32_t` and `uint64_t`, and row numbers with keys of `int64_t` or `double`, were tested for correctness, but not timed.

[↑ Contents](#contents)

## Run it yourself

You need Linux, git, GCC and a processor with AVX2. Run all commands from the main folder of the repository.

**1. Build.** This downloads the other sorts, which are not included here, and takes a few minutes:

```sh
sh benchmarks/scripts/build.sh /tmp/thunder avx2
```

**2. Compare once.** The number is how many values to sort. The types are `values` for `int`, `int64`, `double`, `rows` for 32-bit keys with row numbers and `rows64` for 64-bit keys with row numbers:

```sh
/tmp/thunder/compare values 100000000
/tmp/thunder/measure_memory values 100000000
```

**3. Race.** This has ten passes over all types and kinds of data, with one thread, and writes every run to a file. With another number instead of the 1, ThunderSort and x86-simd-sort get so many threads. The last size takes about an hour:

```sh
for size in 1000000 10000000 100000000; do
    sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 1 $size 10 "values int64 double rows rows64"
done
```

The data that only some types have needs its own commands. For 8 threads, write 8 instead of the 1:

```sh
for size in 1000000 10000000 100000000; do
    sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 1 $size 10 values "swapped-neighbours late-values"
    sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 1 $size 10 int64 "database-keys map-positions swapped-neighbours late-values"
    sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 1 $size 10 double "whole-numbers swapped-neighbours"
done
```

**4. Race with 1 billion values.** This needs 17 GB of free memory, or 9 GB without `rows64`, and more than an hour:

```sh
sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 1 1000000000 10 values
sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 1 1000000000 10 "int64 double rows rows64" full-range
```

**5. Race with 8 threads:**

```sh
for size in 1000000 10000000 100000000; do
    sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 8 $size 10 values
done
sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 8 100000000 10 "int64 double rows rows64" full-range
sh benchmarks/scripts/race.sh /tmp/thunder /tmp/thunder/runs.csv 8 1000000000 10 "values int64 double rows rows64" full-range
```

**6. Draw the charts** into the folder of the file. This needs Python 3:

```sh
python3 benchmarks/scripts/charts.py /tmp/thunder
```

The program `compare_std.cpp` compares ThunderSort with `std::sort` and `qsort`, and needs no download:

```sh
cc -O3 -march=native -c src/thundersort.c -o /tmp/thundersort.o
c++ -O3 -march=native -std=c++17 -Isrc benchmarks/programs/compare_std.cpp /tmp/thundersort.o -o /tmp/compare_std && /tmp/compare_std 100000000
```

[↑ Contents](#contents)
