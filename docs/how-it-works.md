# How ThunderSort works

ThunderSort first looks for order that is already there, because using it is much faster than sorting again:

```mermaid
flowchart TD
    classDef question fill:#fff3cd,stroke:#b8860b,color:#222
    A["Array of numbers"] --> B(["Does a sample show<br>any order?"]):::question
    B -- "no" --> V["Split and sort<br>with AVX2"]
    B -- "yes" --> C(["Completely ordered<br>or reversed?"]):::question
    C -- "yes" --> D["Done after one scan,<br>reversed if necessary"]
    C -- "no" --> E(["Only a few<br>ordered runs?"]):::question
    E -- "yes" --> F["Merge the runs<br>in place"]
    E -- "no" --> I(["Numbers, all near<br>their places?"]):::question
    I -- "yes" --> R["Repair them<br>by insertion"]
    I -- "no" --> G(["Only a few values<br>out of place?"]):::question
    G -- "yes" --> H["Take them out, sort them<br>and merge them back"]
    G -- "no" --> V
    D --> Z["Sorted array"]
    F --> Z
    R --> Z
    H --> Z
    V --> Z
```

1. **Ordered or reversed** input takes one scan. Mostly descending input is reversed first.
2. **A few ordered runs** are merged: up to 8 runs of 64-bit values, or 4 of 32-bit values or pairs. For more, sorting without regard to the order is about as fast.
3. **Numbers near their places** are repaired: each one that is too far back moves forward past the larger ones before it. This stops as soon as one has to move 64 places or more, or if the numbers move by more than one place on average. It is typical for events that arrive a little late. Keys with row numbers do not have this step.
4. **A few misplaced values** are taken out, sorted and merged back.
5. **Anything else** is sorted with AVX2 instructions, as shown below. Small arrays skip most of the checks, which would take longer than they save.

Unsigned and floating-point numbers are sorted as signed integers with the same order. Arrays of more than 4,096 of them are checked for order first, so sorted ones need no conversion.

## Data without order

This is a quicksort whose steps work on whole vectors. It repeats these steps until all parts are small:

```mermaid
flowchart TD
    classDef question fill:#fff3cd,stroke:#b8860b,color:#222
    P["Part of the array"] --> Q(["At most 256 values?"]):::question
    Q -- "yes" --> N["Sort it with networks,<br>64-bit values by 32-bit tags"]
    Q -- "no" --> W(["512 or more 64-bit values<br>less than 2^32 apart?"]):::question
    W -- "yes" --> C["Sort them as<br>32-bit values"]
    W -- "no" --> M(["Large part of<br>a 64-bit type?"]):::question
    M -- "yes" --> S["Split it into up to<br>64 parts at once"]
    M -- "no" --> E(["Values spread evenly<br>up to now?"]):::question
    E -- "yes" --> G["Calculate the pivot<br>from the range"]
    E -- "no" --> H["Take the pivot<br>from a sample"]
    G --> X["Split the part<br>around the pivot"]
    H --> X
    X -- "two smaller parts" --> P
    S -- "many smaller parts" --> P
```

**Pivots without a sample.** The pivots of earlier splits are the bounds of the values in a part. If the values are spread evenly between them, the next pivot follows from the bounds alone, and the last parts get about the best size for the networks. As soon as a split is not where it was expected, pivots come from samples again.

**Squeezing.** 64-bit numbers can be far apart although only a few of their bits differ, for example keys made of a country, a day and a status, or whole numbers of the type `double`. If at most 32 bits differ, only these are kept, next to each other, in the first half of the array. They are sorted as 32-bit values, and then the other bits are put back, which are the same in all numbers. The order stays the same, because it only depends on the bits that differ. A sample shows whether this is worth trying. Keys with row numbers are packed instead, see below.

**Splitting into many parts at once.** Large arrays do not fit in the caches, so each pass over them has to wait for the memory. Splitting in two takes six passes to get 64 parts, and this takes only two. It is used from 1 million numbers of 64 bits or 3,000 pairs with row numbers on, and needs less than 10 KB:

```text
1. Read the array from the front. Each value goes to the open block of its part. These blocks
   have 128 bytes and are outside of the array at first. When one is full, the next free
   block of the array takes its place.

   array    | C | A | C | B | A | B | free |  values that were not read yet  |

2. Move each full block to its part, by exchanging it with the one that is there.

   array    | A | A | A | B | B | B | C | C | C | free |

3. Put the values that did not fill a block at the ends of their parts.
```

If the values are spread evenly, their leading bits tell the part. If not, a sample of up to 512 values decides which of 512 small ranges belong together, so that all parts get about the same size. Nothing here is a branch that depends on the data: the place for the next value and the number of blocks that the part has are kept in one 64-bit number, and a conditional move changes both when a block is full.

**Splitting in two.** All values of a vector are stored at both ends of the free space, in an order in which the next vector overwrites the wrong ones. So nothing depends on a branch that the processor has to predict, and only the number of values on one side has to be counted. With a pivot of 50 and four values in a vector:

```text
vector                    72 15 88 31
values up to 50 first     15 31 72 88

front of the array                                       back of the array
... 12 40 [15 31] 72 88  |      free space      |  15 31 [72 88] 63 95 ...
```

The values in brackets stay, and the next vectors overwrite the others.

**Tags.** An AVX2 vector has room for 8 values of 32 bits but only 4 of 64 bits. So most parts of at most 256 values of 64 bits are sorted by 32-bit tags instead, and each value then follows its tag. The few values with the same leading bits are compared again afterwards:

```text
64-bit value    | 24 leading bits | all other bits                 |   at position 5
32-bit tag      | 24 leading bits | 5 |
```

**Networks** sort up to 256 values of 32 bits or 128 of 64 bits by the same comparisons for any data. For 32-bit values, one comparison orders two rows of the network at once, because each of its two vectors gets half of the values from both rows. AVX2 has no minimum of 64-bit integers, so 64-bit values are moved into the range of positive floating-point numbers, for which there is one.

**Keys with row numbers.** A pair of a 64-bit key and a row number takes 128 bits, so a vector has room for only two. The pairs are split by their keys as above, and parts of at most 224 pairs, or 320 if the array has a million or more, are sorted by the same 32-bit tags. If many keys are equal, a second round of tags sorts their rows. If the keys and rows of a part differ in at most 64 bits together, they are packed into 64-bit values, sorted as such and unpacked again. A few keys that are far from all others would prevent that, so they are split off first.

## Merging in place

Two ordered runs are merged page by page, with room for only four pages outside of the array. In this example, runs A and B have three pages each, and their values take turns:

```text
1. Read both runs from the front. Merged pages go to where a page has been
   read completely, and wait in the buffer if there is no such place yet.

   before   | A page 1 | A page 2 | A page 3 | B page 1 | B page 2 | B page 3 |
   after    | merged 3 | merged 5 |   free   | merged 4 | merged 6 |   free   |
   buffer   | merged 1 | merged 2 |

2. Move every page to its place.

   array    | merged 1 | merged 2 | merged 3 | merged 4 | merged 5 | merged 6 |
```

At most three pages have to wait. No table says where the pages belong: each page carries the number of its place itself, written by exchanging pairs of different values, one bit for each pair. Sorting the pairs again removes it. If nearly all values of a page are equal, one of them is changed instead.

## Several threads

One core can already use most of the bandwidth of the memory, and all cores share it. So each value should pass through the memory only a few times. With several threads, the array is split into up to 256 parts at once, which then fit in the caches. The threads do this together, in blocks as shown above, and then each of them takes the next part that is left and sorts it alone. This needs 0.3 MB of memory for each thread, whatever the size of the array is.

The steps for special data work with several threads too:

```text
array of numbers  |  thread 1  |  thread 2  |  thread 3  |  thread 4  |

1. Each thread repairs its own share by insertion.
2. Only the few values around the borders of the shares can still be out of order. They are repaired last.
```

- **Repair:** if a sample shows that all numbers are near their places, the array is not split. If one number is too far away after all, the threads stop and split the array as usual.
- **Order:** large arrays of numbers that look sorted are checked in the same way. If some values do not fit, such as new ones at the end, all threads sort the array.
- **Squeezing:** each thread tries it for every part that it sorts. A part that is too large for the cache of the core is split first.

If the parts are still larger than 64 MB, which takes an array of about 16 GB, all threads split them again, one after the other. For smaller parts this is not worth it: on the servers where it was measured, one thread sorted such a part sooner than all threads split it.

## AVX-512

The folder [avx512](../avx512) has the same steps with vectors of twice the size. These instructions can handle a part of a vector and compare 64-bit integers directly, so the networks sort `int64_t` without tags. Splitting into many parts at once, the second round of tags and comparing two rows at once are only in the AVX2 version so far. [The report](../benchmarks/avx512.md) has the results.

## Limits on time and memory

**Worst case:** if the pivots split the data badly too often, the rest is split at the middle of the range of its values, or by their leading bits. Each of these splits takes at least one bit off the range. So the time is O(n (log n + w)) for values of w bits.

**Memory:** all buffers have a fixed size of less than 10 KB, and the stack holds at most O(log n) parts. The largest buffers are only used from a million values on. With one thread nothing is allocated.

## Related work

ThunderSort is a new implementation that combines known ideas and refines some of them. It contains no code from the projects below. The ideas and their sources:

- **Quicksort with vector instructions and sorting networks:** B. Bramas, [A Novel Hybrid Quicksort Algorithm Vectorized using AVX-512 on Intel Skylake](https://arxiv.org/abs/1704.08579), 2017; M. Blacher, J. Giesen, L. Kühne, [Fast and Robust Vectorized In-Place Sorting of Primitive Types](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2021.3), 2021; M. Blacher, J. Giesen, P. Sanders, J. Wassenberg, [Vectorized and performance-portable Quicksort](https://arxiv.org/abs/2205.05982), 2022 (vqsort); Intel, [x86-simd-sort](https://github.com/intel/x86-simd-sort)
- **Storing each vector at both ends of the free space:** D. Shechter, [This Goes to Eleven, part 3](https://bits.houmus.org/2020-01-30/this-goes-to-eleven-pt3), 2020 (VxSort)
- **Splitting at the middle of the range after bad pivots:** Blacher, Giesen and Kühne, 2021, as above
- **32-bit tags with a part of the key, and a check with the whole keys afterwards:** H. Inoue, K. Taura, [SIMD- and Cache-Friendly Algorithm for Sorting an Array of Structures](https://www.vldb.org/pvldb/vol8/p1274-inoue.pdf), 2015
- **Comparing 64-bit integers as floating-point numbers:** also used by [SIMDSort.jl](https://github.com/hellemo/SIMDSort.jl)
- **Writing numbers into the data by exchanging pairs:** J. I. Munro, An implicit data structure supporting insertion, deletion, and search in O(log² n) time, 1986; for the places of blocks in a merge, C. Hutton, A. Melrod, [Encoding Schemes for Parallel In-Place Algorithms](https://arxiv.org/abs/2503.06999), 2025
- **Merging in place block by block:** M. A. Kronrod, Optimal sorting algorithms without additional memory, 1969; B.-C. Huang, M. A. Langston, Practical in-place merging, 1988
- **Taking out misplaced values:** E. Ernerfeldt, [Drop-Merge sort](https://github.com/emilk/drop-merge-sort)
- **Splitting into many parts by collecting the values in blocks,** which take the free space of the array and are then moved to their parts, with one or several threads: M. Axtmann, S. Witt, D. Ferizovic, P. Sanders, [Engineering In-place (Shared-memory) Sorting Algorithms](https://arxiv.org/abs/2009.13569), 2020 (IPS4o and IPS2Ra)
- **The steps of the sorting networks for 4, 8, 12 and 16 values:** B. Dobbelaere, [List of sorting networks](https://bertdobbelaere.github.io/sorting_networks.html)
- **Bitonic merging networks:** K. E. Batcher, Sorting networks and their applications, 1968
