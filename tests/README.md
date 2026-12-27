# Tests

You need a processor with AVX2 and GCC or Clang. All commands run in the main folder of the repository.

**Quick test,** a few seconds. It should print `Passed 10,241 correctness cases.`

```sh
cc -O2 -Isrc src/thundersort.c tests/test_basic.c -o /tmp/test_basic && /tmp/test_basic
```

**All types,** also with NaNs, infinities, denormal numbers and both zeros:

```sh
cc -O2 -Isrc src/*.c tests/test_types.c -lm -o /tmp/test_types && /tmp/test_types && /tmp/test_types flush
```

**The header for C++,** compared with `std::sort`:

```sh
for f in thundersort thundersort64 thundersort_rows; do cc -O2 -Isrc -c src/$f.c -o /tmp/$f.o; done
c++ -O2 -std=c++11 -Isrc tests/test_cpp.cpp /tmp/thundersort.o /tmp/thundersort64.o /tmp/thundersort_rows.o -o /tmp/test_cpp && /tmp/test_cpp
```

**26 kinds of data compared with `qsort`,** for 32-bit numbers, 64-bit numbers and keys with row numbers. These also check for memory errors and undefined behaviour:

```sh
cc -O1 -g -fsanitize=address,undefined -Isrc -c src/thundersort.c -o /tmp/part32.o && cc -O1 -g -fsanitize=address,undefined -Isrc -c src/thundersort64.c -o /tmp/part64.o
cc -O1 -g -fsanitize=address,undefined -Isrc tests/test_adaptive.c -o /tmp/test32 && /tmp/test32 1 small
cc -O1 -g -fsanitize=address,undefined -DTHUNDERSORT_64 -Isrc tests/test_adaptive.c /tmp/part32.o -o /tmp/test64 && /tmp/test64 1 small
cc -O1 -g -fsanitize=address,undefined -DTHUNDERSORT_ROWS -Isrc tests/test_adaptive.c /tmp/part32.o /tmp/part64.o -o /tmp/test_rows && /tmp/test_rows 1 small
```

The buffers are tiny in this test, so that small arrays reach the code for large ones. The 1 is the seed of the random numbers. Use `large` instead of `small` for arrays of up to 3 million values, and add a number from 0 to 25 for only one kind of data.

**The shortcuts,** for 64-bit numbers of which only a few bits differ, values near their places and ordered runs. The numbers are the seed and the rounds:

```sh
cc -O1 -g -fsanitize=address,undefined -Isrc tests/test_shortcuts.c -o /tmp/test_shortcuts32 && /tmp/test_shortcuts32 1 25
cc -O1 -g -fsanitize=address,undefined -DTHUNDERSORT_64 -Isrc tests/test_shortcuts.c /tmp/part32.o -o /tmp/test_shortcuts64 && /tmp/test_shortcuts64 1 25
```

**Several threads,** with a check for threads that get in each other's way. Some of the threads cannot be started here, or get no memory:

```sh
cc -O1 -g -fsanitize=thread -DTHUNDERSORT_PARALLEL -pthread -Isrc tests/test_adaptive.c -o /tmp/test_threads && /tmp/test_threads 1 parallel 0
cc -O1 -g -fsanitize=thread -DTHUNDERSORT_PARALLEL -pthread -Isrc tests/test_shortcuts.c -o /tmp/shortcuts_threads && /tmp/shortcuts_threads 1 5
```

**Memory that was never filled.** Only Clang on Linux can check this, and it takes 3 to 4 minutes. The first line gives the compiler with its options a short name. `small` tests one thread, and `parallel` several:

```sh
check() { clang -O1 -g -fsanitize=memory -DTHUNDERSORT_PARALLEL -pthread -Isrc "$@"; }
check -c src/thundersort.c -o /tmp/check32.o && check -c src/thundersort64.c -o /tmp/check64.o
check tests/test_adaptive.c -o /tmp/check32 && /tmp/check32 1 small && /tmp/check32 1 parallel
check -DTHUNDERSORT_64 tests/test_adaptive.c /tmp/check32.o -o /tmp/check64 && /tmp/check64 1 small && /tmp/check64 1 parallel
check -DTHUNDERSORT_ROWS tests/test_adaptive.c /tmp/check32.o /tmp/check64.o -o /tmp/check_rows && /tmp/check_rows 1 small && /tmp/check_rows 1 parallel
check -DTHUNDERSORT_64 tests/test_shortcuts.c /tmp/check32.o -o /tmp/check_shortcuts && /tmp/check_shortcuts 1 15
```

**AVX-512** on any processor with AVX2. [imitate_avx512.h](imitate_avx512.h) replaces the instructions by C code:

```sh
cc -O2 -DTHUNDERSORT_AVX512_CODE -DTHUNDERSORT_IMITATE_AVX512 -Isrc -Itests tests/test_adaptive.c -o /tmp/test_avx512 && /tmp/test_avx512 1 small
cc -O2 -DTHUNDERSORT_AVX512 -DTHUNDERSORT_IMITATE_AVX512 -Isrc -Itests src/*.c avx512/*.c tests/test_types.c -lm -o /tmp/test_types_avx512 && /tmp/test_types_avx512
cc -O2 -DTHUNDERSORT_AVX512_CODE -DTHUNDERSORT_IMITATE_AVX512 -Isrc -Itests tests/test_shortcuts.c -o /tmp/shortcuts32_avx512 && /tmp/shortcuts32_avx512 1 25
cc -O2 -DTHUNDERSORT_IMITATE_AVX512 -Isrc -Itests -c avx512/thundersort_avx512.c -o /tmp/part32_avx512.o
cc -O2 -DTHUNDERSORT_AVX512_CODE -DTHUNDERSORT_IMITATE_AVX512 -DTHUNDERSORT_64 -Isrc -Itests tests/test_shortcuts.c /tmp/part32_avx512.o -o /tmp/shortcuts64_avx512 && /tmp/shortcuts64_avx512 1 25
```

On a processor with AVX-512, leave out `-DTHUNDERSORT_IMITATE_AVX512` to test the real instructions. With `-fsanitize=address`, set `ASAN_OPTIONS=detect_stack_use_after_return=0`, because the checker moves vectors to addresses that are not aligned for them.

**Memory that was never filled, with real AVX-512 instructions.** This takes about as long:

```sh
check() { clang -O1 -g -fsanitize=memory -DTHUNDERSORT_PARALLEL -pthread -Isrc "$@"; }
check -c avx512/thundersort_avx512.c -o /tmp/check32_avx512.o && check -c avx512/thundersort64_avx512.c -o /tmp/check64_avx512.o
check -DTHUNDERSORT_AVX512_CODE tests/test_adaptive.c -o /tmp/check32_avx512 && /tmp/check32_avx512 1 small && /tmp/check32_avx512 1 parallel
check -DTHUNDERSORT_AVX512_CODE -DTHUNDERSORT_64 tests/test_adaptive.c /tmp/check32_avx512.o -o /tmp/check64_avx512 && /tmp/check64_avx512 1 small && /tmp/check64_avx512 1 parallel
check -DTHUNDERSORT_AVX512_CODE -DTHUNDERSORT_ROWS tests/test_adaptive.c /tmp/check32_avx512.o /tmp/check64_avx512.o -o /tmp/check_rows_avx512 && /tmp/check_rows_avx512 1 small && /tmp/check_rows_avx512 1 parallel
```

To check for threads that get in each other's way, write `thread` instead of `memory` in the first line. This needs Clang too: GCC 14 then reads some masks of the 64-bit version wrongly, which no build without this option does.

Without a suitable compiler, the quick test also runs in Docker on a computer with an Intel or AMD processor:

```sh
docker run --rm -v "$PWD":/thundersort -w /thundersort gcc:14-bookworm sh -c "cc -O2 -Isrc src/thundersort.c tests/test_basic.c -o /tmp/test_basic && /tmp/test_basic"
```
