#!/bin/sh
# Copyright (c) 2026 Ameeq Hanzlah Sohail
# SPDX-License-Identifier: MIT
# Downloads the sorts that compare.cpp compares with, at the commits that were measured, and builds
# compare, compare_threads and measure_memory in DIR. Needs git, GCC, Linux and a processor with AVX2.
# Usage, from the root of the repository: sh benchmarks/scripts/build.sh DIR [avx2|avx512]
# All sorts use these instructions, or the best ones of this processor if none are named. Each version needs a DIR of
# its own. CC and CXX choose another compiler than gcc and g++.
set -e
DIR=$1 VERSION=$2 CC=${CC:-gcc} CXX=${CXX:-g++}
has() { grep -qw "$1" /proc/cpuinfo; }
[ -n "$VERSION" ] || if has avx512f; then VERSION=avx512; else VERSION=avx2; fi
[ -n "$DIR" ] || VERSION=
# Without HWY_COMPILE_ONLY_STATIC, vqsort looks at the processor and uses its best instructions.
FILES="src/thundersort.c src/thundersort64.c src/thundersort_rows.c" A= P="-march=native"
case $VERSION in
    avx512) has avx512f || { echo "This processor has no AVX-512." >&2; exit 1; }
            A=-DTHUNDERSORT_AVX512 FILES="$FILES avx512/thundersort_avx512.c avx512/thundersort64_avx512.c avx512/thundersort_rows_avx512.c" ;;
    avx2) has avx2 || { echo "This processor has no AVX2." >&2; exit 1; }
          if has avx512f; then P="-march=haswell -maes -DHWY_COMPILE_ONLY_STATIC"; fi ;;
    *) echo "Usage: $0 DIR [avx2|avx512]" >&2; exit 1 ;;
esac
echo "Building the version $VERSION in $DIR"
mkdir -p "$DIR/build"
get() {
    [ -d "$DIR/$1" ] && return
    git init -q "$DIR/$1"
    git -C "$DIR/$1" fetch -q --depth 1 "https://github.com/$2.git" "$3"
    git -C "$DIR/$1" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
get highway google/highway fd647c28e405dc590de3761544da11520ed0861e
get x86-simd-sort intel/x86-simd-sort f752fdfccf9d70e31db7d17ba9d6beee8e0910bd

O="-O3 $P -DNDEBUG"
B=$DIR/build H=$DIR/highway
INCLUDE="-Isrc -isystem $H -isystem $DIR/x86-simd-sort/src"
mkdir -p "$B/one" "$B/threads" "$B/other"
rm -f "$B"/*/*.o "$B/commands"

# First everything is compiled, several files at a time, the slowest ones first.
later() { echo "$*" >> "$B/commands"; }
T="-DTHUNDERSORT_PARALLEL -pthread"
later $CXX $O -std=c++17 $T -fopenmp -DXSS_USE_OPENMP $INCLUDE -c benchmarks/programs/compare.cpp -o "$B/other/compare_threads.o"
# compare generates and checks large data with several threads, but all sorts have one here.
later $CXX $O -std=c++17 -fopenmp $INCLUDE -c benchmarks/programs/compare.cpp -o "$B/other/compare.o"
later $CXX $O -std=c++17 $INCLUDE -c benchmarks/programs/measure_memory.cpp -o "$B/other/measure_memory.o"
for f in contrib/sort/vqsort_i32a contrib/sort/vqsort_i64a contrib/sort/vqsort_u32a contrib/sort/vqsort_u64a \
         contrib/sort/vqsort_f32a contrib/sort/vqsort_f64a contrib/sort/vqsort_kv128a contrib/sort/vqsort contrib/sort/vqsort_have contrib/sort/os_rng \
         targets per_target aligned_allocator abort; do
    [ -f "$H/hwy/$f.cc" ] || f=$(cd "$H/hwy" && find . -name "$(basename $f).cc" | head -1 | sed 's/\.cc$//')
    later $CXX $O -std=c++17 -I"$H" -c "$H/hwy/$f.cc" -o "$B/other/hwy_$(basename $f).o"
done
for f in $FILES; do
    later $CC $O -std=c11 $A -Isrc -c $f -o "$B/one/$(basename $f .c).o"
    later $CC $O -std=c11 $T $A -Isrc -c $f -o "$B/threads/$(basename $f .c).o"
done
xargs -P "$(nproc)" -I COMMAND sh -c COMMAND < "$B/commands"

# With "-z now" library functions are looked up at the start. Otherwise that would count as memory of the sort that
# calls them first.
link() { $CXX "$B/other/$1.o" "$B/$2"/*.o "$B"/other/hwy_*.o $3 -pthread -Wl,-z,now -o "$DIR/$1"; }
link compare one -fopenmp
link measure_memory one
# The same with several threads for thundersort and x86-simd-sort
link compare_threads threads -fopenmp
