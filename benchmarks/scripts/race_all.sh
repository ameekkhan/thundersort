#!/bin/sh
# Copyright (c) 2026 Ameeq Hanzlah Sohail
# SPDX-License-Identifier: MIT
# Runs all races of a report on a computer with Linux, one stage at a time.
#
# Usage, from the root of the repository: sh benchmarks/scripts/race_all.sh avx512|avx2 STAGE [PASSES]
#   check  tests ThunderSort on this processor, and builds all sorts
#   1      1, 10 and 100 million values, all types and kinds of data, those for only some types, and the additional memory
#   2      1 billion values, all types and kinds of data
#
# The stages race with one thread and then with one for each core, 10 times or PASSES times, and write a report. A
# stage that was interrupted continues where it stopped. The builds go to the folder race-avx512 or race-avx2 in the
# home folder, and all that is worth keeping to the folder "results" in it.
set -e
VERSION=$1 STAGE=$2 PASSES=${3:-10}
case "$VERSION $STAGE" in
    "avx512 "[12] | "avx2 "[12] | "avx512 check" | "avx2 check") ;;
    *) echo "Usage: $0 avx512|avx2 check|1|2 [PASSES]" >&2; exit 1 ;;
esac
DIR=$HOME/race-$VERSION RESULTS=$HOME/race-$VERSION/results
CORES=$(lscpu -p=socket,core | grep -v '^#' | sort -u | wc -l)
# The version of GCC that the sorts were measured with before, if it is there
if command -v gcc-14 > /dev/null && command -v g++-14 > /dev/null; then CC=gcc-14 CXX=g++-14; else CC=gcc CXX=g++; fi
export CC CXX
# Large pages of memory for all sorts, as for the measurements with AVX2. Ubuntu only uses them on request.
PAGES=/sys/kernel/mm/transparent_hugepage/enabled
grep -q '\[always\]' $PAGES || echo always | sudo tee $PAGES > /dev/null || echo "The race runs without large pages." >&2

check() {
    mkdir -p "$DIR/tests"
    grep -qw "$([ "$VERSION" = avx512 ] && echo avx512f || echo avx2)" /proc/cpuinfo || { echo "This processor has no $VERSION." >&2; exit 1; }
    {
        lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)|L1d|L2|L3|Hypervisor)' | tr -s ' '
        echo "Memory: $(awk '/^MemTotal/ { printf "%.0f GiB", $2 / 1048576 }' /proc/meminfo)"
        echo "System: $(. /etc/os-release && echo "$PRETTY_NAME"), Linux $(uname -r)"
        echo "Compiler: $($CC --version | head -1)"
        echo "Large pages: $(cat $PAGES)"
    } > "$RESULTS/machine.txt"
    cat "$RESULTS/machine.txt"

    echo "Testing"
    A= B= T=$DIR/tests PART32=src/thundersort.c PART64=src/thundersort64.c
    if [ "$VERSION" = avx512 ]; then
        A=-DTHUNDERSORT_AVX512_CODE B="-DTHUNDERSORT_AVX512 avx512/*.c"
        PART32=avx512/thundersort_avx512.c PART64=avx512/thundersort64_avx512.c
    fi
    xargs -P "$CORES" -I COMMAND sh -c COMMAND <<END
$CC -O2 -Isrc -c $PART32 -o "$T/part32.o"
$CC -O2 -Isrc -c $PART64 -o "$T/part64.o"
END
    xargs -P "$CORES" -I COMMAND sh -c COMMAND <<END
$CC -O2 $A -Isrc tests/test_adaptive.c -o "$T/test32" && "$T/test32" 1 small
$CC -O2 $A -DTHUNDERSORT_64 -Isrc tests/test_adaptive.c "$T/part32.o" -o "$T/test64" && "$T/test64" 1 small
$CC -O2 $A -DTHUNDERSORT_ROWS -Isrc tests/test_adaptive.c "$T/part32.o" "$T/part64.o" -o "$T/test_rows" && "$T/test_rows" 1 small
$CC -O2 -Isrc src/*.c $B tests/test_types.c -lm -o "$T/test_types" && "$T/test_types"
$CC -O2 $A -Isrc tests/test_shortcuts.c -o "$T/shortcuts32" && "$T/shortcuts32" 1 25
$CC -O2 $A -DTHUNDERSORT_64 -Isrc tests/test_shortcuts.c "$T/part32.o" -o "$T/shortcuts64" && "$T/shortcuts64" 1 25
END

    sh benchmarks/scripts/build.sh "$DIR" "$VERSION"
    echo "A first look, in nanoseconds for each value:"
    "$DIR/compare" values 100000000 full-range thundersort,vqsort,x86-simd
    echo "Ready for the stages"
}

# race SIZE
race() {
    for threads in 1 "$CORES"; do
        sh benchmarks/scripts/race.sh "$DIR" "$RESULTS/runs.csv" "$threads" "$1" "$PASSES" "values int64 double rows rows64"
    done
}

# special SIZE: the data that only some types have
special() {
    for threads in 1 "$CORES"; do
        while read -r type data; do
            sh benchmarks/scripts/race.sh "$DIR" "$RESULTS/runs.csv" "$threads" "$1" "$PASSES" "$type" "$data" < /dev/null
        done <<END
values swapped-neighbours late-values
int64 database-keys map-positions swapped-neighbours late-values
double whole-numbers swapped-neighbours
END
    done
}

[ "$STAGE" = check ] || [ -x "$DIR/compare_threads" ] || { echo "First run: sh $0 $VERSION check" >&2; exit 1; }
mkdir -p "$RESULTS"
exec 9> "$DIR/lock"
flock -n 9 || { echo "Another stage is still running." >&2; exit 1; }
case $STAGE in
    check) check; exit ;;
    1)  [ -s "$RESULTS/memory.csv" ] || {
            echo "Measuring the memory"
            "$DIR/measure_memory" values,int64,double,rows,rows64 1000 100000 1000000 100000000 > "$DIR/memory.csv"
            mv "$DIR/memory.csv" "$RESULTS/memory.csv"
        }
        for size in 1000000 10000000 100000000; do race $size; done
        for size in 1000000 10000000 100000000; do special $size; done ;;
    2)  race 1000000000 ;;
esac
python3 benchmarks/scripts/charts.py "$RESULTS"
echo "Stage $STAGE is finished, see $RESULTS/report.md"
