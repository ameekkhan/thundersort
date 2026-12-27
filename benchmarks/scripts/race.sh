#!/bin/sh
# Copyright (c) 2026 Ameeq Hanzlah Sohail
# SPDX-License-Identifier: MIT
# Races ThunderSort, Google's vqsort and Intel's x86-simd-sort, and writes the seconds of every run to a CSV file.
#
# With 1 as THREADS, each sort has one thread. With more, ThunderSort (as "threads") and x86-simd-sort have so many,
# and ThunderSort with one thread runs too. vqsort sorts an array with one thread only. Another sort comes first in each
# pass. A run with a wrong result is reported in CSV.log and repeated, at most twice. If the file exists, the race
# continues where it stopped. Data that does not fit in the memory is left out, with a message.
#
# TYPES: values (int) int64 double rows (32-bit keys with row numbers) rows64 (64-bit ones) uint32 float uint64
# DATA:  full-range bell-curve skewed clusters nearly-sorted sorted-blocks, or all of them if left out
#        For some types also swapped-neighbours late-values database-keys map-positions whole-numbers, see compare.cpp
# Usage, after "sh benchmarks/scripts/build.sh DIR": sh benchmarks/scripts/race.sh DIR CSV THREADS VALUES PASSES "TYPES" ["DATA"]
DIR=$1 CSV=$2 THREADS=$3 SIZE=$4 PASSES=$5 TYPES=$6
DATA=${7:-full-range bell-curve skewed clusters nearly-sorted sorted-blocks}
[ -x "$DIR/compare_threads" ] && [ -n "$TYPES" ] && [ "$THREADS" -gt 0 ] && [ "$SIZE" -gt 0 ] && [ "$PASSES" -gt 0 ] ||
    { echo "Usage: $0 DIR CSV THREADS VALUES PASSES \"TYPES\" [\"DATA\"]" >&2; exit 1; }
[ -f "$CSV" ] || echo "threads,type,values,data,pass,first,sort,seconds" > "$CSV"
if [ "$THREADS" = 1 ]; then PROGRAM=compare A=thundersort B=vqsort; else PROGRAM=compare_threads A=threads B=thundersort; fi

race() {
    run=$THREADS,$type,$SIZE,$data,$pass
    grep -q "^$run," "$CSV" && return
    for try in 1 2 3; do
        if table=$(OMP_NUM_THREADS=$THREADS "$DIR/$PROGRAM" "$type" "$SIZE" "$data" "$order" 2>> "$CSV.log"); then
            echo "$table" | awk -v start="$run,${order%%,*}" -v size="$SIZE" '
                $2 == "Data" { for (i = 4; i < NF; i += 2) sort[i] = $i; next }
                $2 !~ /^-/ { for (i = 4; i < NF; i += 2) printf "%s,%s,%.6g\n", start, sort[i], $i * size / 1e9 }' >> "$CSV"
            return
        fi
        echo "$run, try $try failed: $table" >> "$CSV.log"
    done
    echo "Failed three times, see $CSV.log: $run" >&2
}

pass=1
while [ "$pass" -le "$PASSES" ]; do
    case $((pass % 3)) in
        1) order=$A,$B,x86-simd ;;
        2) order=$B,x86-simd,$A ;;
        0) order=x86-simd,$A,$B ;;
    esac
    for type in $TYPES; do
        case $type in
            values|uint32|float) bytes=4 ;;
            rows64) bytes=16 ;;
            *) bytes=8 ;;
        esac
        # Up to 2 GB, there is a second copy of the values.
        need=$((SIZE * bytes / 1024)) free=$(awk '/^MemAvailable/ { print $2 }' /proc/meminfo)
        [ "$need" -le 2097152 ] && need=$((need * 2))
        if [ $((need + need / 50)) -gt "$free" ]; then
            [ "$pass" = 1 ] && echo "Left out: $SIZE of $type need $((need / 1048576)) GiB of memory, $((free / 1048576)) GiB are free" >&2
            continue
        fi
        if [ "$type" = rows ] && [ "$SIZE" -gt 4294967295 ]; then
            [ "$pass" = 1 ] && echo "Left out: the row numbers of \"rows\" have 32 bits, use rows64" >&2
            continue
        fi
        for data in $DATA; do race; done
    done
    echo "$(date '+%H:%M:%S') pass $pass of $PASSES: $SIZE values of $TYPES, threads: $THREADS"
    pass=$((pass + 1))
done
