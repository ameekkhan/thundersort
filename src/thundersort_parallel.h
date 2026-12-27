/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Sorting one array with several threads. Included by thundersort.c if THUNDERSORT_PARALLEL is defined, which
 * needs POSIX threads.
 *
 * A single core can already use most of the bandwidth of the memory, so more threads only help if the array
 * is read and written fewer times. Therefore it is split into many parts at once, which then fit in the caches:
 *
 *   1. A sample gives the bounds of the parts.
 *   2. Each thread splits its own share of the array, a small batch at a time that stays in its cache. It
 *      collects the values of each part in a box. A full box goes back to the front of the share, where
 *      enough values have been read by then.
 *   3. The threads bring the full boxes to their parts, each one once. The rest of the boxes follows.
 *   4. If the parts are still much too large for the cache of a core, the threads split them in the same way, one
 *      after the other.
 *   5. Each thread takes the largest part that is left and sorts it. If one is too large, because many values
 *      are similar, it is split again and one half is left to the others.
 *
 * If a sample looks as if all values are near the places where they belong, the array is not split. Each thread
 * repairs its own share by insertion, and then only the few values around the borders of the shares are left.
 *
 * The additional memory does not depend on the size of the array: 0.3 MB for each thread, and its stack.
 * Without this memory one thread sorts the array. If a thread cannot be started, the others do its work.
 */
#include <cpuid.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif

enum {
    MAX_THREADS = 64,
    MAX_PARTS_AT_ONCE = 256,
    MAX_PIECES = 2 * MAX_PARTS_AT_ONCE,
    /* Arrays up to this size are sorted by one thread, as starting others takes too long. */
#ifdef THUNDERSORT_WIDE
    PARALLEL = 100000,
#else
    PARALLEL = 200000,
#endif
    PER_THREAD = 125000,       /* values for each thread, if there are more than two */
    PATIENCE = 200000,         /* clock cycles before a waiting thread goes to sleep, as waking it takes so long */
    PARTS_PER_THREAD = 8,      /* for the balance between threads */
    IN_CACHE = (1 << 20) / sizeof(value_t),  /* the wanted size of the parts */
    AT_ONCE = (1 << 17) / sizeof(value_t),   /* values that a thread splits at a time */
    BOX = 1024 / sizeof(value_t),            /* values that are moved at a time */
    SAMPLE_PER_PART = 16,
    /* Larger parts than this are split into parts again. One thread sorts even a large part sooner than all of them
       split it. */
    SPLIT_TWICE = 64 * IN_CACHE,
    ORDER_CHECKS = 256,
    WORTH_SHARES = (1 << 24) / sizeof(value_t),    /* so many ordered values are worth several threads to check them */
    FEW_MISPLACED = (3 << 23) / sizeof(value_t)    /* and so many for each thread if only a few are out of order */
};

#ifdef THUNDERSORT_ROWS
typedef int64_t bound_t;       /* Pairs are split by their keys. */
#define LOWEST INT64_MIN
#define HIGHEST INT64_MAX
#define BOUND_OF(value) key_of(value)
#else
typedef value_t bound_t;
#define LOWEST VALUE_MIN
#define HIGHEST VALUE_MAX
#define BOUND_OF(value) (value)
#endif

/* Values from min to max that are not sorted yet */
typedef struct {
    idx start, size;
    bound_t min, max;
    int splits;                /* so many more may depend on the choice of good pivots */
} piece_t;

/* What a thread collects while it splits its share */
typedef struct {
    idx written, full[MAX_PARTS_AT_ONCE];     /* the full boxes at the front of the share, and of each part */
    idx filled[MAX_PARTS_AT_ONCE];            /* values in the last box of each part */
    value_t boxes[MAX_PARTS_AT_ONCE][BOX], hand[BOX], other[BOX];
} share_t;

/* The boxes of a part in the array: up to "next" they are in place, and up to "end" still those of any parts. */
typedef struct {
    pthread_mutex_t lock;
    idx next, end;
} slots_t;

typedef struct team team_t;
struct team {
    value_t *array;
    int type, bits;            /* of the numbers, and how many bits their rows need at least */
    int threads, helpers;      /* and how many of these had to be started */
    pthread_t started[MAX_THREADS];
    _Atomic bool gave_up;      /* Some values are too far from their places for the repair. */

    /* What the threads do at the moment. "work" only changes while no job is open. */
    void (*work)(team_t *team, int job);
    _Atomic uint32_t jobs;     /* how many are left to take, the flag LAST, and a number that changes each time */
    _Atomic int open;          /* the jobs that are not finished */
    pthread_mutex_t lock;
    pthread_cond_t wake, done, more;  /* there are jobs, all are finished, there are pieces or no more */

    /* A piece that is split into many parts */
    value_t *part;             /* where it starts */
    idx size;
    int parts, part_type;      /* and whether it still has numbers instead of values */
    idx boxes;                 /* in the array, without the rest that does not fill one */
    bound_t bounds[MAX_PARTS_AT_ONCE];        /* the largest possible value of each part */
    slots_t slots[MAX_PARTS_AT_ONCE];
    value_t last_slot[BOX];                   /* for the one that is not completely inside the array */

    /* The pieces that are left, protected by the lock */
    idx large;                 /* Larger ones than this are split again. */
    int count, splitting;      /* their number, and that of the threads that may still add some */
    piece_t pieces[MAX_PIECES], whole[MAX_PARTS_AT_ONCE];

    share_t shares[];          /* one for each thread */
};

/* --------------------------------------------------------------------------------- threads */

enum { JOBS = 0xFF, LAST = 0x100, NEXT_STEP = 0x200 };
_Static_assert((int)MAX_THREADS <= (int)JOBS, "There is one job for each thread at most");

/* Waits actively for a short time, because another thread will unlock this soon. */
static void lock_soon(pthread_mutex_t *lock) {
    for (int i = 0; i < 100; i++) {
        if (pthread_mutex_trylock(lock) == 0) return;
        _mm_pause();
    }
    pthread_mutex_lock(lock);
}

/* Takes jobs and does them until there are none left. Returns the state of the jobs then. */
static uint32_t do_jobs(team_t *team) {
    uint32_t jobs = atomic_load(&team->jobs);
    while ((jobs & JOBS) > 0) {
        if (!atomic_compare_exchange_weak(&team->jobs, &jobs, jobs - 1)) continue;
        team->work(team, (int)(jobs & JOBS) - 1);
        if (atomic_fetch_sub(&team->open, 1) == 1) {
            pthread_mutex_lock(&team->lock);
            pthread_cond_signal(&team->done);
            pthread_mutex_unlock(&team->lock);
        }
        jobs = atomic_load(&team->jobs);
    }
    return jobs;
}

static void *help(void *argument) {
    team_t *team = argument;
    for (;;) {
        const uint32_t jobs = do_jobs(team);
        if (jobs & LAST) return NULL;
        const uint64_t start = __rdtsc();
        while (atomic_load(&team->jobs) == jobs && __rdtsc() - start < PATIENCE) _mm_pause();
        if (atomic_load(&team->jobs) != jobs) continue;
        pthread_mutex_lock(&team->lock);
        while (atomic_load(&team->jobs) == jobs) pthread_cond_wait(&team->wake, &team->lock);
        pthread_mutex_unlock(&team->lock);
    }
}

/* Starts the other threads, which must not handle signals of the program. */
static void start_helpers(team_t *team) {
    sigset_t all, before;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &before);
    while (team->helpers < team->threads - 1 && pthread_create(&team->started[team->helpers], NULL, help, team) == 0) team->helpers++;
    pthread_sigmask(SIG_SETMASK, &before, NULL);
}

/* Offers one job for each thread. After the last ones the threads end. */
static void offer_jobs(team_t *team, void (*work)(team_t *, int), bool last) {
    team->work = work;
    atomic_store(&team->open, team->threads);
    const uint32_t step = (atomic_load(&team->jobs) & ~(uint32_t)(JOBS | LAST)) + NEXT_STEP;
    pthread_mutex_lock(&team->lock);
    atomic_store(&team->jobs, step | (last ? LAST : 0) | (uint32_t)team->threads);
    pthread_cond_broadcast(&team->wake);
    pthread_mutex_unlock(&team->lock);
}

/* Does jobs too, and returns when all of them are finished. */
static void finish_jobs(team_t *team) {
    do_jobs(team);
    const uint64_t start = __rdtsc();
    while (atomic_load(&team->open) > 0 && __rdtsc() - start < PATIENCE) _mm_pause();
    if (atomic_load(&team->open) == 0) return;
    pthread_mutex_lock(&team->lock);
    while (atomic_load(&team->open) > 0) pthread_cond_wait(&team->done, &team->lock);
    pthread_mutex_unlock(&team->lock);
}

static void do_nothing(team_t *team, int job) { (void)team, (void)job; }

static void open_team(team_t *team, value_t *array, idx size, int type, int threads) {
    team->array = array;
    team->size = size;
    team->type = type;
    team->bits = 0;
    team->threads = threads;
    team->helpers = 0;
    team->count = team->splitting = 0;
    atomic_init(&team->gave_up, false);
    atomic_init(&team->jobs, 0);
    atomic_init(&team->open, 0);
    pthread_mutex_init(&team->lock, NULL);
    pthread_cond_init(&team->wake, NULL);
    pthread_cond_init(&team->done, NULL);
    pthread_cond_init(&team->more, NULL);
    for (int i = 0; i < MAX_PARTS_AT_ONCE; i++) pthread_mutex_init(&team->slots[i].lock, NULL);
}

/* Waits for the end of the threads, which have done their last jobs. */
static void close_team(team_t *team) {
    for (int i = 0; i < team->helpers; i++) pthread_join(team->started[i], NULL);
    for (int i = 0; i < MAX_PARTS_AT_ONCE; i++) pthread_mutex_destroy(&team->slots[i].lock);
    pthread_cond_destroy(&team->more);
    pthread_cond_destroy(&team->done);
    pthread_cond_destroy(&team->wake);
    pthread_mutex_destroy(&team->lock);
}

/* The processor cores that may be used. A second thread on the same core would hardly help. */
static int count_cores(void) {
    long count = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __linux__
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) count = CPU_COUNT(&allowed);
#endif
    unsigned a, threads = 0, c, d;
    if (__get_cpuid_count(0xB, 0, &a, &threads, &c, &d) && (threads & 0xFFFF) > 1) count /= threads & 0xFFFF;
    return count < 1 ? 1 : count > MAX_THREADS ? MAX_THREADS : (int)count;
}

/* ------------------------------------------------------------------------ splitting into parts */

/* Where one of several equal shares starts */
static idx share(idx size, int shares, int i) { return size / shares * i + min_idx(size % shares, i); }

/* Chooses the bounds of the parts, so that these get about the same size. The last one is known. */
static void choose_bounds(team_t *team, bound_t last) {
    _Static_assert(sizeof(team->shares->boxes) >= MAX_PARTS_AT_ONCE * SAMPLE_PER_PART * sizeof(bound_t), "The sample does not fit in the boxes");
    bound_t *sample = (bound_t *)(void *)team->shares->boxes;
    const int count = team->parts * SAMPLE_PER_PART;
    const idx step = team->size / count;
    for (int i = 0; i < count; i++) {
        idx position = i * step + (idx)(((uint64_t)((uint32_t)i * UINT32_C(0x9E3779B9)) * (uint64_t)step) >> 32);
        sample[i] = BOUND_OF(to_key(team->part[position], team->part_type));
    }
#ifdef THUNDERSORT_ROWS
    thundersort_int64(sample, (size_t)count);
#else
    quicksort(sample, count, VALUE_MIN, VALUE_MAX, new_part(INTEGERS, max_splits(count), false, 0));
#endif
    bound_t *bounds = team->bounds;
    for (int i = 0; i < team->parts - 1; i++) {
        /* The largest value is no use as a bound here, because no value is greater. */
        bounds[i] = sample[(i + 1) * SAMPLE_PER_PART - 1] - (sample[(i + 1) * SAMPLE_PER_PART - 1] == last);
        /* A value that is so frequent gets a part of its own, which needs no sorting. */
        if (i > 0 && bounds[i] == bounds[i - 1] && bounds[i] > LOWEST && (i == 1 || bounds[i - 2] < bounds[i])) bounds[i - 1]--;
    }
    bounds[team->parts - 1] = last;
}

/* The part of a value */
static int part_of(const team_t *team, value_t value) {
    int first = 0;
    for (int half = team->parts / 2; half > 0; half /= 2) first += team->bounds[first + half - 1] < BOUND_OF(value) ? half : 0;
    return first;
}

/* Adds values to the box of a part. */
static void put_in_box(share_t *own, value_t *target, int part, const value_t *values, idx size) {
    idx filled = own->filled[part];
    while (size > 0) {
        idx count = min_idx(size, BOX - filled);
        copy(own->boxes[part] + filled, values, count);
        filled += count;
        values += count;
        size -= count;
        if (filled < BOX) break;
        copy(target + own->written++ * BOX, own->boxes[part], BOX);
        own->full[part]++;
        filled = 0;
    }
    own->filled[part] = filled;
}

/* Moves the values up to the pivot to the front of an array of any size, and returns their number. */
static idx split_any(value_t *array, idx size, bound_t pivot, int type) {
#ifdef THUNDERSORT_ROWS
    if (size >= 2 * STEP) return partition_in_place(array, size, pivot, type);
    idx low = 0;
    to_keys(array, size, type);
    for (idx i = 0; i < size; i++) if (key_of(array[i]) <= pivot) swap(array, i, low++);
    return low;
#else
    if (size > BUFFERED) return partition_in_place(array, size, pivot, type);
    to_keys(array, size, type);
    return partition_buffered(array, size, pivot);
#endif
}

/* Splits a batch into the given parts and puts these in their boxes. */
static void split_batch(const team_t *team, share_t *own, value_t *target, value_t *batch, idx size, int first, int parts, int type) {
    if (size == 0) return;
    if (parts == 1) {
        put_in_box(own, target, first, batch, size);
        return;
    }
    parts /= 2;
    idx low = split_any(batch, size, team->bounds[first + parts - 1], type);
    split_batch(team, own, target, batch, low, first, parts, INTEGERS);
    split_batch(team, own, target, batch + low, size - low, first + parts, parts, INTEGERS);
}

/* Splits the share of a thread. Its full boxes are at the front of the share then. */
static void split_share(team_t *team, int job) {
    share_t *own = &team->shares[job];
    idx start = share(team->boxes, team->threads, job) * BOX;
    idx end = job == team->threads - 1 ? team->size : share(team->boxes, team->threads, job + 1) * BOX;
    value_t *target = team->part + start;
    own->written = 0;
    for (int i = 0; i < team->parts; i++) own->full[i] = own->filled[i] = 0;
    for (; start < end; start += AT_ONCE)
        split_batch(team, own, target, team->part + start, min_idx(AT_ONCE, end - start), 0, team->parts, team->part_type);
}

/*
 * Finds boxes after skipping some of them: free ones among the first "full" ones, or full ones after them.
 * The count is how many follow there without a gap.
 */
static idx find_boxes(const team_t *team, idx full, bool free, idx skipped, idx *count) {
    for (int i = 0; i < team->threads; i++) {
        idx start = share(team->boxes, team->threads, i), end = share(team->boxes, team->threads, i + 1);
        idx middle = start + team->shares[i].written;
        idx first = free ? middle : max_idx(start, full), last = free ? min_idx(end, full) : middle;
        idx here = max_idx(0, last - first);
        if (here > skipped) {
            *count = here - skipped;
            return first + skipped;
        }
        skipped -= here;
    }
    *count = 0;
    return 0;
}

/* Moves the full boxes of all shares to the front of the array and returns their number. */
static idx close_gaps(team_t *team) {
    idx full = 0;
    for (int i = 0; i < team->threads; i++) full += team->shares[i].written;
    for (idx moved = 0; ; ) {
        idx free, others;
        idx to = find_boxes(team, full, true, moved, &free), from = find_boxes(team, full, false, moved, &others);
        idx count = min_idx(free, others);
        if (count == 0) return full;
        copy(team->part + to * BOX, team->part + from * BOX, count * BOX);
        moved += count;
    }
}

static value_t *slot(team_t *team, idx i) { return i < team->boxes ? team->part + i * BOX : team->last_slot; }

/* Takes boxes that are not in place, and exchanges each one for the next in the slots of its part, until one is free. */
static void move_boxes(team_t *team, int job) {
    value_t *hand = team->shares[job].hand, *other = team->shares[job].other;
    for (int i = 0; i < team->parts; ) {
        slots_t *slots = &team->slots[(i + job * team->parts / team->threads) % team->parts];
        lock_soon(&slots->lock);
        bool found = slots->next < slots->end;
        if (found) copy(hand, slot(team, --slots->end), BOX);
        pthread_mutex_unlock(&slots->lock);
        if (!found) {
            i++;
            continue;
        }
        for (bool placed = false; !placed; ) {
            int part = part_of(team, hand[0]);
            slots = &team->slots[part];
            lock_soon(&slots->lock);
            /* Some are in place already. */
            while (slots->next < slots->end && part_of(team, slot(team, slots->next)[0]) == part) slots->next++;
            placed = slots->next >= slots->end;
            value_t *place = slot(team, slots->next++);
            if (!placed) copy(other, place, BOX);
            copy(place, hand, BOX);
            pthread_mutex_unlock(&slots->lock);
            value_t *next = hand;
            hand = other;
            other = next;
        }
    }
}

/* Splitting a piece into parts begins with a job for each thread. */
static void start_split(team_t *team, const piece_t *piece, int parts, int type) {
    team->part = team->array + piece->start;
    team->size = piece->size;
    team->boxes = piece->size / BOX;
    team->parts = parts;
    team->part_type = type;
    choose_bounds(team, piece->max);
    offer_jobs(team, split_share, false);
}

/* Finishes this with all threads and adds the parts to the pieces. */
static void finish_split(team_t *team, const piece_t *piece) {
    finish_jobs(team);
    const idx full = close_gaps(team);

    /* The boxes of a part start at the first slot that is not before the part. */
    idx starts[MAX_PARTS_AT_ONCE + 1] = {0};
    for (int i = 0; i < team->parts; i++) {
        starts[i + 1] = starts[i];
        for (int j = 0; j < team->threads; j++) starts[i + 1] += team->shares[j].full[i] * BOX + team->shares[j].filled[i];
    }
#define FIRST_SLOT(i) ((starts[i] + BOX - 1) / BOX)
    for (int i = 0; i < team->parts; i++) {
        team->slots[i].next = FIRST_SLOT(i);
        team->slots[i].end = max_idx(FIRST_SLOT(i), min_idx(FIRST_SLOT(i + 1), full));
    }
    offer_jobs(team, move_boxes, false);
    finish_jobs(team);

    for (int i = 0; i < team->parts; i++) {
        /* The free places of the part are before its boxes and after them. */
        idx boxes = 0, end = starts[i + 1];
        for (int j = 0; j < team->threads; j++) boxes += team->shares[j].full[i];
        idx first = boxes > 0 ? FIRST_SLOT(i) * BOX : end, last = first + boxes * BOX, place = starts[i];
#define PUT(values, size) do { \
        const value_t *from = values; \
        for (idx left = size; left > 0; ) { \
            if (place == first) place = last; \
            idx count = place < first ? min_idx(left, first - place) : left; \
            copy(team->part + place, from, count); \
            place += count, from += count, left -= count; \
        } \
    } while (0)
        /* The last box may not be completely inside the array, or reach into the next part, where nothing else is yet. */
        if (last > team->size) copy(team->part + (last - BOX), team->last_slot, team->size - (last - BOX));
        if (last > end) PUT(slot(team, last / BOX - 1) + (BOX - (last - end)), last - end);
        for (int j = 0; j < team->threads; j++) PUT(team->shares[j].boxes[i], team->shares[j].filled[i]);
#undef PUT
        if (end > starts[i]) {
            bound_t min = i > 0 ? team->bounds[i - 1] + 1 : piece->min;
            team->pieces[team->count++] = (piece_t){piece->start + starts[i], end - starts[i], min, team->bounds[i], max_splits(end - starts[i])};
        }
    }
#undef FIRST_SLOT
}

/* ------------------------------------------------------------------------------- the pieces */

static bound_t piece_pivot(const value_t *array, const piece_t *piece) {
#ifdef THUNDERSORT_ROWS
    const uint64_t range = (uint64_t)piece->max - (uint64_t)piece->min;
    bound_t pivot = piece->splits > 0 ? vector_pivot(array, piece->size) : (bound_t)((uint64_t)piece->min + range / 2);
#else
    const uvalue_t range = offset(piece->max, piece->min);
    bound_t pivot = piece->splits > 0 ? vector_pivot(array, piece->size, piece->min, range) : (bound_t)((uvalue_t)piece->min + range / 2);
#endif
    /* The largest value is no use as a pivot, because no value is greater. */
    return pivot == piece->max ? pivot - 1 : pivot;
}

/* Divides a piece in two. The second one replaces it. */
static piece_t divide(piece_t *piece, idx low, bound_t pivot) {
    piece_t first = *piece;
    if (first.splits > 0) first.splits--;
    *piece = first;
    first.size = low;
    first.max = pivot;
    piece->start += low;
    piece->size -= low;
    piece->min = pivot + 1;
    return first;
}

#if defined(THUNDERSORT_64) && !defined(THUNDERSORT_ROWS)
/* Whether a sample looks as if only a few bits differ in a piece, so that its values can be sorted as 32-bit values */
static bool looks_squeezable(const value_t *array, idx size, value_t min, value_t max) {
    if (size < MANY || offset(max, min) <= UINT32_MAX) return false;
    value_t sample[SAMPLE];
    take_sample(array, size, sample);
    sort_sample(sample, min, offset(max, min));
    return seem_squeezable(sample);
}
#endif

static void sort_piece(const team_t *team, const piece_t *piece) {
    value_t *array = team->array + piece->start;
    bound_t min = piece->min, max = piece->max;
    int bits = team->bits;
    if (min == LOWEST || max == HIGHEST) {
        /* These may not be the real bounds, which can help a lot. */
        value_t range[2];
        vector_range(array, piece->size, range);
        min = BOUND_OF(range[0]);
        max = BOUND_OF(range[1]);
#ifdef THUNDERSORT_ROWS
        bits = row_bits(range);
#endif
    }
#ifdef THUNDERSORT_ROWS
    sort_pairs(array, piece->size, min, max, new_part(team->type, bits, piece->splits, false, 0, piece->size >= LARGE));
#else
    (void)bits;
#ifdef THUNDERSORT_64
    if (looks_squeezable(array, piece->size, min, max)) {
        /* Squeezing takes a few passes over the values, which are only fast in the cache of the core. */
        if (piece->size > (idx)IN_CACHE) {
            piece_t rest = *piece;
            rest.min = min;
            rest.max = max;
            const value_t pivot = piece_pivot(array, &rest);
            const piece_t first = divide(&rest, partition_in_place(array, rest.size, pivot, INTEGERS), pivot);
            if (first.size > 0) sort_piece(team, &first);
            if (rest.size > 0) sort_piece(team, &rest);
            return;
        }
        if (sort_by_squeezing(array, piece->size, INTEGERS)) {
            from_keys(array, piece->size, team->type);
            return;
        }
    }
#endif
    quicksort(array, piece->size, min, max, new_part(team->type, piece->splits, false, 0));
#endif
}

static int largest_piece(const team_t *team) {
    int largest = 0;
    for (int i = 1; i < team->count; i++) if (team->pieces[i].size > team->pieces[largest].size) largest = i;
    return largest;
}

/* Splits a large piece until the rest is small enough, and leaves the other halves to all threads. */
static void split_piece(team_t *team, piece_t *piece) {
    while (piece->size > team->large) {
        piece_t other;
        if (piece->min == piece->max) {
#ifdef THUNDERSORT_ROWS
            break;
#else
            /* These values only have to be turned back into numbers. */
            if (team->type == INTEGERS) break;
            other = *piece;
            other.size = piece->size / 2;
            piece->start += other.size;
            piece->size -= other.size;
#endif
        } else {
            value_t *array = team->array + piece->start;
            bound_t pivot = piece_pivot(array, piece);
            other = divide(piece, partition_in_place(array, piece->size, pivot, INTEGERS), pivot);
        }
        if (other.size == 0) continue;
        lock_soon(&team->lock);
        bool room = team->count < MAX_PIECES;
        if (room) {
            team->pieces[team->count++] = other;
            pthread_cond_signal(&team->more);
        }
        pthread_mutex_unlock(&team->lock);
        if (!room) sort_piece(team, &other);
    }
}

/* Sorts pieces until there are none, and no thread that could add one. */
static void sort_pieces(team_t *team, int job) {
    (void)job;
    for (;;) {
        lock_soon(&team->lock);
        while (team->count == 0 && team->splitting > 0) pthread_cond_wait(&team->more, &team->lock);
        if (team->count == 0) break;
        int largest = largest_piece(team);
        piece_t piece = team->pieces[largest];
        team->pieces[largest] = team->pieces[--team->count];
        const bool large = piece.size > team->large;
        team->splitting += large;
        pthread_mutex_unlock(&team->lock);
        if (large) {
            split_piece(team, &piece);
            lock_soon(&team->lock);
            if (--team->splitting == 0) pthread_cond_broadcast(&team->more);
            pthread_mutex_unlock(&team->lock);
        }
        sort_piece(team, &piece);
    }
    pthread_mutex_unlock(&team->lock);
}

/* ---------------------------------------------------------------- values near their places */

#ifndef THUNDERSORT_ROWS
/*
 * Repairs the share of a thread by insertion, a batch at a time that stays in its cache. Gives up as soon as any
 * thread does. The share has the same numbers then, in another order.
 */
VECTOR_CODE static void repair_share(team_t *team, int job) {
    const idx start = share(team->size, team->threads, job), size = share(team->size, team->threads, job + 1) - start;
    value_t *array = team->array + start;
    idx read = 0, ready = 0, free_moves = FREE_MOVES;
    for (bool ordered = true; ordered && read < size && !atomic_load(&team->gave_up); ) {
        const idx end = min_idx(size, read + AT_ONCE);
        to_keys(array + read, end - read, team->type);
        ordered = insert_more_neighbours(array, max_idx(read, 1), end, &free_moves);
        if (!ordered) atomic_store(&team->gave_up, true);
        read = end;
        /* The last values may still have to make room for others. */
        const idx last = ordered && read < size ? max_idx(ready, read - NEAR) : read;
        from_keys(array + ready, last - ready, team->type);
        ready = last;
    }
    from_keys(array + ready, read - ready, team->type);
}

/* Sorts numbers that are near their places with all threads. Returns false if some are not, which are in another order then. */
static bool repair_in_shares(team_t *team) {
    enum { AROUND = 2 * NEAR };
    offer_jobs(team, repair_share, false);
    start_helpers(team);
    finish_jobs(team);
    bool ordered = !atomic_load(&team->gave_up);
    /* The first values of a share may belong into the one before. If a value of that would have to move further, it is out of order after this. */
    for (int i = 1; i < team->threads && ordered; i++) {
        value_t *around = team->array + share(team->size, team->threads, i) - AROUND;
        idx free_moves = FREE_MOVES;
        to_keys(around, 2 * AROUND + 1, team->type);
        ordered = insert_more_neighbours(around, AROUND, 2 * AROUND, &free_moves) && around[2 * AROUND - 1] <= around[2 * AROUND];
        from_keys(around, 2 * AROUND + 1, team->type);
    }
    return ordered;
}
#endif

/* ------------------------------------------------------------------------------------ sort */

/* How much order a sample shows, and whether only a few of its values are out of order */
enum { IS_ASCENDING, IS_NEAR, IS_DESCENDING, HAS_NO_ORDER };
static int find_order(const value_t *array, idx size, int type, bool *few) {
    int descents = 0, far = 0;
    value_t last = to_key(array[0], type);
    for (idx i = 0, step = (size - 1) / ORDER_CHECKS; i < ORDER_CHECKS; i++) {
        value_t a = to_key(array[i * step], type), b = to_key(array[i * step + 1], type);
        descents += b < a;
        far += a < last;
        last = a;
    }
    *few = descents + far <= ORDER_CHECKS / 16;
    if (descents == ORDER_CHECKS && far == ORDER_CHECKS - 1) return IS_DESCENDING;
    if (far > 0 || descents > ORDER_CHECKS / 8) return HAS_NO_ORDER;
    return descents == 0 ? IS_ASCENDING : IS_NEAR;
}

/* The number of parts for so many values, a power of two */
static int choose_parts(idx size, int threads) {
    int parts = 2;
    while (parts < MAX_PARTS_AT_ONCE && (parts < threads * PARTS_PER_THREAD || size / parts > (idx)IN_CACHE)) parts *= 2;
    return parts;
}

/* Sorts numbers without any order. Pieces that are larger than a limit are split into parts once more. */
static void sort_in_parts(team_t *team, int parts, idx limit) {
    const idx size = team->size;
    const int threads = team->threads;
    /* The threads begin with the first split at once. */
    const piece_t all_values = {0, size, LOWEST, HIGHEST, 0};
    start_split(team, &all_values, parts, team->type);
    start_helpers(team);
    finish_split(team, &all_values);
    int large = 0;
    for (int i = 0; i < team->count; ) {
        if (team->pieces[i].size > limit && team->pieces[i].min < team->pieces[i].max) {
            team->whole[large++] = team->pieces[i];
            team->pieces[i] = team->pieces[--team->count];
        } else {
            i++;
        }
    }
    team->large = max_idx(2 * size / (threads * PARTS_PER_THREAD), MANY);
    offer_jobs(team, sort_pieces, large == 0);
    finish_jobs(team);
    /* Each of these is sorted while it is still in the cache that the cores share. */
    for (int i = 0; i < large; i++) {
        const piece_t *piece = &team->whole[i];
        start_split(team, piece, choose_parts(piece->size, threads), INTEGERS);
        finish_split(team, piece);
        team->large = max_idx(2 * piece->size / (threads * PARTS_PER_THREAD), MANY);
        offer_jobs(team, sort_pieces, i == large - 1);
        finish_jobs(team);
    }
}

static int sort_parallel(void *array, size_t size, int type, int threads) {
    if (HAS_AVX512) return AVX512_PARALLEL_SORT(array, size, type, threads);
    if (size <= PARALLEL || !HAS_VECTORS) return sort_type(array, size, type);
    if (threads <= 0) threads = count_cores();
    threads = (int)min_idx(min_idx(threads, MAX_THREADS), max_idx(2, (idx)size / PER_THREAD));
    if (threads == 1) return sort_type(array, size, type);
    bool few, sorted = false;
    const int order = find_order(array, (idx)size, type, &few);
    if (order == IS_DESCENDING) return sort_type(array, size, type);
#ifndef THUNDERSORT_ROWS
    /* One thread repairs these before the others have started. */
    if (few && size < FEW_MISPLACED / (size_t)threads) return sort_type(array, size, type);
#endif
    if (order == IS_ASCENDING && (sizeof(value_t) == 16 || size < WORTH_SHARES)
        && (type == INTEGERS ? ascending_run(array, (idx)size) == (idx)size : numbers_in_order(array, (idx)size, type))) return 0;
    team_t *team = THUNDERSORT_MALLOC(sizeof(*team) + (size_t)threads * sizeof(share_t));
    if (!team) return sort_type(array, size, type);
    open_team(team, array, (idx)size, type, threads);
#ifndef THUNDERSORT_ROWS
    sorted = (order == IS_ASCENDING || order == IS_NEAR) && repair_in_shares(team);
#endif
    if (sorted) {
        offer_jobs(team, do_nothing, true);
        finish_jobs(team);
    } else {
        sort_in_parts(team, choose_parts((idx)size, threads), SPLIT_TWICE);
    }
    close_team(team);
    free(team);
    return 0;
}
