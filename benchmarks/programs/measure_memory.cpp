/* Copyright (c) 2026 Ameeq Hanzlah Sohail
 * SPDX-License-Identifier: MIT */
/*
 * Measures how much memory the sorts need in addition to the array: the largest use of the heap and of
 * the stack at any time, in KB. The heap is measured by replacing malloc and free of glibc. For the stack,
 * each sort runs in a thread whose stack was filled with a pattern before, and what a thread needs that
 * does not sort is subtracted. The shapes "2-blocks" and "8-blocks" are random values in that many
 * ordered blocks. As in compare.cpp, there is no second copy of the values if they take more than 2 GB.
 *
 * Usage: measure_memory type[,type...] size [size ...]
 * The types are values, rows, rows64, int64 and double. Prints one line of a CSV file for each sort.
 */
#define main compare_main
#include "compare.cpp"
#undef main
#include <cerrno>
#include <malloc.h>
#include <pthread.h>
#include <sys/mman.h>

static bool watching;
static long long heap_now, heap_most;

static void *count(void *p) {
    if (p && watching) {
        heap_now += static_cast<long long>(malloc_usable_size(p));
        heap_most = std::max(heap_most, heap_now);
    }
    return p;
}
static void discount(void *p) { if (p && watching) heap_now -= static_cast<long long>(malloc_usable_size(p)); }

extern "C" {
void *__libc_malloc(size_t);
void *__libc_calloc(size_t, size_t);
void *__libc_realloc(void *, size_t);
void *__libc_memalign(size_t, size_t);
void __libc_free(void *);
void *malloc(size_t size) { return count(__libc_malloc(size)); }
void *calloc(size_t n, size_t size) { return count(__libc_calloc(n, size)); }
void *realloc(void *p, size_t size) { discount(p); return count(__libc_realloc(p, size)); }
void *memalign(size_t alignment, size_t size) { return count(__libc_memalign(alignment, size)); }
void *aligned_alloc(size_t alignment, size_t size) { return memalign(alignment, size); }
int posix_memalign(void **p, size_t alignment, size_t size) { return (*p = memalign(alignment, size)) ? 0 : ENOMEM; }
void free(void *p) { discount(p); __libc_free(p); }
}

static const size_t STACK = 4 << 20;
static const unsigned char PATTERN = 0xA5;
static unsigned char *stack_area;

template <class T> struct Job { const std::string &sort; T *array; size_t size; };

template <class T> static void *work(void *argument) {
    auto *job = static_cast<Job<T> *>(argument);
    if (!job->sort.empty()) sort_with(job->sort, job->array, job->size);
    return nullptr;
}

/* The bytes of the stack that a thread needs to sort, or to do nothing if the name is empty. */
template <class T> static size_t stack_used(const std::string &sort, T *array, size_t size) {
    std::memset(stack_area, PATTERN, STACK);
    Job<T> job{sort, array, size};
    pthread_attr_t attributes;
    pthread_t thread;
    pthread_attr_init(&attributes);
    if (pthread_attr_setstack(&attributes, stack_area, STACK) || pthread_create(&thread, &attributes, work<T>, &job)) {
        std::fprintf(stderr, "Cannot create a thread\n");
        std::exit(1);
    }
    pthread_join(thread, nullptr);
    pthread_attr_destroy(&attributes);
    size_t unused = 0;
    while (unused < STACK && stack_area[unused] == PATTERN) unused++;
    return STACK - unused;
}

template <class T, bool rows = false> static void measure(const std::string &type, size_t size) {
    const std::vector<std::string> sorts = {"thundersort", "vqsort", "x86-simd"};
    const bool large = !std::is_same_v<T, Pair> && size * sizeof(T) > size_t{2} << 30;
    std::vector<T> input(large ? 0 : size), a(size);
    for (std::string shape : {"full-range", "bell-curve", "skewed", "clusters", "nearly-sorted", "sorted-blocks", "2-blocks", "8-blocks"}) {
        const size_t blocks = shape == "2-blocks" ? 2 : shape == "8-blocks" ? 8 : 0;
        auto fill = [&](T *values) {
            generate_values<T, rows>(blocks ? "full-range" : shape, values, size);
            for (size_t i = 0; i < blocks; i++) sort_with("vqsort", values + size * i / blocks, size * (i + 1) / blocks - size * i / blocks);
        };
        if (!large) fill(input.data());
        const size_t idle = stack_used<T>("", a.data(), size);
        for (auto &sort : sorts) {
            uint64_t before = 0;
            if constexpr (!std::is_same_v<T, Pair>) {
                if (large) fill(a.data()), before = check("", a.data(), size).sum;
            }
            if (!large) prepare(sort, input.data(), a.data(), size);
            heap_now = heap_most = 0;
            watching = true;
            size_t stack = stack_used(sort, a.data(), size);
            watching = false;
            if (!large) before = check("", input.data(), size).sum;
            demand_right(sort, before, a.data(), size);
            std::printf("%s,%zu,%s,%s,%.1f\n", type.c_str(), size, shape.c_str(), sort.c_str(), (static_cast<double>(heap_most) + static_cast<double>(stack - idle)) / 1024);
            std::fflush(stdout);
        }
    }
}

int main(int argc, char **argv) {
    const auto types = split_names(argc > 2 ? argv[1] : "");
    const std::vector<std::string> known = {"values", "rows", "rows64", "int64", "double"};
    for (auto &type : types) if (std::find(known.begin(), known.end(), type) == known.end()) argc = 0;
    if (argc < 3 || types.empty()) {
        std::fprintf(stderr, "Usage: %s type[,type...] size [size ...], with the types values, rows, rows64, int64 and double\n", argv[0]);
        return 1;
    }
    void *area = mmap(nullptr, STACK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (area == MAP_FAILED) return 1;
    stack_area = static_cast<unsigned char *>(area);
    int nothing = 0;
    /* The first thread needs more than the others. */
    stack_used("", &nothing, 1);
    std::printf("type,values,data,sort,KB\n");
    for (auto &type : types) for (int i = 2; i < argc; i++) {
        size_t size = std::strtoull(argv[i], nullptr, 10);
        if (!size || size > UINT32_MAX) continue;
        if (type == "values") measure<int32_t>(type, size);
        else if (type == "rows") measure<int64_t, true>(type, size);
        else if (type == "rows64") measure<Pair>(type, size);
        else if (type == "int64") measure<int64_t>(type, size);
        else measure<double>(type, size);
    }
    return 0;
}
