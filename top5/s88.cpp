#include "../include/sandergi88.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

static size_t read_small_file(const char* path, uint8_t* buf, size_t max_len) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) { std::fprintf(stderr, "open failed: %s\n", path); std::exit(1); }
    size_t total = 0;
    while (total < max_len) {
        ssize_t n = ::read(fd, buf + total, max_len - total);
        if (n < 0) { ::close(fd); std::exit(1); }
        if (n == 0) break;
        total += static_cast<size_t>(n);
    }
    ::close(fd);
    return total;
}

static inline void cpu_yield() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#endif
}

struct Work {
    const uint8_t* imgs;
    uint8_t* preds;
    int n_threads;
    alignas(64) std::atomic<int> next_chunk{0};
    alignas(64) std::atomic<int> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
};

static void run_worker(Work& work) {
    static constexpr int CHUNK = 64;
    const uint8_t* imgs = work.imgs;
    uint8_t* preds = work.preds;
    for (;;) {
        const int start = work.next_chunk.fetch_add(CHUNK, std::memory_order_relaxed);
        if (start >= 10000) break;
        const int end = (start + CHUNK <= 10000) ? (start + CHUNK) : 10000;
        for (int i = start; i < end; ++i) {
            preds[i] = static_cast<uint8_t>(mnist::s88::predict(imgs + static_cast<size_t>(i) * 784));
        }
    }
}

static void* worker_main(void* arg) {
    Work& work = *static_cast<Work*>(arg);
    int seen_gen = 0;
    for (;;) {
        int g;
        while ((g = work.gen.load(std::memory_order_acquire)) == seen_gen) {
            if (work.stop.load(std::memory_order_relaxed)) return nullptr;
            cpu_yield();
        }
        seen_gen = g;
        run_worker(work);
        work.done.fetch_add(1, std::memory_order_release);
    }
}

static void run_pass(Work& work) {
    work.next_chunk.store(0, std::memory_order_relaxed);
    if (work.n_threads > 1) {
        work.done.store(0, std::memory_order_relaxed);
        work.gen.fetch_add(1, std::memory_order_release);
        run_worker(work);
        const int target = work.n_threads - 1;
        while (work.done.load(std::memory_order_acquire) < target) cpu_yield();
    } else {
        run_worker(work);
    }
}

static uint8_t g_preds[10000];
static Work g_work;

int main(int argc, char** argv) {
    int n_threads = 1;
    int iters = 1;
    const char* verify_path = nullptr;
    const char* base = ".";
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--threads=", 10) == 0) n_threads = std::atoi(argv[i] + 10);
        else if (std::strncmp(argv[i], "--iters=", 8) == 0) iters = std::atoi(argv[i] + 8);
        else if (std::strncmp(argv[i], "--verify=", 9) == 0) verify_path = argv[i] + 9;
        else base = argv[i];
    }
    if (n_threads <= 0) {
        long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = (ncpu > 1) ? static_cast<int>(ncpu) : 1;
    }
    if (n_threads > 16) n_threads = 16;

    char path[512];
    std::snprintf(path, sizeof(path), "%s/mnist-data/t10k-images-idx3-ubyte", base);
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return 1;
    struct stat st;
    fstat(fd, &st);
    size_t mlen = static_cast<size_t>(st.st_size);
    uint8_t* mapped = static_cast<uint8_t*>(::mmap(nullptr, mlen, PROT_READ, MAP_PRIVATE, fd, 0));
    ::madvise(mapped, mlen, MADV_SEQUENTIAL);

    g_work.imgs = mapped + 16;
    g_work.preds = g_preds;
    g_work.n_threads = n_threads;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 16384);
    pthread_t threads[16];
    for (int t = 1; t < n_threads; ++t) pthread_create(&threads[t], &attr, worker_main, &g_work);
    pthread_attr_destroy(&attr);

    if (iters > 1) run_pass(g_work);
    uint64_t t0 = now_ns();
    for (int it = 0; it < iters; ++it) run_pass(g_work);
    uint64_t elapsed = now_ns() - t0;

    g_work.stop.store(true, std::memory_order_release);
    for (int t = 1; t < n_threads; ++t) pthread_join(threads[t], nullptr);
    ::munmap(mapped, mlen);
    ::close(fd);

    if (verify_path) {
        static uint8_t golden[10000];
        if (read_small_file(verify_path, golden, 10000) != 10000) return 2;
        int diffs = 0;
        for (int i = 0; i < 10000; ++i) if (g_preds[i] != golden[i]) ++diffs;
        if (diffs != 0) {
            std::fprintf(stderr, "PARITY FAIL: %d/10000 diffs\n", diffs);
            return 1;
        }
        std::printf("PARITY OK: 10000/10000 exact match\n");
    }

    double ns_per_img = static_cast<double>(elapsed) / (static_cast<double>(iters) * 10000.0);
    std::printf("ns/img: %.2f\n", ns_per_img);
    return 0;
}
