#include "../include/sandergi88.hpp"
#include "../include/sandergi126.hpp"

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
    if (fd < 0) { std::fprintf(stderr, "Failed to open %s\n", path); std::exit(1); }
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

struct alignas(64) ThreadResult { int correct; };

struct ModelWork {
    const uint8_t* img_mmap;
    int img_fd;
    const uint8_t* lbls;
    uint8_t* preds;
    int kind;
    int n_threads;
    ThreadResult results[16];
    alignas(64) std::atomic<int> next_chunk{0};
    alignas(64) std::atomic<int> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
};

[[gnu::noinline]]
static int run_pread_chunk(int fd, int start, int count, int kind,
                           const uint8_t* lbls, uint8_t* preds) {
    uint8_t buf[64 * 784];
    const size_t bytes = static_cast<size_t>(count) * 784;
    const off_t file_off = 16 + static_cast<off_t>(start) * 784;
    size_t got = 0;
    while (got < bytes) {
        ssize_t n = ::pread(fd, buf + got, bytes - got, file_off + static_cast<off_t>(got));
        if (n <= 0) break;
        got += static_cast<size_t>(n);
    }
    int c = 0;
    if (kind == 1) {
        for (int i = 0; i < count; ++i) {
            int p = mnist::s88::predict(buf + i * 784);
            preds[start + i] = static_cast<uint8_t>(p);
            c += (p == lbls[start + i]);
        }
    } else {
        for (int i = 0; i < count; ++i) {
            int p = mnist::s126::predict(buf + i * 784);
            preds[start + i] = static_cast<uint8_t>(p);
            c += (p == lbls[start + i]);
        }
    }
    return c;
}

static void run_worker(ModelWork& work, int tid) {
    static constexpr int CHUNK = 64;
    const uint8_t* img_mmap = work.img_mmap;
    const int fd = work.img_fd;
    const uint8_t* lbls = work.lbls;
    uint8_t* preds = work.preds;
    const int kind = work.kind;
    int c = 0;
    for (;;) {
        const int start = work.next_chunk.fetch_add(CHUNK, std::memory_order_relaxed);
        if (start >= 10000) break;
        const int count = (start + CHUNK <= 10000) ? CHUNK : (10000 - start);
        if (img_mmap) {
            const uint8_t* ptr = img_mmap + static_cast<size_t>(start) * 784;
            if (kind == 1) {
                for (int i = 0; i < count; ++i) {
                    int p = mnist::s88::predict(ptr + i * 784);
                    preds[start + i] = static_cast<uint8_t>(p);
                    c += (p == lbls[start + i]);
                }
            } else {
                for (int i = 0; i < count; ++i) {
                    int p = mnist::s126::predict(ptr + i * 784);
                    preds[start + i] = static_cast<uint8_t>(p);
                    c += (p == lbls[start + i]);
                }
            }
        } else {
            c += run_pread_chunk(fd, start, count, kind, lbls, preds);
        }
    }
    work.results[tid].correct = c;
}

struct WorkerArg { ModelWork* work; int tid; };

static void* worker_main(void* arg) {
    WorkerArg* wa = static_cast<WorkerArg*>(arg);
    ModelWork& work = *wa->work;
    const int tid = wa->tid;
    int seen_gen = 0;
    for (;;) {
        int g;
        while ((g = work.gen.load(std::memory_order_acquire)) == seen_gen) {
            if (work.stop.load(std::memory_order_relaxed)) return nullptr;
            cpu_yield();
        }
        seen_gen = g;
        run_worker(work, tid);
        work.done.fetch_add(1, std::memory_order_release);
    }
}

static int dispatch(ModelWork& work, int kind, uint8_t* preds) {
    work.preds = preds;
    work.kind = kind;
    work.next_chunk.store(0, std::memory_order_relaxed);
    if (work.n_threads > 1) {
        work.done.store(0, std::memory_order_relaxed);
        work.gen.fetch_add(1, std::memory_order_release);
        run_worker(work, 0);
        const int target = work.n_threads - 1;
        while (work.done.load(std::memory_order_acquire) < target) cpu_yield();
        int total = 0;
        for (int t = 0; t < work.n_threads; ++t) total += work.results[t].correct;
        return total;
    } else {
        run_worker(work, 0);
        return work.results[0].correct;
    }
}

static uint8_t g_labels_buf[10008];
static uint8_t g_preds1[10000], g_preds3[10000];
static ModelWork g_work;

int main(int argc, char** argv) {
    bool use_mmap = true;
    int req_threads = 0;
    const char* verify_path = nullptr;
    const char* base = ".";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pread") == 0) use_mmap = false;
        else if (std::strcmp(argv[i], "--mmap") == 0) use_mmap = true;
        else if (std::strncmp(argv[i], "--threads=", 10) == 0) req_threads = std::atoi(argv[i] + 10);
        else if (std::strncmp(argv[i], "--verify=", 9) == 0) verify_path = argv[i] + 9;
        else base = argv[i];
    }

    char path[512];
    std::snprintf(path, sizeof(path), "%s/mnist-data/t10k-labels-idx1-ubyte", base);
    read_small_file(path, g_labels_buf, sizeof(g_labels_buf));
    const uint8_t* lbl_ptr = g_labels_buf + 8;

    std::snprintf(path, sizeof(path), "%s/mnist-data/t10k-images-idx3-ubyte", base);
    int img_fd = ::open(path, O_RDONLY);
    if (img_fd < 0) return 1;

    uint8_t* mapped = nullptr;
    size_t mapped_len = 0;
    if (use_mmap) {
        struct stat st;
        fstat(img_fd, &st);
        mapped_len = static_cast<size_t>(st.st_size);
        mapped = static_cast<uint8_t*>(::mmap(nullptr, mapped_len, PROT_READ, MAP_PRIVATE, img_fd, 0));
        ::madvise(mapped, mapped_len, MADV_SEQUENTIAL);
    }

    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    int n_threads = req_threads > 0 ? req_threads : ((ncpu > 1) ? static_cast<int>(ncpu) : 1);
    if (n_threads > 16) n_threads = 16;

    g_work.img_mmap = mapped ? (mapped + 16) : nullptr;
    g_work.img_fd = img_fd;
    g_work.lbls = lbl_ptr;
    g_work.n_threads = n_threads;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, use_mmap ? 16384 : 131072);
    pthread_t threads[16];
    WorkerArg wargs[16];
    for (int t = 1; t < n_threads; ++t) {
        wargs[t] = {&g_work, t};
        pthread_create(&threads[t], &attr, worker_main, &wargs[t]);
    }
    pthread_attr_destroy(&attr);

    uint64_t best1 = ~0ULL, best3 = ~0ULL;
    int c1 = 0, c3 = 0;
    for (int iter = 0; iter < 10; ++iter) {
        uint64_t t0 = now_ns();
        c1 = dispatch(g_work, 1, g_preds1);
        uint64_t d1 = now_ns() - t0;
        if (d1 < best1) best1 = d1;

        uint64_t t1 = now_ns();
        c3 = dispatch(g_work, 3, g_preds3);
        uint64_t d3 = now_ns() - t1;
        if (d3 < best3) best3 = d3;
    }

    g_work.stop.store(true, std::memory_order_release);
    for (int t = 1; t < n_threads; ++t) pthread_join(threads[t], nullptr);
    if (mapped) ::munmap(mapped, mapped_len);
    ::close(img_fd);

    std::printf("#1 SanderGi  88B  %5d/10000 (%.2f%%)  %.3fms  (%.1fM img/s, %s, %dT)\n",
        c1, c1 / 100.0, best1 / 1e6, 10000.0 / (best1 / 1e3), use_mmap ? "mmap" : "pread", n_threads);
    std::printf("#3 SanderGi 126B  %5d/10000 (%.2f%%)  %.3fms  (%.1fM img/s, %s, %dT)\n",
        c3, c3 / 100.0, best3 / 1e6, 10000.0 / (best3 / 1e3), use_mmap ? "mmap" : "pread", n_threads);

    if (verify_path) {
        static uint8_t ref[50000];
        size_t got = read_small_file(verify_path, ref, sizeof(ref));
        if (got != 50000 && got != 20000) {
            std::fprintf(stderr, "PARITY FAIL: bad ref file (%zu bytes)\n", got);
            return 1;
        }
        const uint8_t* ref1 = ref;
        const uint8_t* ref3 = (got == 50000) ? (ref + 20000) : (ref + 10000);
        int d1 = 0, d3 = 0;
        for (int i = 0; i < 10000; ++i) {
            d1 += (g_preds1[i] != ref1[i]);
            d3 += (g_preds3[i] != ref3[i]);
        }
        if (d1 != 0 || d3 != 0) {
            std::fprintf(stderr, "PARITY FAIL: #1 diffs=%d #3 diffs=%d\n", d1, d3);
            return 1;
        }
        std::printf("PARITY OK: 20000/20000 exact match (#1 + #3)\n");
    }
    return 0;
}
