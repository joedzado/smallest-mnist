#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

using v4f = float __attribute__((vector_size(16)));

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

static size_t read_small_file(const char* path, uint8_t* buf, size_t max_len) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "Failed to open %s\n", path);
        std::exit(1);
    }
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

static void write_small_file(const char* path, const uint8_t* buf, size_t len) {
    int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "Failed to write %s\n", path);
        std::exit(1);
    }
    size_t off = 0;
    while (off < len) {
        ssize_t n = ::write(fd, buf + off, len - off);
        if (n <= 0) { ::close(fd); std::exit(1); }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
}

static size_t utf8_to_codepoints(const uint8_t* s, size_t len, uint32_t* out, size_t max_out) {
    size_t cnt = 0;
    for (size_t i = 0; i < len && cnt < max_out;) {
        uint8_t c = s[i];
        uint32_t cp = 0;
        if (c < 0x80) { cp = c; i += 1; }
        else if ((c & 0xE0) == 0xC0) { cp = ((c & 0x1F) << 6) | (s[i+1] & 0x3F); i += 2; }
        else if ((c & 0xF0) == 0xE0) { cp = ((c & 0x0F) << 12) | ((s[i+1] & 0x3F) << 6) | (s[i+2] & 0x3F); i += 3; }
        else { cp = ((c & 0x07) << 18) | ((s[i+1] & 0x3F) << 12) | ((s[i+2] & 0x3F) << 6) | (s[i+3] & 0x3F); i += 4; }
        out[cnt++] = cp;
    }
    return cnt;
}

struct CpMap {
    uint32_t keys[512];
    uint8_t vals[512];
    uint8_t used[512];
    void clear() { std::memset(used, 0, sizeof(used)); }
    void insert(uint32_t cp, uint8_t v) {
        uint32_t h = (cp * 2654435761u) & 511u;
        while (used[h] && keys[h] != cp) h = (h + 1u) & 511u;
        keys[h] = cp;
        vals[h] = v;
        used[h] = 1;
    }
    int find(uint32_t cp) const {
        uint32_t h = (cp * 2654435761u) & 511u;
        while (used[h]) {
            if (keys[h] == cp) return vals[h];
            h = (h + 1u) & 511u;
        }
        return -1;
    }
};

static size_t encode_jelly(const uint8_t* txt, size_t txt_len, const CpMap& cp2byte, uint8_t* out, size_t max_out) {
    uint32_t cps[512];
    size_t n = utf8_to_codepoints(txt, txt_len, cps, 512);
    size_t cnt = 0;
    for (size_t i = 0; i < n && cnt < max_out; ++i) {
        if (cps[i] == '\n') { out[cnt++] = 0x7f; continue; }
        int b = cp2byte.find(cps[i]);
        if (b < 0) {
            std::fprintf(stderr, "Unknown Jelly codepoint: U+%X\n", cps[i]);
            std::exit(1);
        }
        out[cnt++] = static_cast<uint8_t>(b);
    }
    return cnt;
}

static constexpr int MAX_WEIGHTS = 108;

struct Weights {
    int n;
    alignas(16) v4f wt[MAX_WEIGHTS][3];
};

static Weights build_weights(const uint8_t* jelly, size_t len) {
    size_t p1 = len, p2 = len;
    for (size_t i = 0; i < len; ++i) {
        if (jelly[i] == 0xfe) { p1 = i; break; }
    }
    for (size_t i = p1 + 1; i < len; ++i) {
        if (jelly[i] == 0xfc) { p2 = i; break; }
    }
    if (p1 >= len || p2 >= len) {
        std::fprintf(stderr, "Could not find weight string in jelly bytes\n");
        std::exit(1);
    }
    Weights W{};
    W.n = static_cast<int>(p2 - p1 - 1);
    for (int i = 0; i < W.n; ++i) {
        uint8_t wb = jelly[p1 + 1 + i];
        float wd[12] = {};
        __uint128_t p = 1;
        for (int d = 0; d < 10; ++d) {
            p *= wb;
            wd[d] = static_cast<float>(std::sin(static_cast<double>(p)));
        }
        W.wt[i][0] = v4f{wd[0], wd[1], wd[2], wd[3]};
        W.wt[i][1] = v4f{wd[4], wd[5], wd[6], wd[7]};
        W.wt[i][2] = v4f{wd[8], wd[9], 0.0f, 0.0f};
    }
    return W;
}

static inline int argmax_scores(const Weights& W, const float* __restrict F) {
    v4f s0 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f s1 = {0.0f, 0.0f, 0.0f, 0.0f};
    v4f s2 = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n = W.n;
    for (int i = 0; i < n; ++i) {
        const float f = F[i];
        s0 += W.wt[i][0] * f;
        s1 += W.wt[i][1] * f;
        s2 += W.wt[i][2] * f;
    }
    float scores[10] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3], s2[0], s2[1]};
    int best = 0;
    float best_s = scores[0];
    for (int d = 1; d < 10; ++d) {
        if (scores[d] > best_s) { best_s = scores[d]; best = d; }
    }
    return best;
}

struct Basis4 {
    float b[6][28];
    alignas(16) v4f bt4[28];
    float bt4_hi[28];
};

static Basis4 make_basis(int rows, double divisor) {
    Basis4 B{};
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < 28; ++i)
            B.b[j][i] = static_cast<float>(std::sin(static_cast<double>((i + 1) * (j + 1)) / divisor));
    for (int i = 0; i < 28; ++i) {
        B.bt4[i] = v4f{B.b[0][i], B.b[1][i], B.b[2][i], B.b[3][i]};
        B.bt4_hi[i] = B.b[4][i];
    }
    return B;
}

struct BBox {
    int r_min, r_max, c_min, c_max;
};

static inline BBox compute_bbox(const uint8_t* __restrict img) {
    uint64_t or0 = 0, or1 = 0, or2 = 0;
    uint32_t or3 = 0;
    int r_min = 28, r_max = -1;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* p = img + r * 28;
        uint64_t a, b, c;
        uint32_t d;
        std::memcpy(&a, p, 8);
        std::memcpy(&b, p + 8, 8);
        std::memcpy(&c, p + 16, 8);
        std::memcpy(&d, p + 24, 4);
        if ((a | b | c | d) != 0) {
            if (r_min == 28) r_min = r;
            r_max = r;
            or0 |= a; or1 |= b; or2 |= c; or3 |= d;
        }
    }
    if (r_max < 0) return {28, -1, 28, -1};
    int c_min;
    if (or0) c_min = __builtin_ctzll(or0) >> 3;
    else if (or1) c_min = 8 + (__builtin_ctzll(or1) >> 3);
    else if (or2) c_min = 16 + (__builtin_ctzll(or2) >> 3);
    else c_min = 24 + (__builtin_ctz(or3) >> 3);
    int c_max;
    if (or3) c_max = 27 - (__builtin_clz(or3) >> 3);
    else if (or2) c_max = 23 - (__builtin_clzll(or2) >> 3);
    else if (or1) c_max = 15 - (__builtin_clzll(or1) >> 3);
    else c_max = 7 - (__builtin_clzll(or0) >> 3);
    return {r_min, r_max, c_min, c_max};
}

static inline void or_row_28(const uint8_t* p, uint64_t& or0, uint64_t& or1, uint64_t& or2, uint32_t& or3) {
    uint64_t a, b, c;
    uint32_t d;
    std::memcpy(&a, p, 8);
    std::memcpy(&b, p + 8, 8);
    std::memcpy(&c, p + 16, 8);
    std::memcpy(&d, p + 24, 4);
    or0 |= a; or1 |= b; or2 |= c; or3 |= d;
}

static inline void col_bounds_from_or(uint64_t or0, uint64_t or1, uint64_t or2, uint32_t or3, int& c_min, int& c_max) {
    if (or0) c_min = __builtin_ctzll(or0) >> 3;
    else if (or1) c_min = 8 + (__builtin_ctzll(or1) >> 3);
    else if (or2) c_min = 16 + (__builtin_ctzll(or2) >> 3);
    else c_min = 24 + (__builtin_ctz(or3) >> 3);
    if (or3) c_max = 27 - (__builtin_clz(or3) >> 3);
    else if (or2) c_max = 23 - (__builtin_clzll(or2) >> 3);
    else if (or1) c_max = 15 - (__builtin_clzll(or1) >> 3);
    else c_max = 7 - (__builtin_clzll(or0) >> 3);
}

static inline int mod28(int sh) {
    if (static_cast<unsigned>(sh) < 28u) return sh;
    if (sh < 0) {
        sh += 28;
        if (sh >= 0) return sh;
    } else if (sh < 56) {
        return sh - 28;
    }
    int s = sh % 28;
    return (s < 0) ? (s + 28) : s;
}

static inline bool row_is_zero(const uint8_t* r) {
    uint64_t a, b, c;
    uint32_t d;
    std::memcpy(&a, r, 8);
    std::memcpy(&b, r + 8, 8);
    std::memcpy(&c, r + 16, 8);
    std::memcpy(&d, r + 24, 4);
    return (a | b | c | d) == 0;
}

// 1) SanderGi 88B (no skew, +ƝZ+ƝµḊ_,IŒċP€, width=5, div=11, 47 weights)
static int pred_sandergi88(const uint8_t* __restrict img, const Weights& W, const Basis4& B) {
    const BBox bb = compute_bbox(img);
    if (bb.r_max < 0) return 0;
    const int j_lo = (bb.r_min > 2) ? (bb.r_min - 2) : 0;
    const int j_hi = (bb.r_max < 25) ? bb.r_max : 25;
    const int i_lo = (bb.c_min > 2) ? (bb.c_min - 2) : 0;
    const int i_hi = (bb.c_max < 25) ? bb.c_max : 25;
    const bool has_c26 = (bb.c_max >= 26);

    v4f F0[5] = {}, F1[5] = {}, F2[5] = {};
    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = img + j * 28;
        const uint8_t* r1 = r0 + 28;
        const uint8_t* r2 = r1 + 28;
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
        for (int i = i_lo; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
            const v4f bt = B.bt4[i];
            acc0 += bt * (gx * gx);
            acc1 += bt * (gx * gy);
            acc2 += bt * (gy * gy);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            const v4f bt = B.bt4[26];
            acc0 += bt * (gx * gx);
            acc1 += bt * (gx * gy);
            acc2 += bt * (gy * gy);
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            const float bj = B.b[j2][j];
            F0[j2] += acc0 * bj;
            F1[j2] += acc1 * bj;
            F2[j2] += acc2 * bj;
        }
    }
    if (bb.r_max >= 26) {
        const uint8_t* r0 = img + 26 * 28;
        const uint8_t* r1 = r0 + 28;
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0};
        for (int i = i_lo; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const v4f bt = B.bt4[i];
            acc0 += bt * (gx * gx);
            acc1 += bt * gx;
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const v4f bt = B.bt4[26];
            acc0 += bt * (gx * gx);
            acc1 += bt * gx;
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            const float bj = B.b[j2][26];
            F0[j2] += acc0 * bj;
            F1[j2] += acc1 * bj;
        }
    }
    float F[47];
    for (int j1 = 0; j1 < 3; ++j1) {
        const int base = j1 * 15;
        for (int j2 = 0; j2 < 5; ++j2) {
            F[base + j2] = F0[j2][j1];
            F[base + 5 + j2] = F1[j2][j1];
            F[base + 10 + j2] = F2[j2][j1];
        }
    }
    F[45] = F0[0][3];
    F[46] = F0[1][3];
    return argmax_scores(W, F);
}

// 2) ke_vgeniy 96B (no skew, 2-step gradients, width=5, div=11, 54 weights)
static int pred_kevgeniy96(const uint8_t* __restrict img, const Weights& W, const Basis4& B) {
    const BBox bb = compute_bbox(img);
    if (bb.r_max < 0) return 0;
    const int r_lo = (bb.r_min > 2) ? (bb.r_min - 2) : 0;
    const int r_hi = (bb.r_max < 25) ? bb.r_max : 25;
    const int c_lo = (bb.c_min > 2) ? (bb.c_min - 2) : 0;
    const int c_hi = (bb.c_max < 25) ? bb.c_max : 25;
    const bool has_c27 = (bb.c_max == 27);

    v4f F0[5] = {}, F1[5] = {}, F2[5] = {};
    for (int r = r_lo; r <= r_hi; ++r) {
        const uint8_t* r0 = img + r * 28;
        const uint8_t* r1 = r0 + 28;
        const uint8_t* r2 = r1 + 28;
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
        for (int c = c_lo; c <= c_hi; ++c) {
            const float d = static_cast<float>(static_cast<int>(r2[c + 1]) - static_cast<int>(r0[c + 1]));
            const float a = static_cast<float>(static_cast<int>(r1[c + 2]) - static_cast<int>(r1[c]));
            const v4f bt = B.bt4[c];
            acc0 += bt * (d * d);
            acc1 += bt * (d * a);
            acc2 += bt * (a * a);
        }
        if (has_c27) {
            const float d = static_cast<float>(static_cast<int>(r2[27]) - static_cast<int>(r0[27]));
            const v4f bt = B.bt4[26];
            acc0 += bt * (d * d);
            acc1 += bt * d;
        }
        for (int j1 = 0; j1 < 5; ++j1) {
            const float br = B.b[j1][r];
            F0[j1] += acc0 * br;
            F1[j1] += acc1 * br;
            F2[j1] += acc2 * br;
        }
    }
    if (bb.r_max == 27) {
        const uint8_t* r1 = img + 27 * 28;
        v4f acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
        for (int c = c_lo; c <= c_hi; ++c) {
            const float a = static_cast<float>(static_cast<int>(r1[c + 2]) - static_cast<int>(r1[c]));
            const v4f bt = B.bt4[c];
            acc1 += bt * a;
            acc2 += bt * (a * a);
        }
        for (int j1 = 0; j1 < 5; ++j1) {
            const float br = B.b[j1][26];
            F1[j1] += acc1 * br;
            F2[j1] += acc2 * br;
        }
    }
    float F[54];
    int idx = 0;
    for (int j2 = 0; j2 < 3; ++j2) {
        for (int j1 = 0; j1 < 5; ++j1) {
            F[idx++] = F0[j1][j2];
            F[idx++] = F1[j1][j2];
            F[idx++] = F2[j1][j2];
        }
    }
    for (int j1 = 0; j1 < 3; ++j1) {
        F[idx++] = F0[j1][3];
        F[idx++] = F1[j1][3];
        F[idx++] = F2[j1][3];
    }
    return argmax_scores(W, F);
}

// 3 & 4) SanderGi 126B (70 weights) & SolsticeEm73365 128B (72 weights)
static int pred_jellywide(const uint8_t* __restrict img, const Weights& W, const Basis4& B) {
    uint32_t nz = 0;
    int r_min = 28, r_max = -1;
    int32_t skew_i = 0;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* row = img + r * 28;
        if (row_is_zero(row)) continue;
        nz |= (1u << r);
        if (r_min == 28) r_min = r;
        r_max = r;
        int32_t rd = 0;
        for (int c = 0; c < 28; ++c) rd += static_cast<int32_t>(row[c]) * (c - 14);
        skew_i += rd * (r - 14);
    }
    if (r_max < 0) return 0;
    const double skew_scale = static_cast<double>(skew_i) * 1e-6;
    uint8_t Y[28][28];
    uint64_t or0 = 0, or1 = 0, or2 = 0;
    uint32_t or3 = 0;
    const int y_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int y_hi = (r_max < 25) ? (r_max + 2) : 27;
    for (int r = y_lo; r <= y_hi; ++r) {
        if (!(nz & (1u << r))) {
            std::memset(Y[r], 0, 28);
            continue;
        }
        int sh = static_cast<int>(std::floor(skew_scale * (r - 14)));
        int s = mod28(sh);
        const uint8_t* src = img + r * 28;
        if (s == 0) {
            std::memcpy(Y[r], src, 28);
        } else {
            std::memcpy(Y[r], src + s, static_cast<size_t>(28 - s));
            std::memcpy(Y[r] + (28 - s), src, static_cast<size_t>(s));
        }
        or_row_28(Y[r], or0, or1, or2, or3);
    }
    int c_min, c_max;
    col_bounds_from_or(or0, or1, or2, or3, c_min, c_max);
    const int y28 = static_cast<int>(std::floor(skew_scale * 14));
    const int y28_2 = y28 * 2;
    if (y28_2 != 0 && r_max < 25) {
        std::memset(Y[26], 0, 28);
        std::memset(Y[27], 0, 28);
    }

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const bool has_c26 = (c_max >= 26);

    v4f F0[6] = {}, F1[6] = {}, F2[6] = {};
    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = Y[j];
        const uint8_t* r1 = Y[j + 1];
        const uint8_t* r2 = Y[j + 2];
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
        for (int i = i_lo; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
            const v4f bt = B.bt4[i];
            acc0 += bt * (gx * gx);
            acc1 += bt * (gx * gy);
            acc2 += bt * (gy * gy);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            const v4f bt = B.bt4[26];
            acc0 += bt * (gx * gx);
            acc1 += bt * (gx * gy);
            acc2 += bt * (gy * gy);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = B.b[j2][j];
            F0[j2] += acc0 * bj;
            F1[j2] += acc1 * bj;
            F2[j2] += acc2 * bj;
        }
    }
    if (y28_2 != 0 || r_max >= 26) {
        const uint8_t* r0 = Y[26];
        const uint8_t* r1 = Y[27];
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
        for (int i = 0; i < 26; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>(y28_2 - (r0[i] + r0[i + 1]));
            const v4f bt = B.bt4[i];
            acc0 += bt * (gx * gx);
            acc1 += bt * (gx * gy);
            acc2 += bt * (gy * gy);
        }
        {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>(y28_2 - (r0[26] + r0[27]));
            const v4f bt = B.bt4[26];
            acc0 += bt * (gx * gx);
            acc1 += bt * (gx * gy);
            acc2 += bt * (gy * gy);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = B.b[j2][26];
            F0[j2] += acc0 * bj;
            F1[j2] += acc1 * bj;
            F2[j2] += acc2 * bj;
        }
    }
    if (y28_2 != 0 || r_max == 27) {
        const uint8_t* r0 = Y[27];
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0};
        if (r_max == 27) {
            for (int i = i_lo; i <= i_hi; ++i) {
                const float gx = static_cast<float>(static_cast<int>(r0[i + 2]) - static_cast<int>(r0[i]));
                const v4f bt = B.bt4[i];
                acc0 += bt * (gx * gx);
                acc1 += bt * gx;
            }
        }
        if (y28_2 != 0 || (r_max == 27 && has_c26)) {
            const float gx = static_cast<float>(r0[26] + r0[27] + y28_2);
            const v4f bt = B.bt4[26];
            acc0 += bt * (gx * gx);
            acc1 += bt * gx;
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = B.b[j2][27];
            F0[j2] += acc0 * bj;
            F1[j2] += acc1 * bj;
        }
    }
    float F[72];
    for (int j1 = 0; j1 < 4; ++j1) {
        const int base = j1 * 18;
        for (int j2 = 0; j2 < 6; ++j2) {
            F[base + j2] = F0[j2][j1];
            F[base + 6 + j2] = F1[j2][j1];
            F[base + 12 + j2] = F2[j2][j1];
        }
    }
    return argmax_scores(W, F);
}

// 5) _Wolfino 128B (skew / total, 2-step gradients, width=5, div=10, 64 weights)
static int pred_wolfino128(const uint8_t* __restrict img, const Weights& W, const Basis4& B) {
    uint32_t nz = 0;
    int r_min = 28, r_max = -1;
    int32_t total_i = 0;
    double skew = 0.0;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* row = img + r * 28;
        if (row_is_zero(row)) continue;
        nz |= (1u << r);
        if (r_min == 28) r_min = r;
        r_max = r;
        int32_t rs = 0, rd = 0;
        for (int c = 0; c < 28; ++c) {
            rs += row[c];
            rd += static_cast<int32_t>(row[c]) * (c - 14);
        }
        total_i += rs;
        skew += (static_cast<double>(rd) / 3.0) * (static_cast<double>(r - 14) / 3.0);
    }
    if (total_i == 0) return 0;
    const double inv_total = 1.0 / static_cast<double>(total_i);
    uint8_t Y[28][28];
    uint64_t or0 = 0, or1 = 0, or2 = 0;
    uint32_t or3 = 0;
    const int y_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int y_hi = (r_max < 25) ? (r_max + 2) : 27;
    for (int r = y_lo; r <= y_hi; ++r) {
        if (!(nz & (1u << r))) {
            std::memset(Y[r], 0, 28);
            continue;
        }
        int sh = static_cast<int>(std::floor(skew * (static_cast<double>(r - 14) / 3.0) * inv_total));
        int s = mod28(sh);
        const uint8_t* src = img + r * 28;
        if (s == 0) {
            std::memcpy(Y[r], src, 28);
        } else {
            std::memcpy(Y[r], src + s, static_cast<size_t>(28 - s));
            std::memcpy(Y[r] + (28 - s), src, static_cast<size_t>(s));
        }
        or_row_28(Y[r], or0, or1, or2, or3);
    }
    int c_min, c_max;
    col_bounds_from_or(or0, or1, or2, or3, c_min, c_max);

    const int r_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int r_hi = (r_max < 25) ? r_max : 25;
    const int c_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int c_hi = (c_max < 25) ? c_max : 25;
    const bool has_c27 = (c_max == 27);

    v4f F0_lo[4] = {}, F1_lo[4] = {}, F2_lo[4] = {};
    float F0_hi[4] = {}, F1_hi[4] = {}, F2_hi[4] = {};
    float F4_00 = 0.0f, F4_10 = 0.0f, F4_20 = 0.0f, F4_01 = 0.0f;

    for (int r = r_lo; r <= r_hi; ++r) {
        const uint8_t* r0 = Y[r];
        const uint8_t* r1 = Y[r + 1];
        const uint8_t* r2 = Y[r + 2];
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0}, acc2 = {0, 0, 0, 0};
        float acc0_h = 0.0f, acc1_h = 0.0f, acc2_h = 0.0f;
        for (int c = c_lo; c <= c_hi; ++c) {
            const float gx = static_cast<float>(static_cast<int>(r1[c + 2]) - static_cast<int>(r1[c]));
            const float gy = static_cast<float>(static_cast<int>(r2[c + 1]) - static_cast<int>(r0[c + 1]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const v4f bt = B.bt4[c];
            const float bh = B.bt4_hi[c];
            acc0 += bt * p0; acc0_h += bh * p0;
            acc1 += bt * p1; acc1_h += bh * p1;
            acc2 += bt * p2; acc2_h += bh * p2;
        }
        if (has_c27) {
            const float gy = static_cast<float>(static_cast<int>(r2[27]) - static_cast<int>(r0[27]));
            const float p2 = gy * gy;
            const v4f bt = B.bt4[26];
            const float bh = B.bt4_hi[26];
            acc1 += bt * gy; acc1_h += bh * gy;
            acc2 += bt * p2; acc2_h += bh * p2;
        }
        for (int j2 = 0; j2 < 4; ++j2) {
            const float br = B.b[j2][r];
            F0_lo[j2] += acc0 * br; F0_hi[j2] += acc0_h * br;
            F1_lo[j2] += acc1 * br; F1_hi[j2] += acc1_h * br;
            F2_lo[j2] += acc2 * br; F2_hi[j2] += acc2_h * br;
        }
        const float br4 = B.b[4][r];
        F4_00 += acc0[0] * br4;
        F4_10 += acc1[0] * br4;
        F4_20 += acc2[0] * br4;
        F4_01 += acc0[1] * br4;
    }
    if (r_max == 27) {
        const uint8_t* r1 = Y[27];
        v4f acc0 = {0, 0, 0, 0}, acc1 = {0, 0, 0, 0};
        float acc0_h = 0.0f, acc1_h = 0.0f;
        for (int c = c_lo; c <= c_hi; ++c) {
            const float gx = static_cast<float>(static_cast<int>(r1[c + 2]) - static_cast<int>(r1[c]));
            const float p0 = gx * gx;
            const v4f bt = B.bt4[c];
            const float bh = B.bt4_hi[c];
            acc0 += bt * p0; acc0_h += bh * p0;
            acc1 += bt * gx; acc1_h += bh * gx;
        }
        for (int j2 = 0; j2 < 4; ++j2) {
            const float br = B.b[j2][26];
            F0_lo[j2] += acc0 * br; F0_hi[j2] += acc0_h * br;
            F1_lo[j2] += acc1 * br; F1_hi[j2] += acc1_h * br;
        }
        const float br4 = B.b[4][26];
        F4_00 += acc0[0] * br4;
        F4_10 += acc1[0] * br4;
        F4_01 += acc0[1] * br4;
    }

    float F[64];
    int idx = 0;
    for (int j2 = 0; j2 < 4; ++j2) {
        for (int j1 = 0; j1 < 4; ++j1) {
            F[idx++] = F0_lo[j2][j1];
            F[idx++] = F1_lo[j2][j1];
            F[idx++] = F2_lo[j2][j1];
        }
        F[idx++] = F0_hi[j2];
        F[idx++] = F1_hi[j2];
        F[idx++] = F2_hi[j2];
    }
    F[60] = F4_00;
    F[61] = F4_10;
    F[62] = F4_20;
    F[63] = F4_01;
    return argmax_scores(W, F);
}

struct alignas(64) ThreadResult {
    int correct;
};

struct ModelWork {
    int img_fd;
    const uint8_t* lbls;
    uint8_t* preds;
    const Weights* W;
    const Basis4* B;
    int kind;
    int n_threads;
    ThreadResult results[16];
    alignas(64) std::atomic<int> next_chunk{0};
    alignas(64) std::atomic<int> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
};

static void run_model_worker(ModelWork& work, int tid) {
    static constexpr int CHUNK = 64;
    uint8_t buf[CHUNK * 784];
    const int fd = work.img_fd;
    const uint8_t* lbls = work.lbls;
    uint8_t* preds = work.preds;
    const Weights& W = *work.W;
    const Basis4& B = *work.B;
    const int kind = work.kind;
    int c = 0;

    for (;;) {
        const int start = work.next_chunk.fetch_add(CHUNK, std::memory_order_relaxed);
        if (start >= 10000) break;
        const int count = (start + CHUNK <= 10000) ? CHUNK : (10000 - start);
        const size_t bytes = static_cast<size_t>(count) * 784;
        const off_t file_off = 16 + static_cast<off_t>(start) * 784;
        size_t got = 0;
        while (got < bytes) {
            ssize_t n = ::pread(fd, buf + got, bytes - got, file_off + static_cast<off_t>(got));
            if (n <= 0) break;
            got += static_cast<size_t>(n);
        }
        switch (kind) {
            case 1:
                for (int i = 0; i < count; ++i) {
                    int p = pred_sandergi88(buf + i * 784, W, B);
                    preds[start + i] = static_cast<uint8_t>(p);
                    c += (p == lbls[start + i]);
                }
                break;
            case 2:
                for (int i = 0; i < count; ++i) {
                    int p = pred_kevgeniy96(buf + i * 784, W, B);
                    preds[start + i] = static_cast<uint8_t>(p);
                    c += (p == lbls[start + i]);
                }
                break;
            case 3:
                for (int i = 0; i < count; ++i) {
                    int p = pred_jellywide(buf + i * 784, W, B);
                    preds[start + i] = static_cast<uint8_t>(p);
                    c += (p == lbls[start + i]);
                }
                break;
            default:
                for (int i = 0; i < count; ++i) {
                    int p = pred_wolfino128(buf + i * 784, W, B);
                    preds[start + i] = static_cast<uint8_t>(p);
                    c += (p == lbls[start + i]);
                }
                break;
        }
    }
    work.results[tid].correct = c;
}

struct WorkerArg {
    ModelWork* work;
    int tid;
};

static void* worker_main(void* arg) {
    WorkerArg* wa = static_cast<WorkerArg*>(arg);
    ModelWork& work = *wa->work;
    const int tid = wa->tid;
    int seen_gen = 0;
    for (;;) {
        int g;
        while ((g = work.gen.load(std::memory_order_acquire)) == seen_gen) {
            if (work.stop.load(std::memory_order_relaxed)) return nullptr;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        seen_gen = g;
        run_model_worker(work, tid);
        work.done.fetch_add(1, std::memory_order_release);
    }
}

static int dispatch_model(ModelWork& work, int kind, const Weights& W, const Basis4& B, uint8_t* preds) {
    work.preds = preds;
    work.W = &W;
    work.B = &B;
    work.kind = kind;
    work.next_chunk.store(0, std::memory_order_relaxed);
    if (work.n_threads > 1) {
        work.done.store(0, std::memory_order_relaxed);
        work.gen.fetch_add(1, std::memory_order_release);
        run_model_worker(work, 0);
        const int target = work.n_threads - 1;
        while (work.done.load(std::memory_order_acquire) < target) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        int total = 0;
        for (int t = 0; t < work.n_threads; ++t) total += work.results[t].correct;
        return total;
    } else {
        run_model_worker(work, 0);
        return work.results[0].correct;
    }
}

int main(int argc, char** argv) {
    const char* base = (argc > 1) ? argv[1] : ".";
    char path[512];

    uint8_t page_buf[2048];
    std::snprintf(path, sizeof(path), "%s/top5/page.txt", base);
    size_t page_len = read_small_file(path, page_buf, sizeof(page_buf));
    uint32_t page_cps[512];
    size_t n_cps = utf8_to_codepoints(page_buf, page_len, page_cps, 512);
    CpMap cp2byte;
    cp2byte.clear();
    for (size_t i = 0; i < n_cps; ++i) cp2byte.insert(page_cps[i], static_cast<uint8_t>(i));

    const char* stems[3] = {"02_ke_vgeniy_96b", "04_solstice_128b", "05_wolfino_128b"};
    uint8_t txt_buf[1024], raw_buf[512];
    for (int i = 0; i < 3; ++i) {
        std::snprintf(path, sizeof(path), "%s/top5/%s.txt", base, stems[i]);
        size_t tlen = read_small_file(path, txt_buf, sizeof(txt_buf));
        size_t rlen = encode_jelly(txt_buf, tlen, cp2byte, raw_buf, sizeof(raw_buf));
        std::snprintf(path, sizeof(path), "%s/top5/%s.jelly", base, stems[i]);
        write_small_file(path, raw_buf, rlen);
    }

    struct Entry {
        int rank;
        const char* name;
        const char* file;
        int expected_correct;
        const char* ref_pred;
        int kind;
    };
    static const Entry entries[5] = {
        {1, "SanderGi",        "01_sandergi_88b.jelly",  9523, "MNIST-Golf/model88.jelly.pred",  1},
        {2, "ke_vgeniy",       "02_ke_vgeniy_96b.jelly", 9513, "",                               2},
        {3, "SanderGi",        "03_sandergi_126b.jelly", 9721, "MNIST-Golf/model126.jelly.pred", 3},
        {4, "SolsticeEm73365", "04_solstice_128b.jelly", 9718, "",                               3},
        {5, "_Wolfino",        "05_wolfino_128b.jelly",  9666, "",                               5},
    };

    Weights W[5];
    size_t raw_sizes[5];
    for (int m = 0; m < 5; ++m) {
        std::snprintf(path, sizeof(path), "%s/top5/%s", base, entries[m].file);
        raw_sizes[m] = read_small_file(path, raw_buf, sizeof(raw_buf));
        W[m] = build_weights(raw_buf, raw_sizes[m]);
    }

    const Basis4 B5_11 = make_basis(5, 11.0);
    const Basis4 B6_11 = make_basis(6, 11.0);
    const Basis4 B5_10 = make_basis(5, 10.0);
    const Basis4* bases[5] = {&B5_11, &B5_11, &B6_11, &B6_11, &B5_10};

    static uint8_t labels_buf[10008];
    std::snprintf(path, sizeof(path), "%s/mnist-data/t10k-labels-idx1-ubyte", base);
    read_small_file(path, labels_buf, sizeof(labels_buf));
    const uint8_t* lbl_ptr = labels_buf + 8;

    std::snprintf(path, sizeof(path), "%s/mnist-data/t10k-images-idx3-ubyte", base);
    int img_fd = ::open(path, O_RDONLY);
    if (img_fd < 0) {
        std::fprintf(stderr, "Failed to open %s\n", path);
        return 1;
    }

    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    int n_threads = (ncpu > 1) ? static_cast<int>(ncpu) : 1;
    if (n_threads > 8) n_threads = 8;

    static ModelWork work;
    work.img_fd = img_fd;
    work.lbls = lbl_ptr;
    work.n_threads = n_threads;

    pthread_t threads[16];
    WorkerArg wargs[16];
    for (int t = 1; t < n_threads; ++t) {
        wargs[t] = {&work, t};
        pthread_create(&threads[t], nullptr, worker_main, &wargs[t]);
    }

    static uint8_t preds[10000];
    static uint8_t ref_buf[10000];
    for (int m = 0; m < 5; ++m) {
        uint64_t t0 = now_ns();
        int correct = dispatch_model(work, entries[m].kind, W[m], *bases[m], preds);
        uint64_t ns = now_ns() - t0;

        const char* ref_note = "";
        if (entries[m].ref_pred[0] != '\0') {
            std::snprintf(path, sizeof(path), "%s/%s", base, entries[m].ref_pred);
            int fd = ::open(path, O_RDONLY);
            if (fd >= 0) {
                size_t got = 0;
                while (got < 10000) {
                    ssize_t n = ::read(fd, ref_buf + got, 10000 - got);
                    if (n <= 0) break;
                    got += static_cast<size_t>(n);
                }
                ::close(fd);
                ref_note = (got == 10000 && std::memcmp(ref_buf, preds, 10000) == 0)
                    ? " [10000/10000 match .pred]" : " [MISMATCH .pred]";
            }
        }
        std::printf("#%d %-16s %3zuB  %5d/10000 (%.2f%%) expected=%d  %.2fms%s\n",
            entries[m].rank, entries[m].name, raw_sizes[m],
            correct, correct / 100.0, entries[m].expected_correct,
            ns / 1e6, ref_note);
    }

    work.stop.store(true, std::memory_order_release);
    for (int t = 1; t < n_threads; ++t) pthread_join(threads[t], nullptr);
    ::close(img_fd);
    return 0;
}
