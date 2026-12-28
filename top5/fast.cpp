#include <atomic>
#include <cmath>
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

#if defined(__aarch64__) && __has_include(<arm_neon.h>)
#include <arm_neon.h>
#define HAVE_NEON 1
#else
#define HAVE_NEON 0
#endif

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

static constexpr int MAX_WEIGHTS = 72;

struct alignas(64) Weights {
    int n;
    int n4;
    alignas(16) float wt[MAX_WEIGHTS][12];
};

static Weights build_weights(const uint8_t* jelly, size_t len) {
    size_t p1 = len, p2 = len;
    for (size_t i = 0; i < len; ++i) if (jelly[i] == 0xfe) { p1 = i; break; }
    for (size_t i = p1 + 1; i < len; ++i) if (jelly[i] == 0xfc) { p2 = i; break; }
    if (p1 >= len || p2 >= len) std::exit(1);
    Weights W{};
    W.n = static_cast<int>(p2 - p1 - 1);
    W.n4 = (W.n + 3) & ~3;
    for (int i = 0; i < W.n; ++i) {
        uint8_t wb = jelly[p1 + 1 + i];
        __uint128_t p = 1;
        for (int d = 0; d < 10; ++d) {
            p *= wb;
            W.wt[i][d] = static_cast<float>(std::sin(static_cast<double>(p)));
        }
        W.wt[i][10] = 0.0f;
        W.wt[i][11] = 0.0f;
    }
    return W;
}

struct alignas(64) Basis {
    float b[6][28];
    alignas(16) float bt4[28][4];
    alignas(16) uint8_t shift_lo[28][16];
    alignas(16) uint8_t shift_hi[28][16];
};

static Basis make_basis(int rows, double divisor) {
    Basis B{};
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < 28; ++i)
            B.b[j][i] = static_cast<float>(std::sin(static_cast<double>((i + 1) * (j + 1)) / divisor));
    for (int i = 0; i < 28; ++i) {
        B.bt4[i][0] = B.b[0][i];
        B.bt4[i][1] = B.b[1][i];
        B.bt4[i][2] = B.b[2][i];
        B.bt4[i][3] = B.b[3][i];
    }
    for (int s = 0; s < 28; ++s) {
        for (int c = 0; c < 16; ++c) B.shift_lo[s][c] = static_cast<uint8_t>((c + s) % 28);
        for (int c = 0; c < 12; ++c) B.shift_hi[s][c] = static_cast<uint8_t>((c + 16 + s) % 28);
        for (int c = 12; c < 16; ++c) B.shift_hi[s][c] = 0xff; // >=32 -> 0 in vqtbl2q_u8
    }
    return B;
}

static inline int mod28(int sh) {
    if (static_cast<unsigned>(sh) < 28u) return sh;
    if (sh < 0) { sh += 28; if (sh >= 0) return sh; }
    else if (sh < 56) return sh - 28;
    int s = sh % 28;
    return (s < 0) ? (s + 28) : s;
}

#if HAVE_NEON

static inline void col_bounds_from_neon(uint8x16_t or_lo, uint8x16_t or_hi, int& c_min, int& c_max) {
    uint64_t or0 = vgetq_lane_u64(vreinterpretq_u64_u8(or_lo), 0);
    uint64_t or1 = vgetq_lane_u64(vreinterpretq_u64_u8(or_lo), 1);
    uint64_t or2 = vgetq_lane_u64(vreinterpretq_u64_u8(or_hi), 0);
    uint32_t or3 = vgetq_lane_u32(vreinterpretq_u32_u8(or_hi), 2);
    if (or0) c_min = __builtin_ctzll(or0) >> 3;
    else if (or1) c_min = 8 + (__builtin_ctzll(or1) >> 3);
    else if (or2) c_min = 16 + (__builtin_ctzll(or2) >> 3);
    else c_min = 24 + (__builtin_ctz(or3) >> 3);
    if (or3) c_max = 27 - (__builtin_clz(or3) >> 3);
    else if (or2) c_max = 23 - (__builtin_clzll(or2) >> 3);
    else if (or1) c_max = 15 - (__builtin_clzll(or1) >> 3);
    else c_max = 7 - (__builtin_clzll(or0) >> 3);
}

static inline int argmax_scores_neon(const Weights& __restrict W, const float* __restrict F) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    const int n4 = W.n4;
    for (int i = 0; i < n4; i += 4) {
        float32x4_t fv = vld1q_f32(F + i);
        const float* w0 = W.wt[i + 0];
        const float* w1 = W.wt[i + 1];
        const float* w2 = W.wt[i + 2];
        const float* w3 = W.wt[i + 3];
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(w0 + 0), fv, 0);
        s1 = vfmaq_laneq_f32(s1, vld1q_f32(w0 + 4), fv, 0);
        s2 = vfmaq_laneq_f32(s2, vld1q_f32(w0 + 8), fv, 0);

        s0 = vfmaq_laneq_f32(s0, vld1q_f32(w1 + 0), fv, 1);
        s1 = vfmaq_laneq_f32(s1, vld1q_f32(w1 + 4), fv, 1);
        s2 = vfmaq_laneq_f32(s2, vld1q_f32(w1 + 8), fv, 1);

        s0 = vfmaq_laneq_f32(s0, vld1q_f32(w2 + 0), fv, 2);
        s1 = vfmaq_laneq_f32(s1, vld1q_f32(w2 + 4), fv, 2);
        s2 = vfmaq_laneq_f32(s2, vld1q_f32(w2 + 8), fv, 2);

        s0 = vfmaq_laneq_f32(s0, vld1q_f32(w3 + 0), fv, 3);
        s1 = vfmaq_laneq_f32(s1, vld1q_f32(w3 + 4), fv, 3);
        s2 = vfmaq_laneq_f32(s2, vld1q_f32(w3 + 8), fv, 3);
    }
    alignas(16) float sc[12];
    vst1q_f32(sc + 0, s0);
    vst1q_f32(sc + 4, s1);
    vst1q_f32(sc + 8, s2);
    int best = 0;
    float best_s = sc[0];
    for (int d = 1; d < 10; ++d) {
        if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    }
    return best;
}

static inline void compute_bbox_neon(const uint8_t* __restrict img,
                                     int& r_min, int& r_max, int& c_min, int& c_max) {
    static constexpr uint8_t kMask12[16] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00
    };
    const uint8x16_t mask12 = vld1q_u8(kMask12);
    uint8x16_t or_lo = vdupq_n_u8(0);
    uint8x16_t or_hi = vdupq_n_u8(0);
    r_min = 28;
    r_max = -1;
    for (int r = 0; r < 27; ++r) {
        const uint8_t* p = img + r * 28;
        uint8x16_t lo = vld1q_u8(p);
        uint8x16_t hi = vandq_u8(vld1q_u8(p + 16), mask12);
        if (vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(lo, hi))) != 0) {
            if (r_min == 28) r_min = r;
            r_max = r;
            or_lo = vorrq_u8(or_lo, lo);
            or_hi = vorrq_u8(or_hi, hi);
        }
    }
    // r == 27: safe 12-byte tail load
    {
        const uint8_t* p = img + 27 * 28;
        uint8x16_t lo = vld1q_u8(p);
        uint8_t tail[16] = {};
        std::memcpy(tail, p + 16, 12);
        uint8x16_t hi = vld1q_u8(tail);
        if (vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(lo, hi))) != 0) {
            if (r_min == 28) r_min = 27;
            r_max = 27;
            or_lo = vorrq_u8(or_lo, lo);
            or_hi = vorrq_u8(or_hi, hi);
        }
    }
    if (r_max < 0) { c_min = 28; c_max = -1; return; }
    col_bounds_from_neon(or_lo, or_hi, c_min, c_max);
}

// #1 SanderGi 88B: 4-column NEON SIMD + 2D bounding box + active-weight pruning
static int pred_sandergi88(const uint8_t* __restrict img, const Weights& __restrict W, const Basis& __restrict B) {
    int r_min, r_max, c_min, c_max;
    compute_bbox_neon(img, r_min, r_max, c_min, c_max);
    if (r_max < 0) return 0;

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const int i_vec_end = i_hi - 3;
    const bool has_c26 = (c_max >= 26);

    float32x4_t F0[5], F1[5], F2[5];
    for (int k = 0; k < 5; ++k) {
        F0[k] = vdupq_n_f32(0.0f);
        F1[k] = vdupq_n_f32(0.0f);
        F2[k] = vdupq_n_f32(0.0f);
    }

    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = img + j * 28;
        const uint8_t* r1 = r0 + 28;
        const uint8_t* r2 = r1 + 28;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);

        int i = i_lo;
        for (; i <= i_vec_end; i += 4) {
            int16x8_t s0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + i)));
            int16x8_t s1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + i)));
            int16x8_t s2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + i)));

            int16x8_t z1 = vaddq_s16(s0, s1);
            int16x4_t gx = vsub_s16(vget_low_s16(vextq_s16(z1, z1, 2)), vget_low_s16(z1));
            int16x8_t d20 = vsubq_s16(s2, s0);
            int16x4_t gy = vadd_s16(vget_low_s16(d20), vget_low_s16(vextq_s16(d20, d20, 1)));

            float32x4_t p0 = vcvtq_f32_s32(vmull_s16(gx, gx));
            float32x4_t p1 = vcvtq_f32_s32(vmull_s16(gx, gy));
            float32x4_t p2 = vcvtq_f32_s32(vmull_s16(gy, gy));

            float32x4_t b0 = vld1q_f32(B.bt4[i + 0]);
            float32x4_t b1 = vld1q_f32(B.bt4[i + 1]);
            float32x4_t b2 = vld1q_f32(B.bt4[i + 2]);
            float32x4_t b3 = vld1q_f32(B.bt4[i + 3]);

            acc0 = vfmaq_laneq_f32(acc0, b0, p0, 0);
            acc1 = vfmaq_laneq_f32(acc1, b0, p1, 0);
            acc2 = vfmaq_laneq_f32(acc2, b0, p2, 0);

            acc0 = vfmaq_laneq_f32(acc0, b1, p0, 1);
            acc1 = vfmaq_laneq_f32(acc1, b1, p1, 1);
            acc2 = vfmaq_laneq_f32(acc2, b1, p2, 1);

            acc0 = vfmaq_laneq_f32(acc0, b2, p0, 2);
            acc1 = vfmaq_laneq_f32(acc1, b2, p1, 2);
            acc2 = vfmaq_laneq_f32(acc2, b2, p2, 2);

            acc0 = vfmaq_laneq_f32(acc0, b3, p0, 3);
            acc1 = vfmaq_laneq_f32(acc1, b3, p1, 3);
            acc2 = vfmaq_laneq_f32(acc2, b3, p2, 3);
        }
        for (; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
            float32x4_t bt = vld1q_f32(B.bt4[i]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx * gy);
            acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx * gy);
            acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            const float bj = B.b[j2][j];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
            F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
        }
    }
    if (r_max >= 26) {
        const uint8_t* r0 = img + 26 * 28;
        const uint8_t* r1 = r0 + 28;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        for (int i = i_lo; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            float32x4_t bt = vld1q_f32(B.bt4[i]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx);
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            const float bj = B.b[j2][26];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
        }
    }

    alignas(16) float f0[5][4], f1[5][4], f2[5][4];
    for (int j2 = 0; j2 < 5; ++j2) {
        vst1q_f32(f0[j2], F0[j2]);
        vst1q_f32(f1[j2], F1[j2]);
        vst1q_f32(f2[j2], F2[j2]);
    }
    alignas(16) float F[48] = {};
    for (int j1 = 0; j1 < 3; ++j1) {
        const int base = j1 * 15;
        for (int j2 = 0; j2 < 5; ++j2) {
            F[base + j2] = f0[j2][j1];
            F[base + 5 + j2] = f1[j2][j1];
            F[base + 10 + j2] = f2[j2][j1];
        }
    }
    F[45] = f0[0][3];
    F[46] = f0[1][3];
    return argmax_scores_neon(W, F);
}

// #3 SanderGi 126B: NEON skew + zero-copy vqtbl2q_u8 shift + 4-column NEON SIMD + 2D bbox
static int pred_sandergi126(const uint8_t* __restrict img, const Weights& __restrict W, const Basis& __restrict B) {
    static constexpr int16_t kColW0[8] = {-14, -13, -12, -11, -10, -9, -8, -7};
    static constexpr int16_t kColW1[8] = {-6, -5, -4, -3, -2, -1, 0, 1};
    static constexpr int16_t kColW2[8] = {2, 3, 4, 5, 6, 7, 8, 9};
    static constexpr uint8_t kMask12[16] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00
    };
    const int16x8_t cw0 = vld1q_s16(kColW0);
    const int16x8_t cw1 = vld1q_s16(kColW1);
    const int16x8_t cw2 = vld1q_s16(kColW2);
    const uint8x16_t mask12 = vld1q_u8(kMask12);

    uint32_t nz = 0;
    int r_min = 28, r_max = -1;
    int32_t skew_i = 0;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* p = img + r * 28;
        uint8x16_t lo = vld1q_u8(p);
        uint8x16_t hi;
        if (r < 27) {
            hi = vandq_u8(vld1q_u8(p + 16), mask12);
        } else {
            uint8_t tail[16] = {};
            std::memcpy(tail, p + 16, 12);
            hi = vld1q_u8(tail);
        }
        if (vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(lo, hi))) == 0) continue;
        nz |= (1u << r);
        if (r_min == 28) r_min = r;
        r_max = r;

        int16x8_t v0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo)));
        int16x8_t v1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo)));
        int16x8_t v2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi)));
        int16x8_t sum = vmulq_s16(v0, cw0);
        sum = vmlaq_s16(sum, v1, cw1);
        sum = vmlaq_s16(sum, v2, cw2);
        int32_t rd = vaddlvq_s16(sum);
        rd += static_cast<int32_t>(p[24]) * 10 + static_cast<int32_t>(p[25]) * 11
            + static_cast<int32_t>(p[26]) * 12 + static_cast<int32_t>(p[27]) * 13;
        skew_i += rd * (r - 14);
    }
    if (r_max < 0) return 0;

    const double skew_scale = static_cast<double>(skew_i) * 1e-6;
    alignas(16) uint8_t Y[28][32];
    uint8x16_t or_lo = vdupq_n_u8(0);
    uint8x16_t or_hi = vdupq_n_u8(0);
    const int y_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int y_hi = (r_max < 25) ? (r_max + 2) : 27;
    for (int r = y_lo; r <= y_hi; ++r) {
        if (!(nz & (1u << r))) {
            vst1q_u8(Y[r] + 0, vdupq_n_u8(0));
            vst1q_u8(Y[r] + 16, vdupq_n_u8(0));
            continue;
        }
        const int s = mod28(static_cast<int>(std::floor(skew_scale * (r - 14))));
        const uint8_t* src = img + r * 28;
        uint8x16x2_t tbl;
        tbl.val[0] = vld1q_u8(src);
        if (r < 27) {
            tbl.val[1] = vld1q_u8(src + 16);
        } else {
            uint8_t tail[16] = {};
            std::memcpy(tail, src + 16, 12);
            tbl.val[1] = vld1q_u8(tail);
        }
        uint8x16_t lo = vqtbl2q_u8(tbl, vld1q_u8(B.shift_lo[s]));
        uint8x16_t hi = vqtbl2q_u8(tbl, vld1q_u8(B.shift_hi[s]));
        vst1q_u8(Y[r] + 0, lo);
        vst1q_u8(Y[r] + 16, hi);
        or_lo = vorrq_u8(or_lo, lo);
        or_hi = vorrq_u8(or_hi, hi);
    }

    int c_min, c_max;
    col_bounds_from_neon(or_lo, or_hi, c_min, c_max);

    const int y28 = static_cast<int>(std::floor(skew_scale * 14));
    const int y28_2 = y28 * 2;
    if (y28_2 != 0 && r_max < 25) {
        vst1q_u8(Y[26] + 0, vdupq_n_u8(0));
        vst1q_u8(Y[26] + 16, vdupq_n_u8(0));
        vst1q_u8(Y[27] + 0, vdupq_n_u8(0));
        vst1q_u8(Y[27] + 16, vdupq_n_u8(0));
    }

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const int i_vec_end = i_hi - 3;
    const bool has_c26 = (c_max >= 26);

    float32x4_t F0[6], F1[6], F2[6];
    for (int k = 0; k < 6; ++k) {
        F0[k] = vdupq_n_f32(0.0f);
        F1[k] = vdupq_n_f32(0.0f);
        F2[k] = vdupq_n_f32(0.0f);
    }

    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = Y[j];
        const uint8_t* r1 = Y[j + 1];
        const uint8_t* r2 = Y[j + 2];
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);

        int i = i_lo;
        for (; i <= i_vec_end; i += 4) {
            int16x8_t s0 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + i)));
            int16x8_t s1 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + i)));
            int16x8_t s2 = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + i)));

            int16x8_t z1 = vaddq_s16(s0, s1);
            int16x4_t gx = vsub_s16(vget_low_s16(vextq_s16(z1, z1, 2)), vget_low_s16(z1));
            int16x8_t d20 = vsubq_s16(s2, s0);
            int16x4_t gy = vadd_s16(vget_low_s16(d20), vget_low_s16(vextq_s16(d20, d20, 1)));

            float32x4_t p0 = vcvtq_f32_s32(vmull_s16(gx, gx));
            float32x4_t p1 = vcvtq_f32_s32(vmull_s16(gx, gy));
            float32x4_t p2 = vcvtq_f32_s32(vmull_s16(gy, gy));

            float32x4_t b0 = vld1q_f32(B.bt4[i + 0]);
            float32x4_t b1 = vld1q_f32(B.bt4[i + 1]);
            float32x4_t b2 = vld1q_f32(B.bt4[i + 2]);
            float32x4_t b3 = vld1q_f32(B.bt4[i + 3]);

            acc0 = vfmaq_laneq_f32(acc0, b0, p0, 0);
            acc1 = vfmaq_laneq_f32(acc1, b0, p1, 0);
            acc2 = vfmaq_laneq_f32(acc2, b0, p2, 0);

            acc0 = vfmaq_laneq_f32(acc0, b1, p0, 1);
            acc1 = vfmaq_laneq_f32(acc1, b1, p1, 1);
            acc2 = vfmaq_laneq_f32(acc2, b1, p2, 1);

            acc0 = vfmaq_laneq_f32(acc0, b2, p0, 2);
            acc1 = vfmaq_laneq_f32(acc1, b2, p1, 2);
            acc2 = vfmaq_laneq_f32(acc2, b2, p2, 2);

            acc0 = vfmaq_laneq_f32(acc0, b3, p0, 3);
            acc1 = vfmaq_laneq_f32(acc1, b3, p1, 3);
            acc2 = vfmaq_laneq_f32(acc2, b3, p2, 3);
        }
        for (; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
            float32x4_t bt = vld1q_f32(B.bt4[i]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx * gy);
            acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx * gy);
            acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = B.b[j2][j];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
            F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
        }
    }
    if (y28_2 != 0 || r_max >= 26) {
        const uint8_t* r0 = Y[26];
        const uint8_t* r1 = Y[27];
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 26; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>(y28_2 - (r0[i] + r0[i + 1]));
            float32x4_t bt = vld1q_f32(B.bt4[i]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx * gy);
            acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>(y28_2 - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx * gy);
            acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = B.b[j2][26];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
            F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
        }
    }
    if (y28_2 != 0 || r_max == 27) {
        const uint8_t* r0 = Y[27];
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        if (r_max == 27) {
            for (int i = i_lo; i <= i_hi; ++i) {
                const float gx = static_cast<float>(static_cast<int>(r0[i + 2]) - static_cast<int>(r0[i]));
                float32x4_t bt = vld1q_f32(B.bt4[i]);
                acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
                acc1 = vfmaq_n_f32(acc1, bt, gx);
            }
        }
        if (y28_2 != 0 || (r_max == 27 && has_c26)) {
            const float gx = static_cast<float>(r0[26] + r0[27] + y28_2);
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = B.b[j2][27];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
        }
    }

    alignas(16) float f0[6][4], f1[6][4], f2[6][4];
    for (int j2 = 0; j2 < 6; ++j2) {
        vst1q_f32(f0[j2], F0[j2]);
        vst1q_f32(f1[j2], F1[j2]);
        vst1q_f32(f2[j2], F2[j2]);
    }
    alignas(16) float F[72];
    for (int j1 = 0; j1 < 4; ++j1) {
        const int base = j1 * 18;
        for (int j2 = 0; j2 < 6; ++j2) {
            F[base + j2] = f0[j2][j1];
            F[base + 6 + j2] = f1[j2][j1];
            F[base + 12 + j2] = f2[j2][j1];
        }
    }
    return argmax_scores_neon(W, F);
}

#else
#error "top5/fast.cpp requires ARM64 NEON (<arm_neon.h>); compile with clang++ -std=c++23 -O3 -mcpu=native"
#endif

struct alignas(64) ThreadResult { int correct; };

struct ModelWork {
    const uint8_t* img_mmap;
    int img_fd;
    const uint8_t* lbls;
    uint8_t* preds;
    const Weights* W;
    const Basis* B;
    int kind;
    int n_threads;
    ThreadResult results[16];
    alignas(64) std::atomic<int> next_chunk{0};
    alignas(64) std::atomic<int> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
};

static void run_worker(ModelWork& work, int tid) {
    static constexpr int CHUNK = 128;
    uint8_t buf[CHUNK * 784];
    const uint8_t* img_mmap = work.img_mmap;
    const int fd = work.img_fd;
    const uint8_t* lbls = work.lbls;
    uint8_t* preds = work.preds;
    const Weights& W = *work.W;
    const Basis& B = *work.B;
    const int kind = work.kind;
    int c = 0;
    for (;;) {
        const int start = work.next_chunk.fetch_add(CHUNK, std::memory_order_relaxed);
        if (start >= 10000) break;
        const int count = (start + CHUNK <= 10000) ? CHUNK : (10000 - start);
        const uint8_t* ptr;
        if (img_mmap) {
            ptr = img_mmap + static_cast<size_t>(start) * 784;
        } else {
            const size_t bytes = static_cast<size_t>(count) * 784;
            const off_t file_off = 16 + static_cast<off_t>(start) * 784;
            size_t got = 0;
            while (got < bytes) {
                ssize_t n = ::pread(fd, buf + got, bytes - got, file_off + static_cast<off_t>(got));
                if (n <= 0) break;
                got += static_cast<size_t>(n);
            }
            ptr = buf;
        }
        if (kind == 1) {
            for (int i = 0; i < count; ++i) {
                int p = pred_sandergi88(ptr + i * 784, W, B);
                preds[start + i] = static_cast<uint8_t>(p);
                c += (p == lbls[start + i]);
            }
        } else {
            for (int i = 0; i < count; ++i) {
                int p = pred_sandergi126(ptr + i * 784, W, B);
                preds[start + i] = static_cast<uint8_t>(p);
                c += (p == lbls[start + i]);
            }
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
            asm volatile("yield" ::: "memory");
        }
        seen_gen = g;
        run_worker(work, tid);
        work.done.fetch_add(1, std::memory_order_release);
    }
}

static int dispatch(ModelWork& work, int kind, const Weights& W, const Basis& B, uint8_t* preds) {
    work.preds = preds;
    work.W = &W;
    work.B = &B;
    work.kind = kind;
    work.next_chunk.store(0, std::memory_order_relaxed);
    if (work.n_threads > 1) {
        work.done.store(0, std::memory_order_relaxed);
        work.gen.fetch_add(1, std::memory_order_release);
        run_worker(work, 0);
        const int target = work.n_threads - 1;
        while (work.done.load(std::memory_order_acquire) < target) {
            asm volatile("yield" ::: "memory");
        }
        int total = 0;
        for (int t = 0; t < work.n_threads; ++t) total += work.results[t].correct;
        return total;
    } else {
        run_worker(work, 0);
        return work.results[0].correct;
    }
}

int main(int argc, char** argv) {
    bool use_mmap = true;
    int req_threads = 0;
    const char* base = ".";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pread") == 0) use_mmap = false;
        else if (std::strcmp(argv[i], "--mmap") == 0) use_mmap = true;
        else if (std::strncmp(argv[i], "--threads=", 10) == 0) req_threads = std::atoi(argv[i] + 10);
        else base = argv[i];
    }

    char path[512];
    uint8_t raw_buf[256];
    std::snprintf(path, sizeof(path), "%s/top5/01_sandergi_88b.jelly", base);
    size_t sz1 = read_small_file(path, raw_buf, sizeof(raw_buf));
    Weights W1 = build_weights(raw_buf, sz1);

    std::snprintf(path, sizeof(path), "%s/top5/03_sandergi_126b.jelly", base);
    size_t sz3 = read_small_file(path, raw_buf, sizeof(raw_buf));
    Weights W3 = build_weights(raw_buf, sz3);

    const Basis B5_11 = make_basis(5, 11.0);
    const Basis B6_11 = make_basis(6, 11.0);

    static uint8_t labels_buf[10008];
    std::snprintf(path, sizeof(path), "%s/mnist-data/t10k-labels-idx1-ubyte", base);
    read_small_file(path, labels_buf, sizeof(labels_buf));
    const uint8_t* lbl_ptr = labels_buf + 8;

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

    static ModelWork work;
    work.img_mmap = mapped ? (mapped + 16) : nullptr;
    work.img_fd = img_fd;
    work.lbls = lbl_ptr;
    work.n_threads = n_threads;

    pthread_t threads[16];
    WorkerArg wargs[16];
    for (int t = 1; t < n_threads; ++t) {
        wargs[t] = {&work, t};
        pthread_create(&threads[t], nullptr, worker_main, &wargs[t]);
    }

    static uint8_t preds1[10000], preds3[10000];
    uint64_t best1 = ~0ULL, best3 = ~0ULL;
    int c1 = 0, c3 = 0;
    for (int iter = 0; iter < 5; ++iter) {
        uint64_t t0 = now_ns();
        c1 = dispatch(work, 1, W1, B5_11, preds1);
        uint64_t d1 = now_ns() - t0;
        if (d1 < best1) best1 = d1;

        uint64_t t1 = now_ns();
        c3 = dispatch(work, 3, W3, B6_11, preds3);
        uint64_t d3 = now_ns() - t1;
        if (d3 < best3) best3 = d3;
    }

    work.stop.store(true, std::memory_order_release);
    for (int t = 1; t < n_threads; ++t) pthread_join(threads[t], nullptr);
    if (mapped) ::munmap(mapped, mapped_len);
    ::close(img_fd);

    std::printf("#1 SanderGi  88B  %5d/10000 (%.2f%%)  %.3fms  (%.1fM img/s, %s, %dT)\n",
        c1, c1 / 100.0, best1 / 1e6, 10000.0 / (best1 / 1e3), use_mmap ? "mmap" : "pread", n_threads);
    std::printf("#3 SanderGi 126B  %5d/10000 (%.2f%%)  %.3fms  (%.1fM img/s, %s, %dT)\n",
        c3, c3 / 100.0, best3 / 1e6, 10000.0 / (best3 / 1e3), use_mmap ? "mmap" : "pread", n_threads);
    return 0;
}
