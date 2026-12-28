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
#else
#error "top5/fast.cpp requires ARM64 NEON (<arm_neon.h>); compile with clang++ -std=c++23 -O3 -mcpu=native"
#endif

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

static constexpr uint16_t kTailMasks[8][8] = {
    {0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xffff},
};

struct alignas(64) WeightsReordered {
    alignas(16) float w0[6][4][12];
    alignas(16) float w1[6][4][12];
    alignas(16) float w2[6][4][12];
};

static WeightsReordered build_weights(const uint8_t* jelly, size_t len, int width) {
    size_t p1 = len, p2 = len;
    for (size_t i = 0; i < len; ++i) if (jelly[i] == 0xfe) { p1 = i; break; }
    for (size_t i = p1 + 1; i < len; ++i) if (jelly[i] == 0xfc) { p2 = i; break; }
    if (p1 >= len || p2 >= len) std::exit(1);
    int nw = static_cast<int>(p2 - p1 - 1);
    float raw_w[72][12] = {};
    for (int i = 0; i < nw && i < 72; ++i) {
        uint8_t wb = jelly[p1 + 1 + i];
        __uint128_t p = 1;
        for (int d = 0; d < 10; ++d) {
            p *= wb;
            raw_w[i][d] = static_cast<float>(std::sin(static_cast<double>(p)));
        }
    }
    WeightsReordered W{};
    for (int j2 = 0; j2 < width; ++j2) {
        for (int j1 = 0; j1 < 4; ++j1) {
            int i0 = (j1 * 3 + 0) * width + j2;
            int i1 = (j1 * 3 + 1) * width + j2;
            int i2 = (j1 * 3 + 2) * width + j2;
            if (i0 < nw) std::memcpy(W.w0[j2][j1], raw_w[i0], sizeof(float) * 12);
            if (i1 < nw) std::memcpy(W.w1[j2][j1], raw_w[i1], sizeof(float) * 12);
            if (i2 < nw) std::memcpy(W.w2[j2][j1], raw_w[i2], sizeof(float) * 12);
        }
    }
    return W;
}

struct alignas(64) Basis {
    alignas(16) __fp16 bcol_h[28][8];
    alignas(16) __fp16 brow_h[4][32];
    alignas(16) float bcol[28][8];
    alignas(16) float bt4[28][4];
    alignas(16) uint8_t shift_lo[28][16];
    alignas(16) uint8_t shift_hi[28][16];
};

static Basis make_basis(int rows, double divisor) {
    Basis B{};
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < 28; ++i) {
            float v = static_cast<float>(std::sin(static_cast<double>((i + 1) * (j + 1)) / divisor));
            B.bcol[i][j] = v;
            B.bcol_h[i][j] = static_cast<__fp16>(v);
            if (j < 4) {
                B.brow_h[j][i] = static_cast<__fp16>(v);
                B.bt4[i][j] = v;
            }
        }
    for (int s = 0; s < 28; ++s) {
        for (int c = 0; c < 16; ++c) B.shift_lo[s][c] = static_cast<uint8_t>((c + s) % 28);
        for (int c = 0; c < 12; ++c) B.shift_hi[s][c] = static_cast<uint8_t>((c + 16 + s) % 28);
        for (int c = 12; c < 16; ++c) B.shift_hi[s][c] = 0xff;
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

static inline bool row_nz_28(const uint8_t* __restrict p) {
    uint64_t a, b, c;
    uint32_t d;
    std::memcpy(&a, p, 8);
    std::memcpy(&b, p + 8, 8);
    std::memcpy(&c, p + 16, 8);
    std::memcpy(&d, p + 24, 4);
    return (a | b | c | d) != 0;
}

static inline void compute_bbox_neon(const uint8_t* __restrict img,
                                     int& r_min, int& r_max, int& c_min, int& c_max) {
    r_min = 0;
    while (r_min < 28 && !row_nz_28(img + r_min * 28)) ++r_min;
    if (r_min == 28) { r_max = -1; c_min = 28; c_max = -1; return; }
    r_max = 27;
    while (r_max > r_min && !row_nz_28(img + r_max * 28)) --r_max;

    static constexpr uint8_t kMask12[16] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00
    };
    const uint8x16_t mask12 = vld1q_u8(kMask12);
    uint8x16_t or_lo = vdupq_n_u8(0), or_hi = vdupq_n_u8(0);
    const int r_safe = (r_max < 27) ? r_max : 26;
    for (int r = r_min; r <= r_safe; ++r) {
        const uint8_t* p = img + r * 28;
        or_lo = vorrq_u8(or_lo, vld1q_u8(p));
        or_hi = vorrq_u8(or_hi, vld1q_u8(p + 16));
    }
    or_hi = vandq_u8(or_hi, mask12);
    if (__builtin_expect(r_max == 27, 0)) {
        const uint8_t* p = img + 27 * 28;
        or_lo = vorrq_u8(or_lo, vld1q_u8(p));
        uint8_t tail[16] = {};
        std::memcpy(tail, p + 16, 12);
        or_hi = vorrq_u8(or_hi, vld1q_u8(tail));
    }
    col_bounds_from_neon(or_lo, or_hi, c_min, c_max);
}

#define SCORE_LANE_INTO(sa, sb, sc, fv, lane, wptr) \
    sa = vfmaq_laneq_f32(sa, vld1q_f32((wptr) + 0), (fv), (lane)); \
    sb = vfmaq_laneq_f32(sb, vld1q_f32((wptr) + 4), (fv), (lane)); \
    sc = vfmaq_laneq_f32(sc, vld1q_f32((wptr) + 8), (fv), (lane));

template <bool First>
static inline void accum_strip_4(float32x4_t& F_j2, float16x8_t m_h,
                                 float16x8_t b0_h, float16x8_t b1_h, float16x8_t b2_h, float16x8_t b3_h) {
    float32x4_t z = vdupq_n_f32(0);
    float32x4_t d0 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b0_h), m_h, b0_h);
    float32x4_t d1 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b1_h), m_h, b1_h);
    float32x4_t d2 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b2_h), m_h, b2_h);
    float32x4_t d3 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b3_h), m_h, b3_h);
    float32x4_t v = vpaddq_f32(vpaddq_f32(d0, d1), vpaddq_f32(d2, d3));
    if constexpr (First) F_j2 = v;
    else F_j2 = vaddq_f32(F_j2, v);
}

template <bool First>
static inline void accum_strip_3(float32x4_t& F_j2, float16x8_t m_h,
                                 float16x8_t b0_h, float16x8_t b1_h, float16x8_t b2_h) {
    float32x4_t z = vdupq_n_f32(0);
    float32x4_t d0 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b0_h), m_h, b0_h);
    float32x4_t d1 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b1_h), m_h, b1_h);
    float32x4_t d2 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b2_h), m_h, b2_h);
    float32x4_t v = vpaddq_f32(vpaddq_f32(d0, d1), vpaddq_f32(d2, d2));
    if constexpr (First) F_j2 = v;
    else F_j2 = vaddq_f32(F_j2, v);
}

static inline uint8x16_t load_strip10(const uint8_t* p, bool safe16) {
    if (__builtin_expect(safe16, 1)) return vld1q_u8(p);
    uint8_t tmp[16] = {};
    std::memcpy(tmp, p, 10);
    return vld1q_u8(tmp);
}

#define FP16_ROW_BODY_5(row_u0, row_u1, row_h0, row_h2, row_j) do { \
    int16x8_t z1a = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(row_u0), vget_low_u8(row_u1))); \
    int16x8_t z1b = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(vextq_u8(row_u0, row_u0, 2)), vget_low_u8(vextq_u8(row_u1, row_u1, 2)))); \
    int16x8_t gxi = vsubq_s16(z1b, z1a); \
    int16x8_t gyi = vsubq_s16(row_h2, row_h0); \
    if constexpr (Masked) { \
        gxi = vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_s16(gxi), col_mask)); \
        gyi = vreinterpretq_s16_u16(vandq_u16(vreinterpretq_u16_s16(gyi), col_mask)); \
    } \
    float16x8_t gx = vcvtq_n_f16_s16(gxi, 10); \
    float16x8_t gy = vcvtq_n_f16_s16(gyi, 10); \
    float16x8_t p0 = vmulq_f16(gx, gx), p1 = vmulq_f16(gx, gy), p2 = vmulq_f16(gy, gy); \
    float16x8_t bh = vld1q_f16(B.bcol_h[row_j]); \
    m0_0 = vfmaq_laneq_f16(m0_0, p0, bh, 0); m0_1 = vfmaq_laneq_f16(m0_1, p0, bh, 1); \
    m0_2 = vfmaq_laneq_f16(m0_2, p0, bh, 2); m0_3 = vfmaq_laneq_f16(m0_3, p0, bh, 3); m0_4 = vfmaq_laneq_f16(m0_4, p0, bh, 4); \
    m1_0 = vfmaq_laneq_f16(m1_0, p1, bh, 0); m1_1 = vfmaq_laneq_f16(m1_1, p1, bh, 1); \
    m1_2 = vfmaq_laneq_f16(m1_2, p1, bh, 2); m1_3 = vfmaq_laneq_f16(m1_3, p1, bh, 3); m1_4 = vfmaq_laneq_f16(m1_4, p1, bh, 4); \
    m2_0 = vfmaq_laneq_f16(m2_0, p2, bh, 0); m2_1 = vfmaq_laneq_f16(m2_1, p2, bh, 1); \
    m2_2 = vfmaq_laneq_f16(m2_2, p2, bh, 2); m2_3 = vfmaq_laneq_f16(m2_3, p2, bh, 3); m2_4 = vfmaq_laneq_f16(m2_4, p2, bh, 4); \
} while (0)

template <bool Masked, bool First>
[[gnu::noinline]]
static void run_fp16_strip_88(const uint8_t* __restrict img, const Basis& __restrict B,
                              int i, int j_lo, int j_hi, uint16x8_t col_mask,
                              float32x4_t* __restrict F0, float32x4_t* __restrict F1, float32x4_t* __restrict F2) {
    float16x8_t m0_0 = vdupq_n_f16(0), m0_1 = vdupq_n_f16(0), m0_2 = vdupq_n_f16(0), m0_3 = vdupq_n_f16(0), m0_4 = vdupq_n_f16(0);
    float16x8_t m1_0 = vdupq_n_f16(0), m1_1 = vdupq_n_f16(0), m1_2 = vdupq_n_f16(0), m1_3 = vdupq_n_f16(0), m1_4 = vdupq_n_f16(0);
    float16x8_t m2_0 = vdupq_n_f16(0), m2_1 = vdupq_n_f16(0), m2_2 = vdupq_n_f16(0), m2_3 = vdupq_n_f16(0), m2_4 = vdupq_n_f16(0);

    const uint8_t* p = img + j_lo * 28 + i;
    uint8x16_t u0 = vld1q_u8(p), u1 = vld1q_u8(p + 28);
    int16x8_t h0 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u0), vget_low_u8(vextq_u8(u0, u0, 1))));
    int16x8_t h1 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u1), vget_low_u8(vextq_u8(u1, u1, 1))));

    const int j_safe_hi = (j_hi < 25) ? j_hi : 24;
    int j = j_lo;
    for (; j + 1 <= j_safe_hi; j += 2) {
        uint8x16_t u2 = vld1q_u8(img + (j + 2) * 28 + i);
        uint8x16_t u3 = vld1q_u8(img + (j + 3) * 28 + i);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        int16x8_t h3 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u3), vget_low_u8(vextq_u8(u3, u3, 1))));
        FP16_ROW_BODY_5(u0, u1, h0, h2, j);
        FP16_ROW_BODY_5(u1, u2, h1, h3, j + 1);
        u0 = u2; u1 = u3; h0 = h2; h1 = h3;
    }
    if (j <= j_safe_hi) {
        uint8x16_t u2 = vld1q_u8(img + (j + 2) * 28 + i);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        FP16_ROW_BODY_5(u0, u1, h0, h2, j);
        u0 = u1; u1 = u2; h0 = h1; h1 = h2;
    }
    if (j_hi == 25) {
        uint8x16_t u2 = load_strip10(img + 27 * 28 + i, i <= 12);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        FP16_ROW_BODY_5(u0, u1, h0, h2, 25);
    }

    float16x8_t b0_h = vld1q_f16(B.brow_h[0] + i), b1_h = vld1q_f16(B.brow_h[1] + i);
    float16x8_t b2_h = vld1q_f16(B.brow_h[2] + i), b3_h = vld1q_f16(B.brow_h[3] + i);
    accum_strip_4<First>(F0[0], m0_0, b0_h, b1_h, b2_h, b3_h);
    accum_strip_4<First>(F0[1], m0_1, b0_h, b1_h, b2_h, b3_h);
    accum_strip_3<First>(F0[2], m0_2, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F0[3], m0_3, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F0[4], m0_4, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F1[0], m1_0, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F1[1], m1_1, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F1[2], m1_2, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F1[3], m1_3, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F1[4], m1_4, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F2[0], m2_0, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F2[1], m2_1, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F2[2], m2_2, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F2[3], m2_3, b0_h, b1_h, b2_h);
    accum_strip_3<First>(F2[4], m2_4, b0_h, b1_h, b2_h);
}

// #1 SanderGi 88B: 8-col FP16 NEON strip + vfmlalq_f16 + 3-way parallel register scoring
static int pred_sandergi88(const uint8_t* __restrict img, const WeightsReordered& __restrict W, const Basis& __restrict B) {
    int r_min, r_max, c_min, c_max;
    compute_bbox_neon(img, r_min, r_max, c_min, c_max);
    if (r_max < 0) return 0;

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const int i_vec8_end = (i_hi <= 18) ? i_hi : 18;
    const bool has_c26 = (c_max >= 26);

    float32x4_t F0[5], F1[5], F2[5];
    const uint16x8_t dummy = vdupq_n_u16(0xffff);
    int i = i_lo;
    if (__builtin_expect(i <= i_vec8_end, 1)) {
        run_fp16_strip_88<false, true>(img, B, i, j_lo, j_hi, dummy, F0, F1, F2);
        i += 8;
        for (; i <= i_vec8_end; i += 8) run_fp16_strip_88<false, false>(img, B, i, j_lo, j_hi, dummy, F0, F1, F2);
    } else {
        for (int k = 0; k < 5; ++k) { F0[k] = vdupq_n_f32(0); F1[k] = vdupq_n_f32(0); F2[k] = vdupq_n_f32(0); }
    }
    if (i <= i_hi) run_fp16_strip_88<true, false>(img, B, 18, j_lo, j_hi, vld1q_u16(kTailMasks[i - 18]), F0, F1, F2);

    static constexpr float kInv1024 = 1.0f / 1024.0f;
    static constexpr float kInv1M = 1.0f / 1048576.0f;

    if (__builtin_expect(has_c26, 0)) {
        for (int j = j_lo; j <= j_hi; ++j) {
            const uint8_t* r0 = img + j * 28, *r1 = r0 + 28, *r2 = r1 + 28;
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]) * kInv1024;
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27])) * kInv1024;
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            float32x4_t acc0 = vmulq_n_f32(bt, gx * gx), acc1 = vmulq_n_f32(bt, gx * gy), acc2 = vmulq_n_f32(bt, gy * gy);
            for (int j2 = 0; j2 < 5; ++j2) {
                float bj = B.bcol[j][j2];
                F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj); F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj); F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
            }
        }
    }
    if (__builtin_expect(r_max >= 26, 0)) {
        const uint8_t* r0 = img + 26 * 28, *r1 = r0 + 28;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int c = i_lo; c <= i_hi; ++c) {
            const float gx = static_cast<float>((r0[c + 2] + r1[c + 2]) - (r0[c] + r1[c]));
            float32x4_t bt = vld1q_f32(B.bt4[c]);
            acc0 = vfmaq_n_f32(acc0, bt, (gx * kInv1024) * (gx * kInv1024));
            acc1 = vfmaq_n_f32(acc1, bt, gx * kInv1M);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, (gx * kInv1024) * (gx * kInv1024));
            acc1 = vfmaq_n_f32(acc1, bt, gx * kInv1M);
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            float bj = B.bcol[26][j2];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj); F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
        }
    }

    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0);
    float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0);
    SCORE_LANE_INTO(a0, a1, a2, F0[0], 0, W.w0[0][0]); SCORE_LANE_INTO(b0, b1, b2, F0[0], 1, W.w0[0][1]);
    SCORE_LANE_INTO(c0, c1, c2, F0[0], 2, W.w0[0][2]); SCORE_LANE_INTO(a0, a1, a2, F0[0], 3, W.w0[0][3]);
    SCORE_LANE_INTO(b0, b1, b2, F0[1], 0, W.w0[1][0]); SCORE_LANE_INTO(c0, c1, c2, F0[1], 1, W.w0[1][1]);
    SCORE_LANE_INTO(a0, a1, a2, F0[1], 2, W.w0[1][2]); SCORE_LANE_INTO(b0, b1, b2, F0[1], 3, W.w0[1][3]);
    SCORE_LANE_INTO(c0, c1, c2, F0[2], 0, W.w0[2][0]); SCORE_LANE_INTO(a0, a1, a2, F0[2], 1, W.w0[2][1]); SCORE_LANE_INTO(b0, b1, b2, F0[2], 2, W.w0[2][2]);
    SCORE_LANE_INTO(c0, c1, c2, F0[3], 0, W.w0[3][0]); SCORE_LANE_INTO(a0, a1, a2, F0[3], 1, W.w0[3][1]); SCORE_LANE_INTO(b0, b1, b2, F0[3], 2, W.w0[3][2]);
    SCORE_LANE_INTO(c0, c1, c2, F0[4], 0, W.w0[4][0]); SCORE_LANE_INTO(a0, a1, a2, F0[4], 1, W.w0[4][1]); SCORE_LANE_INTO(b0, b1, b2, F0[4], 2, W.w0[4][2]);

    SCORE_LANE_INTO(c0, c1, c2, F1[0], 0, W.w1[0][0]); SCORE_LANE_INTO(a0, a1, a2, F1[0], 1, W.w1[0][1]); SCORE_LANE_INTO(b0, b1, b2, F1[0], 2, W.w1[0][2]);
    SCORE_LANE_INTO(c0, c1, c2, F1[1], 0, W.w1[1][0]); SCORE_LANE_INTO(a0, a1, a2, F1[1], 1, W.w1[1][1]); SCORE_LANE_INTO(b0, b1, b2, F1[1], 2, W.w1[1][2]);
    SCORE_LANE_INTO(c0, c1, c2, F1[2], 0, W.w1[2][0]); SCORE_LANE_INTO(a0, a1, a2, F1[2], 1, W.w1[2][1]); SCORE_LANE_INTO(b0, b1, b2, F1[2], 2, W.w1[2][2]);
    SCORE_LANE_INTO(c0, c1, c2, F1[3], 0, W.w1[3][0]); SCORE_LANE_INTO(a0, a1, a2, F1[3], 1, W.w1[3][1]); SCORE_LANE_INTO(b0, b1, b2, F1[3], 2, W.w1[3][2]);
    SCORE_LANE_INTO(c0, c1, c2, F1[4], 0, W.w1[4][0]); SCORE_LANE_INTO(a0, a1, a2, F1[4], 1, W.w1[4][1]); SCORE_LANE_INTO(b0, b1, b2, F1[4], 2, W.w1[4][2]);

    SCORE_LANE_INTO(c0, c1, c2, F2[0], 0, W.w2[0][0]); SCORE_LANE_INTO(a0, a1, a2, F2[0], 1, W.w2[0][1]); SCORE_LANE_INTO(b0, b1, b2, F2[0], 2, W.w2[0][2]);
    SCORE_LANE_INTO(c0, c1, c2, F2[1], 0, W.w2[1][0]); SCORE_LANE_INTO(a0, a1, a2, F2[1], 1, W.w2[1][1]); SCORE_LANE_INTO(b0, b1, b2, F2[1], 2, W.w2[1][2]);
    SCORE_LANE_INTO(c0, c1, c2, F2[2], 0, W.w2[2][0]); SCORE_LANE_INTO(a0, a1, a2, F2[2], 1, W.w2[2][1]); SCORE_LANE_INTO(b0, b1, b2, F2[2], 2, W.w2[2][2]);
    SCORE_LANE_INTO(c0, c1, c2, F2[3], 0, W.w2[3][0]); SCORE_LANE_INTO(a0, a1, a2, F2[3], 1, W.w2[3][1]); SCORE_LANE_INTO(b0, b1, b2, F2[3], 2, W.w2[3][2]);
    SCORE_LANE_INTO(c0, c1, c2, F2[4], 0, W.w2[4][0]); SCORE_LANE_INTO(a0, a1, a2, F2[4], 1, W.w2[4][1]); SCORE_LANE_INTO(b0, b1, b2, F2[4], 2, W.w2[4][2]);

    alignas(16) float sc[12];
    vst1q_f32(sc + 0, vaddq_f32(a0, vaddq_f32(b0, c0)));
    vst1q_f32(sc + 4, vaddq_f32(a1, vaddq_f32(b1, c1)));
    vst1q_f32(sc + 8, vaddq_f32(a2, vaddq_f32(b2, c2)));
    int best = 0; float best_s = sc[0];
    for (int d = 1; d < 10; ++d) if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    return best;
}

// #3 SanderGi 126B: NEON skew + vqtbl2q_u8 shift + 4-col FP32 NEON + 3-way parallel direct register scoring
static int pred_sandergi126(const uint8_t* __restrict img, const WeightsReordered& __restrict W, const Basis& __restrict B) {
    static constexpr int16_t kColW0[8] = {-14, -13, -12, -11, -10, -9, -8, -7};
    static constexpr int16_t kColW1[8] = {-6, -5, -4, -3, -2, -1, 0, 1};
    static constexpr int16_t kColW2[8] = {2, 3, 4, 5, 6, 7, 8, 9};
    static constexpr uint8_t kMask12[16] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00
    };
    const int16x8_t cw0 = vld1q_s16(kColW0), cw1 = vld1q_s16(kColW1), cw2 = vld1q_s16(kColW2);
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
        int16x8_t sum = vmlaq_s16(vmlaq_s16(vmulq_s16(v0, cw0), v1, cw1), v2, cw2);
        int32_t rd = vaddlvq_s16(sum);
        rd += static_cast<int32_t>(p[24]) * 10 + static_cast<int32_t>(p[25]) * 11
            + static_cast<int32_t>(p[26]) * 12 + static_cast<int32_t>(p[27]) * 13;
        skew_i += rd * (r - 14);
    }
    if (r_max < 0) return 0;

    const double skew_scale = static_cast<double>(skew_i) * 1e-6;
    alignas(16) uint8_t Y[28][32];
    uint8x16_t or_lo = vdupq_n_u8(0), or_hi = vdupq_n_u8(0);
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
        vst1q_u8(Y[26] + 0, vdupq_n_u8(0)); vst1q_u8(Y[26] + 16, vdupq_n_u8(0));
        vst1q_u8(Y[27] + 0, vdupq_n_u8(0)); vst1q_u8(Y[27] + 16, vdupq_n_u8(0));
    }

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const int i_vec_end = (i_hi <= 22) ? i_hi : 22;
    const bool has_c26 = (c_max >= 26);

    alignas(16) float32x4_t row_acc0[26], row_acc1[26], row_acc2[26];
    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = Y[j], *r1 = Y[j + 1], *r2 = Y[j + 2];
        float32x4_t acc0a = vdupq_n_f32(0), acc0b = vdupq_n_f32(0);
        float32x4_t acc1a = vdupq_n_f32(0), acc1b = vdupq_n_f32(0);
        float32x4_t acc2a = vdupq_n_f32(0), acc2b = vdupq_n_f32(0);
        int i = i_lo;
        for (; i <= i_vec_end; i += 4) {
            uint8x8_t u0 = vld1_u8(r0 + i), u1 = vld1_u8(r1 + i), u2 = vld1_u8(r2 + i);
            int16x8_t z1 = vreinterpretq_s16_u16(vaddl_u8(u0, u1));
            int16x4_t gx = vsub_s16(vget_low_s16(vextq_s16(z1, z1, 2)), vget_low_s16(z1));
            int16x8_t d20 = vreinterpretq_s16_u16(vsubl_u8(u2, u0));
            int16x4_t gy = vadd_s16(vget_low_s16(d20), vget_low_s16(vextq_s16(d20, d20, 1)));
            float32x4_t p0 = vcvtq_f32_s32(vmull_s16(gx, gx));
            float32x4_t p1 = vcvtq_f32_s32(vmull_s16(gx, gy));
            float32x4_t p2 = vcvtq_f32_s32(vmull_s16(gy, gy));
            float32x4_t b0 = vld1q_f32(B.bt4[i + 0]), b1 = vld1q_f32(B.bt4[i + 1]);
            acc0a = vfmaq_laneq_f32(acc0a, b0, p0, 0); acc0b = vfmaq_laneq_f32(acc0b, b1, p0, 1);
            acc1a = vfmaq_laneq_f32(acc1a, b0, p1, 0); acc1b = vfmaq_laneq_f32(acc1b, b1, p1, 1);
            acc2a = vfmaq_laneq_f32(acc2a, b0, p2, 0); acc2b = vfmaq_laneq_f32(acc2b, b1, p2, 1);
            b0 = vld1q_f32(B.bt4[i + 2]); b1 = vld1q_f32(B.bt4[i + 3]);
            acc0a = vfmaq_laneq_f32(acc0a, b0, p0, 2); acc0b = vfmaq_laneq_f32(acc0b, b1, p0, 3);
            acc1a = vfmaq_laneq_f32(acc1a, b0, p1, 2); acc1b = vfmaq_laneq_f32(acc1b, b1, p1, 3);
            acc2a = vfmaq_laneq_f32(acc2a, b0, p2, 2); acc2b = vfmaq_laneq_f32(acc2b, b1, p2, 3);
        }
        float32x4_t acc0 = vaddq_f32(acc0a, acc0b);
        float32x4_t acc1 = vaddq_f32(acc1a, acc1b);
        float32x4_t acc2 = vaddq_f32(acc2a, acc2b);
        if (__builtin_expect(i <= i_hi, 0)) {
            for (; i <= i_hi; ++i) {
                const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
                const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
                float32x4_t bt = vld1q_f32(B.bt4[i]);
                acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
            }
        }
        if (__builtin_expect(has_c26, 0)) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        row_acc0[j] = acc0; row_acc1[j] = acc1; row_acc2[j] = acc2;
    }

    float32x4_t F0[6], F1[6], F2[6];
    for (int k = 0; k < 6; ++k) { F0[k] = vdupq_n_f32(0); F1[k] = vdupq_n_f32(0); F2[k] = vdupq_n_f32(0); }
    for (int j = j_lo; j <= j_hi; ++j) {
        float32x4_t a0 = row_acc0[j], a1 = row_acc1[j], a2 = row_acc2[j];
        float32x4_t b03 = vld1q_f32(B.bcol[j]);
        float32x2_t b45 = vld1_f32(B.bcol[j] + 4);
        F0[0] = vfmaq_laneq_f32(F0[0], a0, b03, 0); F0[1] = vfmaq_laneq_f32(F0[1], a0, b03, 1);
        F0[2] = vfmaq_laneq_f32(F0[2], a0, b03, 2); F0[3] = vfmaq_laneq_f32(F0[3], a0, b03, 3);
        F0[4] = vfmaq_lane_f32(F0[4], a0, b45, 0);  F0[5] = vfmaq_lane_f32(F0[5], a0, b45, 1);
        F1[0] = vfmaq_laneq_f32(F1[0], a1, b03, 0); F1[1] = vfmaq_laneq_f32(F1[1], a1, b03, 1);
        F1[2] = vfmaq_laneq_f32(F1[2], a1, b03, 2); F1[3] = vfmaq_laneq_f32(F1[3], a1, b03, 3);
        F1[4] = vfmaq_lane_f32(F1[4], a1, b45, 0);  F1[5] = vfmaq_lane_f32(F1[5], a1, b45, 1);
        F2[0] = vfmaq_laneq_f32(F2[0], a2, b03, 0); F2[1] = vfmaq_laneq_f32(F2[1], a2, b03, 1);
        F2[2] = vfmaq_laneq_f32(F2[2], a2, b03, 2); F2[3] = vfmaq_laneq_f32(F2[3], a2, b03, 3);
        F2[4] = vfmaq_lane_f32(F2[4], a2, b45, 0);  F2[5] = vfmaq_lane_f32(F2[5], a2, b45, 1);
    }
    if (__builtin_expect(y28_2 != 0 || r_max >= 26, 0)) {
        const uint8_t* r0 = Y[26], *r1 = Y[27];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0), acc2 = vdupq_n_f32(0);
        for (int c = 0; c < 26; ++c) {
            const float gx = static_cast<float>((r0[c + 2] + r1[c + 2]) - (r0[c] + r1[c]));
            const float gy = static_cast<float>(y28_2 - (r0[c] + r0[c + 1]));
            float32x4_t bt = vld1q_f32(B.bt4[c]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>(y28_2 - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            float bj = B.bcol[26][j2];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj); F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj); F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
        }
    }
    if (__builtin_expect(y28_2 != 0 || r_max == 27, 0)) {
        const uint8_t* r0 = Y[27];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        if (r_max == 27) {
            for (int c = i_lo; c <= i_hi; ++c) {
                const float gx = static_cast<float>(static_cast<int>(r0[c + 2]) - static_cast<int>(r0[c]));
                float32x4_t bt = vld1q_f32(B.bt4[c]);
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
            float bj = B.bcol[27][j2];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj); F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
        }
    }

    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0);
    float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0);
    for (int j2 = 0; j2 < 6; ++j2) {
        SCORE_LANE_INTO(a0, a1, a2, F0[j2], 0, W.w0[j2][0]);
        SCORE_LANE_INTO(b0, b1, b2, F0[j2], 1, W.w0[j2][1]);
        SCORE_LANE_INTO(c0, c1, c2, F0[j2], 2, W.w0[j2][2]);
        SCORE_LANE_INTO(a0, a1, a2, F0[j2], 3, W.w0[j2][3]);

        SCORE_LANE_INTO(b0, b1, b2, F1[j2], 0, W.w1[j2][0]);
        SCORE_LANE_INTO(c0, c1, c2, F1[j2], 1, W.w1[j2][1]);
        SCORE_LANE_INTO(a0, a1, a2, F1[j2], 2, W.w1[j2][2]);
        SCORE_LANE_INTO(b0, b1, b2, F1[j2], 3, W.w1[j2][3]);

        SCORE_LANE_INTO(c0, c1, c2, F2[j2], 0, W.w2[j2][0]);
        SCORE_LANE_INTO(a0, a1, a2, F2[j2], 1, W.w2[j2][1]);
        SCORE_LANE_INTO(b0, b1, b2, F2[j2], 2, W.w2[j2][2]);
        if (j2 < 4) { SCORE_LANE_INTO(c0, c1, c2, F2[j2], 3, W.w2[j2][3]); }
    }
    alignas(16) float sc[12];
    vst1q_f32(sc + 0, vaddq_f32(a0, vaddq_f32(b0, c0)));
    vst1q_f32(sc + 4, vaddq_f32(a1, vaddq_f32(b1, c1)));
    vst1q_f32(sc + 8, vaddq_f32(a2, vaddq_f32(b2, c2)));
    int best = 0; float best_s = sc[0];
    for (int d = 1; d < 10; ++d) if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    return best;
}

struct alignas(64) ThreadResult { int correct; };

struct ModelWork {
    const uint8_t* img_mmap;
    int img_fd;
    const uint8_t* lbls;
    uint8_t* preds;
    const WeightsReordered* W;
    const Basis* B;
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
                           const WeightsReordered& W, const Basis& B,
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
            int p = pred_sandergi88(buf + i * 784, W, B);
            preds[start + i] = static_cast<uint8_t>(p);
            c += (p == lbls[start + i]);
        }
    } else {
        for (int i = 0; i < count; ++i) {
            int p = pred_sandergi126(buf + i * 784, W, B);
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
    const WeightsReordered& W = *work.W;
    const Basis& B = *work.B;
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
        } else {
            c += run_pread_chunk(fd, start, count, kind, W, B, lbls, preds);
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

static int dispatch(ModelWork& work, int kind, const WeightsReordered& W, const Basis& B, uint8_t* preds) {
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
    uint8_t raw_buf[256];
    std::snprintf(path, sizeof(path), "%s/top5/01_sandergi_88b.jelly", base);
    size_t sz1 = read_small_file(path, raw_buf, sizeof(raw_buf));
    const WeightsReordered W1 = build_weights(raw_buf, sz1, 5);

    std::snprintf(path, sizeof(path), "%s/top5/03_sandergi_126b.jelly", base);
    size_t sz3 = read_small_file(path, raw_buf, sizeof(raw_buf));
    const WeightsReordered W3 = build_weights(raw_buf, sz3, 6);

    const Basis B5_11 = make_basis(5, 11.0);
    const Basis B6_11 = make_basis(6, 11.0);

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
        c1 = dispatch(g_work, 1, W1, B5_11, g_preds1);
        uint64_t d1 = now_ns() - t0;
        if (d1 < best1) best1 = d1;

        uint64_t t1 = now_ns();
        c3 = dispatch(g_work, 3, W3, B6_11, g_preds3);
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
