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

#include <arm_neon.h>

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

struct alignas(64) Weights {
    alignas(16) float w0[5][4][12];
    alignas(16) float w1[5][3][12];
    alignas(16) float w2[5][3][12];
};

static Weights build_weights(const uint8_t* jelly, size_t len) {
    size_t p1 = len, p2 = len;
    for (size_t i = 0; i < len; ++i) if (jelly[i] == 0xfe) { p1 = i; break; }
    for (size_t i = p1 + 1; i < len; ++i) if (jelly[i] == 0xfc) { p2 = i; break; }
    if (p1 >= len || p2 >= len) std::exit(1);
    int nw = static_cast<int>(p2 - p1 - 1);
    float raw_w[48][12] = {};
    for (int i = 0; i < nw && i < 48; ++i) {
        uint8_t wb = jelly[p1 + 1 + i];
        __uint128_t p = 1;
        for (int d = 0; d < 10; ++d) {
            p *= wb;
            raw_w[i][d] = static_cast<float>(std::sin(static_cast<double>(p)));
        }
    }
    Weights W{};
    for (int j2 = 0; j2 < 5; ++j2) {
        for (int j1 = 0; j1 < 4; ++j1) {
            int idx = (j1 * 3 + 0) * 5 + j2;
            if (idx < nw) std::memcpy(W.w0[j2][j1], raw_w[idx], sizeof(float) * 12);
        }
        for (int j1 = 0; j1 < 3; ++j1) {
            int idx1 = (j1 * 3 + 1) * 5 + j2;
            int idx2 = (j1 * 3 + 2) * 5 + j2;
            if (idx1 < nw) std::memcpy(W.w1[j2][j1], raw_w[idx1], sizeof(float) * 12);
            if (idx2 < nw) std::memcpy(W.w2[j2][j1], raw_w[idx2], sizeof(float) * 12);
        }
    }
    return W;
}

struct alignas(64) Basis {
    alignas(16) __fp16 bcol_h[28][8];
    alignas(16) __fp16 brow_h[4][32];
    alignas(16) float bcol[28][8];
    alignas(16) float bt4[28][4];
};

static Basis make_basis() {
    Basis B{};
    for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 28; ++i) {
            float v = static_cast<float>(std::sin(static_cast<double>((i + 1) * (j + 1)) / 11.0));
            B.bcol[i][j] = v;
            B.bcol_h[i][j] = static_cast<__fp16>(v);
            if (j < 4) {
                B.brow_h[j][i] = static_cast<__fp16>(v);
                B.bt4[i][j] = v;
            }
        }
    return B;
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
    // Fast top-down + bottom-up scan for r_min, r_max (~8 rows total!)
    r_min = 0;
    while (r_min < 28 && !row_nz_28(img + r_min * 28)) ++r_min;
    if (r_min == 28) { r_max = -1; c_min = 28; c_max = -1; return; }
    r_max = 27;
    while (r_max > r_min && !row_nz_28(img + r_max * 28)) --r_max;

    // Pure branchless NEON OR over active rows [r_min .. r_max] (ZERO vmaxvq_u32!)
    static constexpr uint8_t kMask12[16] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00
    };
    const uint8x16_t mask12 = vld1q_u8(kMask12);
    uint8x16_t or_lo = vdupq_n_u8(0);
    uint8x16_t or_hi = vdupq_n_u8(0);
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
static inline void accum_strip_f32(float32x4_t& F_j2, float16x8_t m_h,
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
static inline void accum_strip_f32_3(float32x4_t& F_j2, float16x8_t m_h,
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

#define FP16_ROW_BODY(row_u0, row_u1, row_h0, row_h2, row_j) do { \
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
    float16x8_t p0 = vmulq_f16(gx, gx); \
    float16x8_t p1 = vmulq_f16(gx, gy); \
    float16x8_t p2 = vmulq_f16(gy, gy); \
    float16x8_t bh = vld1q_f16(B.bcol_h[row_j]); \
    m0_0 = vfmaq_laneq_f16(m0_0, p0, bh, 0); m0_1 = vfmaq_laneq_f16(m0_1, p0, bh, 1); \
    m0_2 = vfmaq_laneq_f16(m0_2, p0, bh, 2); m0_3 = vfmaq_laneq_f16(m0_3, p0, bh, 3); \
    m0_4 = vfmaq_laneq_f16(m0_4, p0, bh, 4); \
    m1_0 = vfmaq_laneq_f16(m1_0, p1, bh, 0); m1_1 = vfmaq_laneq_f16(m1_1, p1, bh, 1); \
    m1_2 = vfmaq_laneq_f16(m1_2, p1, bh, 2); m1_3 = vfmaq_laneq_f16(m1_3, p1, bh, 3); \
    m1_4 = vfmaq_laneq_f16(m1_4, p1, bh, 4); \
    m2_0 = vfmaq_laneq_f16(m2_0, p2, bh, 0); m2_1 = vfmaq_laneq_f16(m2_1, p2, bh, 1); \
    m2_2 = vfmaq_laneq_f16(m2_2, p2, bh, 2); m2_3 = vfmaq_laneq_f16(m2_3, p2, bh, 3); \
    m2_4 = vfmaq_laneq_f16(m2_4, p2, bh, 4); \
} while (0)

template <bool Masked, bool First>
[[gnu::noinline]]
static void run_fp16_strip(const uint8_t* __restrict img, const Basis& __restrict B,
                           int i, int j_lo, int j_hi, uint16x8_t col_mask,
                           float32x4_t* __restrict F0, float32x4_t* __restrict F1, float32x4_t* __restrict F2) {
    float16x8_t m0_0 = vdupq_n_f16(0), m0_1 = vdupq_n_f16(0), m0_2 = vdupq_n_f16(0), m0_3 = vdupq_n_f16(0), m0_4 = vdupq_n_f16(0);
    float16x8_t m1_0 = vdupq_n_f16(0), m1_1 = vdupq_n_f16(0), m1_2 = vdupq_n_f16(0), m1_3 = vdupq_n_f16(0), m1_4 = vdupq_n_f16(0);
    float16x8_t m2_0 = vdupq_n_f16(0), m2_1 = vdupq_n_f16(0), m2_2 = vdupq_n_f16(0), m2_3 = vdupq_n_f16(0), m2_4 = vdupq_n_f16(0);

    const uint8_t* p = img + j_lo * 28 + i;
    uint8x16_t u0 = vld1q_u8(p);
    uint8x16_t u1 = vld1q_u8(p + 28);
    int16x8_t h0 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u0), vget_low_u8(vextq_u8(u0, u0, 1))));
    int16x8_t h1 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u1), vget_low_u8(vextq_u8(u1, u1, 1))));

    const int j_safe_hi = (j_hi < 25) ? j_hi : 24;
    int j = j_lo;
    for (; j + 1 <= j_safe_hi; j += 2) {
        uint8x16_t u2 = vld1q_u8(img + (j + 2) * 28 + i);
        uint8x16_t u3 = vld1q_u8(img + (j + 3) * 28 + i);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        int16x8_t h3 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u3), vget_low_u8(vextq_u8(u3, u3, 1))));
        FP16_ROW_BODY(u0, u1, h0, h2, j);
        FP16_ROW_BODY(u1, u2, h1, h3, j + 1);
        u0 = u2; u1 = u3;
        h0 = h2; h1 = h3;
    }
    if (j <= j_safe_hi) {
        uint8x16_t u2 = vld1q_u8(img + (j + 2) * 28 + i);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        FP16_ROW_BODY(u0, u1, h0, h2, j);
        u0 = u1; u1 = u2;
        h0 = h1; h1 = h2;
    }
    if (j_hi == 25) {
        uint8x16_t u2 = load_strip10(img + 27 * 28 + i, i <= 12);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        FP16_ROW_BODY(u0, u1, h0, h2, 25);
    }

    float16x8_t b0_h = vld1q_f16(B.brow_h[0] + i);
    float16x8_t b1_h = vld1q_f16(B.brow_h[1] + i);
    float16x8_t b2_h = vld1q_f16(B.brow_h[2] + i);
    float16x8_t b3_h = vld1q_f16(B.brow_h[3] + i);

    accum_strip_f32<First>(F0[0], m0_0, b0_h, b1_h, b2_h, b3_h);
    accum_strip_f32<First>(F0[1], m0_1, b0_h, b1_h, b2_h, b3_h);
    accum_strip_f32_3<First>(F0[2], m0_2, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F0[3], m0_3, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F0[4], m0_4, b0_h, b1_h, b2_h);

    accum_strip_f32_3<First>(F1[0], m1_0, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F1[1], m1_1, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F1[2], m1_2, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F1[3], m1_3, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F1[4], m1_4, b0_h, b1_h, b2_h);

    accum_strip_f32_3<First>(F2[0], m2_0, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F2[1], m2_1, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F2[2], m2_2, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F2[3], m2_3, b0_h, b1_h, b2_h);
    accum_strip_f32_3<First>(F2[4], m2_4, b0_h, b1_h, b2_h);
}

static int pred_sandergi88(const uint8_t* __restrict img, const Weights& __restrict W, const Basis& __restrict B) {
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
        run_fp16_strip<false, true>(img, B, i, j_lo, j_hi, dummy, F0, F1, F2);
        i += 8;
        for (; i <= i_vec8_end; i += 8) {
            run_fp16_strip<false, false>(img, B, i, j_lo, j_hi, dummy, F0, F1, F2);
        }
        if (i <= i_hi) {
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
            run_fp16_strip<true, false>(img, B, 18, j_lo, j_hi, vld1q_u16(kTailMasks[i - 18]), F0, F1, F2);
        }
    } else {
        for (int k = 0; k < 5; ++k) {
            F0[k] = vdupq_n_f32(0);
            F1[k] = vdupq_n_f32(0);
            F2[k] = vdupq_n_f32(0);
        }
        if (i <= i_hi) {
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
            run_fp16_strip<true, true>(img, B, 18, j_lo, j_hi, vld1q_u16(kTailMasks[i - 18]), F0, F1, F2);
        }
    }

    static constexpr float kInv1024 = 1.0f / 1024.0f;
    static constexpr float kInv1M = 1.0f / 1048576.0f;

    if (__builtin_expect(has_c26, 0)) {
        for (int j = j_lo; j <= j_hi; ++j) {
            const uint8_t* r0 = img + j * 28;
            const uint8_t* r1 = r0 + 28;
            const uint8_t* r2 = r1 + 28;
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]) * kInv1024;
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27])) * kInv1024;
            float32x4_t bt = vld1q_f32(B.bt4[26]);
            float32x4_t acc0 = vmulq_n_f32(bt, gx * gx);
            float32x4_t acc1 = vmulq_n_f32(bt, gx * gy);
            float32x4_t acc2 = vmulq_n_f32(bt, gy * gy);
            for (int j2 = 0; j2 < 5; ++j2) {
                float bj = B.bcol[j][j2];
                F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
                F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
                F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
            }
        }
    }

    if (__builtin_expect(r_max >= 26, 0)) {
        const uint8_t* r0 = img + 26 * 28;
        const uint8_t* r1 = r0 + 28;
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
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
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

    float32x4_t s0 = vaddq_f32(a0, vaddq_f32(b0, c0));
    float32x4_t s1 = vaddq_f32(a1, vaddq_f32(b1, c1));
    float32x4_t s2 = vaddq_f32(a2, vaddq_f32(b2, c2));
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

struct Work {
    const uint8_t* imgs;
    uint8_t* preds;
    const Weights* W;
    const Basis* B;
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
    const Weights& W = *work.W;
    const Basis& B = *work.B;
    for (;;) {
        const int start = work.next_chunk.fetch_add(CHUNK, std::memory_order_relaxed);
        if (start >= 10000) break;
        const int end = (start + CHUNK <= 10000) ? (start + CHUNK) : 10000;
        for (int i = start; i < end; ++i) {
            preds[i] = static_cast<uint8_t>(pred_sandergi88(imgs + static_cast<size_t>(i) * 784, W, B));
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
            asm volatile("yield" ::: "memory");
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
        while (work.done.load(std::memory_order_acquire) < target) {
            asm volatile("yield" ::: "memory");
        }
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
    uint8_t raw[128];
    std::snprintf(path, sizeof(path), "%s/top5/01_sandergi_88b.jelly", base);
    size_t rlen = read_small_file(path, raw, sizeof(raw));
    const Weights W = build_weights(raw, rlen);
    const Basis B = make_basis();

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
    g_work.W = &W;
    g_work.B = &B;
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
