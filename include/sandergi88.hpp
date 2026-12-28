#pragma once
// Freestanding single-header MNIST classifier: #1 SanderGi 88B (95.23% on 10k test).
// Zero heap, zero OS/POSIX, zero libm, zero libc++.
// Usage:
//   #include "sandergi88.hpp"
//   int digit = mnist::s88::predict(img_28x28_u8); // returns 0..9
//
// Automatically uses ARM64 NEON + FP16 when available; falls back to portable scalar C++
// for microcontrollers (Cortex-M, ESP32, RISC-V) and x86. Define MNIST_FORCE_SCALAR to
// force the portable scalar path.

#include <stddef.h>
#include <stdint.h>

#if !defined(MNIST_FORCE_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON) && \
    defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define MNIST_S88_USE_NEON_FP16 1
#include <arm_neon.h>
#else
#define MNIST_S88_USE_NEON_FP16 0
#endif

namespace mnist::s88 {

struct alignas(64) Weights {
    alignas(16) float w0[5][3][12];
    alignas(16) float w0_13[12];
    alignas(16) float w1[5][3][12];
    alignas(16) float w2[5][3][12];
};

inline constexpr Weights kWeights = {
    // w0[5][3][12]
    {
        {
            {0.483317941f,0.887332857f,-0.8655231f,-0.18856357f,0.962383926f,-0.166644916f,-0.225630566f,0.988895535f,0.544589281f,-0.333427101f,0.0f,0.0f},
            {0.850903511f,0.970491707f,-0.0365019143f,-0.997397959f,0.994453251f,0.029453164f,0.9700858f,0.0389656276f,0.983283818f,0.576503515f,0.0f,0.0f},
            {0.920026064f,-0.594641984f,-0.0841070265f,-0.779563665f,-0.617326438f,0.985544086f,0.994983792f,0.129496023f,0.897334754f,-0.830649197f,0.0f,0.0f}
        },
        {
            {0.498713166f,-0.761738777f,0.918012798f,-0.496172905f,0.487083972f,-0.692269266f,0.820936978f,-0.949978948f,-0.825943649f,-0.695692182f,0.0f,0.0f},
            {-0.768254638f,-0.936525404f,0.996422529f,-0.795470476f,0.166536137f,0.984346092f,0.795923233f,-0.201799318f,0.322686881f,0.0632043257f,0.0f,0.0f},
            {0.945435345f,-0.893496335f,-0.988580942f,0.116675824f,0.7719993f,0.781333506f,0.51465565f,0.331446826f,0.235046417f,0.238289803f,0.0f,0.0f}
        },
        {
            {-0.47552368f,0.883202374f,0.617739499f,0.462759644f,0.611786783f,0.946291924f,-0.80568558f,-0.193976492f,0.840863883f,-0.864139795f,0.0f,0.0f},
            {0.219454661f,-0.742958128f,0.0543762371f,-0.926054597f,0.998075783f,-0.892676234f,-0.483966619f,0.556469977f,-0.978912354f,-0.078956008f,0.0f,0.0f},
            {-0.997171044f,0.0677751154f,0.117029779f,0.05628445f,-0.893903553f,0.502955317f,-0.917746723f,0.846353054f,-0.899636805f,-0.999774396f,0.0f,0.0f}
        },
        {
            {-0.999755144f,0.346394956f,0.569042921f,0.953227043f,0.380738586f,0.486804873f,0.305804372f,-0.982809722f,-0.705281377f,-0.997929215f,0.0f,0.0f},
            {0.609044015f,0.902581513f,0.853312135f,-0.494799256f,-0.636181176f,-0.738736153f,-0.330372036f,-0.227083638f,0.830299556f,-0.966778338f,0.0f,0.0f},
            {-0.0971819088f,0.999994397f,0.92959702f,0.241143867f,0.684431672f,-0.351426542f,-0.260015368f,0.638553798f,-0.881639123f,-0.836610615f,0.0f,0.0f}
        },
        {
            {0.412118495f,-0.629887998f,0.14993681f,0.976707458f,-0.366753429f,0.235817015f,0.840962589f,0.419813752f,-0.687156796f,-0.509780169f,0.0f,0.0f},
            {0.609044015f,0.902581513f,0.853312135f,-0.494799256f,-0.636181176f,-0.738736153f,-0.330372036f,-0.227083638f,0.830299556f,-0.966778338f,0.0f,0.0f},
            {0.609067917f,-0.903371632f,0.88450259f,0.4131549f,0.585815609f,-0.981663048f,-0.811500609f,0.843358457f,-0.982509196f,0.952341855f,0.0f,0.0f}
        }
    },
    // w0_13[12] (j2=1, j1=3; the only active j1=3 weight)
    {0.219454661f,-0.742958128f,0.0543762371f,-0.926054597f,0.998075783f,-0.892676234f,-0.483966619f,0.556469977f,-0.978912354f,-0.078956008f,0.0f,0.0f},
    // w1[5][3][12]
    {
        {
            {-0.890009344f,-0.366753429f,0.143911928f,-0.509780169f,0.925558448f,-0.994357109f,-0.670473516f,0.801953554f,0.079283908f,-0.0415817276f,0.0f,0.0f},
            {0.92681849f,0.669490576f,0.629293501f,0.949894249f,0.222554758f,0.779490292f,0.753510058f,0.872054398f,-0.96776104f,0.700591803f,0.0f,0.0f},
            {0.236690685f,0.53319478f,0.629937887f,-0.471254647f,0.863120794f,-0.654039085f,-0.985740483f,0.519836545f,-0.372519284f,-0.146269247f,0.0f,0.0f}
        },
        {
            {-0.689676106f,0.884049177f,0.470517457f,-0.344608486f,0.886368215f,-0.99443537f,-0.0131516634f,-0.999596894f,-0.134285092f,0.500570655f,0.0f,0.0f},
            {0.860069394f,-0.864884555f,0.948944509f,-0.958856046f,-0.884190321f,-0.748583436f,0.110848531f,-0.444895506f,0.060642913f,-0.661972582f,0.0f,0.0f},
            {-0.176075622f,-0.615565419f,0.183839351f,-0.00776825706f,-0.613360524f,0.40999198f,-0.97579515f,-0.993983269f,0.100109868f,-0.218134999f,0.0f,0.0f}
        },
        {
            {-0.873297274f,0.94653964f,-0.277392775f,-0.326694816f,0.554224551f,0.948123455f,0.955159485f,-0.416332781f,-0.871686935f,-0.945819139f,0.0f,0.0f},
            {0.202149883f,-0.628388405f,-0.877735138f,0.998557627f,0.254336059f,0.905356765f,0.968486547f,-0.771220863f,-0.433567017f,0.996136904f,0.0f,0.0f},
            {0.609067917f,-0.903371632f,0.88450259f,0.4131549f,0.585815609f,-0.981663048f,-0.811500609f,0.843358457f,-0.982509196f,0.952341855f,0.0f,0.0f}
        },
        {
            {-0.00885130931f,0.193502963f,-0.909673393f,0.00219242182f,0.0482146181f,0.872908771f,-0.976543486f,-0.998075843f,0.978895366f,0.983023286f,0.0f,0.0f},
            {-0.897927701f,-0.411761403f,0.551298499f,-0.906177282f,0.988236189f,-0.849906862f,-0.0400495157f,-0.405473679f,-0.115203358f,0.999996305f,0.0f,0.0f},
            {0.379607737f,0.0699403584f,0.485182911f,-0.903542638f,-0.516717553f,-0.670481086f,-0.827982843f,-0.367015362f,0.738429427f,0.984710336f,0.0f,0.0f}
        },
        {
            {0.912945271f,-0.850919366f,0.997843027f,-0.967169821f,-0.910381556f,0.778930247f,0.836241841f,0.818224132f,0.311477423f,0.0517394878f,0.0f,0.0f},
            {0.609044015f,0.902581513f,0.853312135f,-0.494799256f,-0.636181176f,-0.738736153f,-0.330372036f,-0.227083638f,0.830299556f,-0.966778338f,0.0f,0.0f},
            {-0.616064191f,0.957640529f,0.935663939f,0.955254138f,0.0509338863f,0.748969376f,-0.0824356899f,0.99573499f,0.863290668f,-0.972290695f,0.0f,0.0f}
        }
    },
    // w2[5][3][12]
    {
        {
            {-0.459903479f,-0.789638579f,0.908764541f,0.897057712f,-0.969451547f,0.593737185f,0.342228979f,-0.90085268f,0.115451843f,-0.983708382f,0.0f,0.0f},
            {0.901788354f,-0.990582585f,-0.0348067954f,0.999530613f,-0.987008333f,0.908535719f,-0.829294264f,0.840662479f,0.929347873f,0.993243158f,0.0f,0.0f},
            {-0.0971819088f,0.999994397f,0.92959702f,0.241143867f,0.684431672f,-0.351426542f,-0.260015368f,0.638553798f,-0.881639123f,-0.836610615f,0.0f,0.0f}
        },
        {
            {0.167355701f,-0.920155942f,0.977341712f,-0.644579887f,-0.147009149f,-0.129151553f,-0.953739643f,0.92568922f,0.121245675f,0.204531386f,0.0f,0.0f},
            {-0.923458457f,0.637225986f,0.270029575f,0.998871982f,0.809682906f,-0.50623101f,-0.995351374f,0.904080629f,0.272656411f,0.999607861f,0.0f,0.0f},
            {0.609044015f,0.902581513f,0.853312135f,-0.494799256f,-0.636181176f,-0.738736153f,-0.330372036f,-0.227083638f,0.830299556f,-0.966778338f,0.0f,0.0f}
        },
        {
            {0.97262305f,-0.0663123503f,0.546051681f,0.241657391f,-0.783269405f,0.827915251f,-0.618130982f,0.906224549f,0.842713654f,0.891151607f,0.0f,0.0f},
            {-0.262374848f,-0.65012753f,0.737994611f,0.616255939f,-0.977556646f,-0.927762926f,-0.268300891f,0.849517703f,0.468893528f,-0.667510092f,0.0f,0.0f},
            {0.0177019257f,0.702515066f,0.280967504f,0.0350715816f,0.999626577f,-0.932952404f,-0.475744605f,0.174591959f,-0.991252899f,-0.443279684f,0.0f,0.0f}
        },
        {
            {0.816760004f,0.478798896f,0.297685355f,0.862658918f,-0.997114182f,-0.155567572f,0.664315283f,-0.957398057f,-0.432088107f,0.258593082f,0.0f,0.0f},
            {-0.0442125648f,0.987232983f,0.0786012858f,0.414728224f,-0.891319633f,0.578038216f,-0.0609350353f,0.991797626f,0.769230247f,-0.750517964f,0.0f,0.0f},
            {-0.354910165f,-0.523478627f,-0.964838088f,0.808479726f,0.446679175f,0.0788767114f,0.299246192f,-0.308332294f,-0.549539745f,0.478286356f,0.0f,0.0f}
        },
        {
            {-0.371404111f,-0.963473201f,0.662509084f,-0.976258695f,0.660337746f,-0.845734715f,-0.534910798f,0.814100742f,-0.342413574f,-0.760870278f,0.0f,0.0f},
            {-0.629887998f,0.976707458f,0.235817015f,0.419813752f,-0.509780169f,0.607594371f,0.489738166f,-0.576335251f,0.194442376f,0.801953554f,0.0f,0.0f},
            {-0.428182662f,-0.219337031f,-0.993479431f,-0.654320955f,0.167003989f,-0.399093658f,-0.97336483f,-0.239827812f,-0.812356174f,-0.980142534f,0.0f,0.0f}
        }
    }
};

inline constexpr float kBcol[28][5] = {
    {0.0907839239f,0.180818081f,0.269358903f,0.355675161f,0.439053982f},
    {0.180818081f,0.355675161f,0.518806756f,0.664834857f,0.788945436f},
    {0.269358903f,0.518806756f,0.729904234f,0.887046993f,0.978618979f},
    {0.355675161f,0.664834857f,0.887046993f,0.993250489f,0.969555974f},
    {0.439053982f,0.788945436f,0.978618979f,0.969555974f,0.763596833f},
    {0.518806756f,0.887046993f,0.997851253f,0.819062173f,0.402567476f},
    {0.594274759f,0.955905318f,0.943322003f,0.561450899f,-0.0402146801f},
    {0.664834857f,0.993250489f,0.819062173f,0.230412677f,-0.474830121f},
    {0.729904234f,0.997851253f,0.634257078f,-0.130759105f,-0.813017726f},
    {0.788945436f,0.969555974f,0.402567476f,-0.474830121f,-0.986098766f},
    {0.841470957f,0.909297407f,0.141120002f,-0.756802499f,-0.958924294f},
    {0.887046993f,0.819062173f,-0.130759105f,-0.939799726f,-0.737012744f},
    {0.925297081f,0.701825023f,-0.392972469f,-0.999889255f,-0.365429699f},
    {0.955905318f,0.561450899f,-0.626137197f,-0.929212511f,0.0803643018f},
    {0.978618979f,0.402567476f,-0.813017726f,-0.737012744f,0.509838045f},
    {0.993250489f,0.230412677f,-0.939799726f,-0.448425919f,0.835774601f},
    {0.99967891f,0.0506618656f,-0.99711144f,-0.101193622f,0.991983175f},
    {0.997851253f,-0.130759105f,-0.980716467f,0.259272844f,0.946741164f},
    {0.987782538f,-0.307869345f,-0.89182663f,0.585831463f,0.709236324f},
    {0.969555974f,-0.474830121f,-0.737012744f,0.835774601f,0.327700704f},
    {0.943322003f,-0.626137197f,-0.527718663f,0.976414502f,-0.120383896f},
    {0.909297407f,-0.756802499f,-0.279415488f,0.989358246f,-0.54402113f},
    {0.867763162f,-0.86251837f,-0.0104578435f,0.872913003f,-0.857179284f},
    {0.819062173f,-0.939799726f,0.259272844f,0.64230758f,-0.99626267f},
    {0.763596833f,-0.986098766f,0.509838045f,0.327700704f,-0.933026373f},
    {0.701825023f,-0.999889255f,0.722715855f,-0.0297630969f,-0.680312395f},
    {0.634257078f,-0.980716467f,0.88217032f,-0.383334458f,-0.289441526f},
    {0.561450899f,-0.929212511f,0.976414502f,-0.686773062f,0.160208732f}
};

#if MNIST_S88_USE_NEON_FP16

namespace detail {

struct alignas(64) BasisH {
    alignas(16) __fp16 bcol_h[28][8];
    alignas(16) __fp16 brow_h[4][32];
};

constexpr BasisH make_basis_h() {
    BasisH B{};
    for (int i = 0; i < 28; ++i) {
        for (int j = 0; j < 5; ++j) {
            B.bcol_h[i][j] = static_cast<__fp16>(kBcol[i][j]);
            if (j < 4) B.brow_h[j][i] = static_cast<__fp16>(kBcol[i][j]);
        }
    }
    return B;
}

inline constexpr BasisH kBasisH = make_basis_h();

inline constexpr uint16_t kTailMasks[8][8] = {
    {0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0xffff, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xffff, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xffff, 0xffff},
    {0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0xffff},
};

inline void col_bounds_from_neon(uint8x16_t or_lo, uint8x16_t or_hi, int& c_min, int& c_max) {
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

inline bool row_nz_28(const uint8_t* __restrict p) {
    uint64_t a, b, c;
    uint32_t d;
    __builtin_memcpy(&a, p, 8);
    __builtin_memcpy(&b, p + 8, 8);
    __builtin_memcpy(&c, p + 16, 8);
    __builtin_memcpy(&d, p + 24, 4);
    return (a | b | c | d) != 0;
}

inline void compute_bbox_neon(const uint8_t* __restrict img,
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
        __builtin_memcpy(tail, p + 16, 12);
        or_hi = vorrq_u8(or_hi, vld1q_u8(tail));
    }
    col_bounds_from_neon(or_lo, or_hi, c_min, c_max);
}

template <bool First>
inline void accum_strip_4(float32x4_t& F_j2, float16x8_t m_h,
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
inline void accum_strip_3(float32x4_t& F_j2, float16x8_t m_h,
                          float16x8_t b0_h, float16x8_t b1_h, float16x8_t b2_h) {
    float32x4_t z = vdupq_n_f32(0);
    float32x4_t d0 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b0_h), m_h, b0_h);
    float32x4_t d1 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b1_h), m_h, b1_h);
    float32x4_t d2 = vfmlalq_high_f16(vfmlalq_low_f16(z, m_h, b2_h), m_h, b2_h);
    float32x4_t v = vpaddq_f32(vpaddq_f32(d0, d1), vpaddq_f32(d2, d2));
    if constexpr (First) F_j2 = v;
    else F_j2 = vaddq_f32(F_j2, v);
}

inline uint8x16_t load_strip10(const uint8_t* p, bool safe16) {
    if (__builtin_expect(safe16, 1)) return vld1q_u8(p);
    uint8_t tmp[16] = {};
    __builtin_memcpy(tmp, p, 10);
    return vld1q_u8(tmp);
}

#define MNIST_S88_FP16_ROW(row_u0, row_u1, row_h0, row_h2, row_j) do { \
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
    float16x8_t bh = vld1q_f16(kBasisH.bcol_h[row_j]); \
    m0_0 = vfmaq_laneq_f16(m0_0, p0, bh, 0); m0_1 = vfmaq_laneq_f16(m0_1, p0, bh, 1); \
    m0_2 = vfmaq_laneq_f16(m0_2, p0, bh, 2); m0_3 = vfmaq_laneq_f16(m0_3, p0, bh, 3); m0_4 = vfmaq_laneq_f16(m0_4, p0, bh, 4); \
    m1_0 = vfmaq_laneq_f16(m1_0, p1, bh, 0); m1_1 = vfmaq_laneq_f16(m1_1, p1, bh, 1); \
    m1_2 = vfmaq_laneq_f16(m1_2, p1, bh, 2); m1_3 = vfmaq_laneq_f16(m1_3, p1, bh, 3); m1_4 = vfmaq_laneq_f16(m1_4, p1, bh, 4); \
    m2_0 = vfmaq_laneq_f16(m2_0, p2, bh, 0); m2_1 = vfmaq_laneq_f16(m2_1, p2, bh, 1); \
    m2_2 = vfmaq_laneq_f16(m2_2, p2, bh, 2); m2_3 = vfmaq_laneq_f16(m2_3, p2, bh, 3); m2_4 = vfmaq_laneq_f16(m2_4, p2, bh, 4); \
} while (0)

template <bool Masked, bool First>
[[gnu::noinline]]
static void run_fp16_strip(const uint8_t* __restrict img,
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
        MNIST_S88_FP16_ROW(u0, u1, h0, h2, j);
        MNIST_S88_FP16_ROW(u1, u2, h1, h3, j + 1);
        u0 = u2; u1 = u3; h0 = h2; h1 = h3;
    }
    if (j <= j_safe_hi) {
        uint8x16_t u2 = vld1q_u8(img + (j + 2) * 28 + i);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        MNIST_S88_FP16_ROW(u0, u1, h0, h2, j);
        u0 = u1; u1 = u2; h0 = h1; h1 = h2;
    }
    if (j_hi == 25) {
        uint8x16_t u2 = load_strip10(img + 27 * 28 + i, i <= 12);
        int16x8_t h2 = vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(u2), vget_low_u8(vextq_u8(u2, u2, 1))));
        MNIST_S88_FP16_ROW(u0, u1, h0, h2, 25);
    }

    float16x8_t b0_h = vld1q_f16(kBasisH.brow_h[0] + i), b1_h = vld1q_f16(kBasisH.brow_h[1] + i);
    float16x8_t b2_h = vld1q_f16(kBasisH.brow_h[2] + i), b3_h = vld1q_f16(kBasisH.brow_h[3] + i);
    accum_strip_3<First>(F0[0], m0_0, b0_h, b1_h, b2_h);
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

#undef MNIST_S88_FP16_ROW

#define MNIST_S88_SCORE(sa, sb, sc, fv, lane, wptr) \
    sa = vfmaq_laneq_f32(sa, vld1q_f32((wptr) + 0), (fv), (lane)); \
    sb = vfmaq_laneq_f32(sb, vld1q_f32((wptr) + 4), (fv), (lane)); \
    sc = vfmaq_laneq_f32(sc, vld1q_f32((wptr) + 8), (fv), (lane));

inline int predict_neon(const uint8_t* __restrict img, const Weights& __restrict W) {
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
        run_fp16_strip<false, true>(img, i, j_lo, j_hi, dummy, F0, F1, F2);
        i += 8;
        for (; i <= i_vec8_end; i += 8) {
            run_fp16_strip<false, false>(img, i, j_lo, j_hi, dummy, F0, F1, F2);
        }
    } else {
        for (int k = 0; k < 5; ++k) {
            F0[k] = vdupq_n_f32(0);
            F1[k] = vdupq_n_f32(0);
            F2[k] = vdupq_n_f32(0);
        }
    }
    if (i <= i_hi) {
        run_fp16_strip<true, false>(img, 18, j_lo, j_hi, vld1q_u16(kTailMasks[i - 18]), F0, F1, F2);
    }

    static constexpr float kInv1024 = 1.0f / 1024.0f;
    static constexpr float kInv1M = 1.0f / 1048576.0f;

    if (__builtin_expect(has_c26, 0)) {
        for (int j = j_lo; j <= j_hi; ++j) {
            const uint8_t* r0 = img + j * 28, *r1 = r0 + 28, *r2 = r1 + 28;
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]) * kInv1024;
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27])) * kInv1024;
            float32x4_t bt = vld1q_f32(kBcol[26]);
            float32x4_t acc0 = vmulq_n_f32(bt, gx * gx);
            float32x4_t acc1 = vmulq_n_f32(bt, gx * gy);
            float32x4_t acc2 = vmulq_n_f32(bt, gy * gy);
            for (int j2 = 0; j2 < 5; ++j2) {
                float bj = kBcol[j][j2];
                F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
                F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
                F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
            }
        }
    }

    if (__builtin_expect(r_max >= 26, 0)) {
        const uint8_t* r0 = img + 26 * 28, *r1 = r0 + 28;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (int c = i_lo; c <= i_hi; ++c) {
            const float gx = static_cast<float>((r0[c + 2] + r1[c + 2]) - (r0[c] + r1[c]));
            float32x4_t bt = vld1q_f32(kBcol[c]);
            acc0 = vfmaq_n_f32(acc0, bt, (gx * kInv1024) * (gx * kInv1024));
            acc1 = vfmaq_n_f32(acc1, bt, gx * kInv1M);
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            float32x4_t bt = vld1q_f32(kBcol[26]);
            acc0 = vfmaq_n_f32(acc0, bt, (gx * kInv1024) * (gx * kInv1024));
            acc1 = vfmaq_n_f32(acc1, bt, gx * kInv1M);
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            float bj = kBcol[26][j2];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj);
            F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
        }
    }

    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0);
    float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0);

    #pragma clang loop unroll(disable)
    for (int j2 = 0; j2 < 5; ++j2) {
        MNIST_S88_SCORE(a0, a1, a2, F0[j2], 0, W.w0[j2][0]);
        MNIST_S88_SCORE(b0, b1, b2, F0[j2], 1, W.w0[j2][1]);
        MNIST_S88_SCORE(c0, c1, c2, F0[j2], 2, W.w0[j2][2]);
        MNIST_S88_SCORE(a0, a1, a2, F1[j2], 0, W.w1[j2][0]);
        MNIST_S88_SCORE(b0, b1, b2, F1[j2], 1, W.w1[j2][1]);
        MNIST_S88_SCORE(c0, c1, c2, F1[j2], 2, W.w1[j2][2]);
        MNIST_S88_SCORE(a0, a1, a2, F2[j2], 0, W.w2[j2][0]);
        MNIST_S88_SCORE(b0, b1, b2, F2[j2], 1, W.w2[j2][1]);
        MNIST_S88_SCORE(c0, c1, c2, F2[j2], 2, W.w2[j2][2]);
    }
    MNIST_S88_SCORE(a0, a1, a2, F0[1], 3, W.w0_13);

    alignas(16) float sc[12];
    vst1q_f32(sc + 0, vaddq_f32(a0, vaddq_f32(b0, c0)));
    vst1q_f32(sc + 4, vaddq_f32(a1, vaddq_f32(b1, c1)));
    vst1q_f32(sc + 8, vaddq_f32(a2, vaddq_f32(b2, c2)));
    int best = 0;
    float best_s = sc[0];
    for (int d = 1; d < 10; ++d) {
        if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    }
    return best;
}

#undef MNIST_S88_SCORE

} // namespace detail

#else

namespace detail {

// Portable scalar kernel (Cortex-M, ESP32, RISC-V, x86 — zero SIMD, zero libm, <1 KB stack).
inline int predict_scalar(const uint8_t* __restrict img, const Weights& __restrict W) {
    int r_min = 28, r_max = -1, c_min = 28, c_max = -1;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* p = img + r * 28;
        for (int c = 0; c < 28; ++c) {
            if (p[c]) {
                if (r < r_min) r_min = r;
                if (r > r_max) r_max = r;
                if (c < c_min) c_min = c;
                if (c > c_max) c_max = c;
            }
        }
    }
    if (r_max < 0) return 0;

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const bool has_c26 = (c_max >= 26);

    float F0[5][4] = {};
    float F1[5][3] = {};
    float F2[5][3] = {};

    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = img + j * 28;
        const uint8_t* r1 = r0 + 28;
        const uint8_t* r2 = r1 + 28;
        float acc0[4] = {}, acc1[3] = {}, acc2[3] = {};
        for (int i = i_lo; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const float* bt = kBcol[i];
            acc0[0] += bt[0] * p0; acc0[1] += bt[1] * p0; acc0[2] += bt[2] * p0; acc0[3] += bt[3] * p0;
            acc1[0] += bt[0] * p1; acc1[1] += bt[1] * p1; acc1[2] += bt[2] * p1;
            acc2[0] += bt[0] * p2; acc2[1] += bt[1] * p2; acc2[2] += bt[2] * p2;
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const float* bt = kBcol[26];
            acc0[0] += bt[0] * p0; acc0[1] += bt[1] * p0; acc0[2] += bt[2] * p0; acc0[3] += bt[3] * p0;
            acc1[0] += bt[0] * p1; acc1[1] += bt[1] * p1; acc1[2] += bt[2] * p1;
            acc2[0] += bt[0] * p2; acc2[1] += bt[1] * p2; acc2[2] += bt[2] * p2;
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            const float bj = kBcol[j][j2];
            F0[j2][0] += acc0[0] * bj; F0[j2][1] += acc0[1] * bj; F0[j2][2] += acc0[2] * bj; F0[j2][3] += acc0[3] * bj;
            F1[j2][0] += acc1[0] * bj; F1[j2][1] += acc1[1] * bj; F1[j2][2] += acc1[2] * bj;
            F2[j2][0] += acc2[0] * bj; F2[j2][1] += acc2[1] * bj; F2[j2][2] += acc2[2] * bj;
        }
    }

    if (r_max >= 26) {
        const uint8_t* r0 = img + 26 * 28;
        const uint8_t* r1 = r0 + 28;
        float acc0[4] = {}, acc1[3] = {};
        for (int c = i_lo; c <= i_hi; ++c) {
            const float gx = static_cast<float>((r0[c + 2] + r1[c + 2]) - (r0[c] + r1[c]));
            const float p0 = gx * gx;
            const float* bt = kBcol[c];
            acc0[0] += bt[0] * p0; acc0[1] += bt[1] * p0; acc0[2] += bt[2] * p0; acc0[3] += bt[3] * p0;
            acc1[0] += bt[0] * gx; acc1[1] += bt[1] * gx; acc1[2] += bt[2] * gx;
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float p0 = gx * gx;
            const float* bt = kBcol[26];
            acc0[0] += bt[0] * p0; acc0[1] += bt[1] * p0; acc0[2] += bt[2] * p0; acc0[3] += bt[3] * p0;
            acc1[0] += bt[0] * gx; acc1[1] += bt[1] * gx; acc1[2] += bt[2] * gx;
        }
        for (int j2 = 0; j2 < 5; ++j2) {
            const float bj = kBcol[26][j2];
            F0[j2][0] += acc0[0] * bj; F0[j2][1] += acc0[1] * bj; F0[j2][2] += acc0[2] * bj; F0[j2][3] += acc0[3] * bj;
            F1[j2][0] += acc1[0] * bj; F1[j2][1] += acc1[1] * bj; F1[j2][2] += acc1[2] * bj;
        }
    }

    float sc[10] = {};
    for (int j2 = 0; j2 < 5; ++j2) {
        for (int j1 = 0; j1 < 3; ++j1) {
            const float f0 = F0[j2][j1], f1 = F1[j2][j1], f2 = F2[j2][j1];
            const float* w0 = W.w0[j2][j1];
            const float* w1 = W.w1[j2][j1];
            const float* w2 = W.w2[j2][j1];
            for (int d = 0; d < 10; ++d) sc[d] += f0 * w0[d] + f1 * w1[d] + f2 * w2[d];
        }
    }
    for (int d = 0; d < 10; ++d) sc[d] += F0[1][3] * W.w0_13[d];

    int best = 0;
    float best_s = sc[0];
    for (int d = 1; d < 10; ++d) {
        if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    }
    return best;
}

} // namespace detail

#endif

// Classify a single 28x28 grayscale MNIST image (row-major uint8[784]). Returns 0..9.
inline int predict(const uint8_t* __restrict img, const Weights& __restrict W = kWeights) {
#if MNIST_S88_USE_NEON_FP16
    return detail::predict_neon(img, W);
#else
    return detail::predict_scalar(img, W);
#endif
}

} // namespace mnist::s88
