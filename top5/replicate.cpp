#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

static std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80) { cp = c; i += 1; }
        else if ((c & 0xE0) == 0xC0) { cp = ((c & 0x1F) << 6) | (s[i+1] & 0x3F); i += 2; }
        else if ((c & 0xF0) == 0xE0) { cp = ((c & 0x0F) << 12) | ((s[i+1] & 0x3F) << 6) | (s[i+2] & 0x3F); i += 3; }
        else { cp = ((c & 0x07) << 18) | ((s[i+1] & 0x3F) << 12) | ((s[i+2] & 0x3F) << 6) | (s[i+3] & 0x3F); i += 4; }
        out.push_back(cp);
    }
    return out;
}

static std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; std::exit(1); }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Failed to open " << path << "\n"; std::exit(1); }
    return std::string(std::istreambuf_iterator<char>(f), {});
}

static void write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
}

static std::vector<uint8_t> encode_jelly(const std::string& text, const std::unordered_map<uint32_t, uint8_t>& cp2byte) {
    std::vector<uint8_t> out;
    for (uint32_t cp : utf8_to_codepoints(text)) {
        if (cp == '\n') { out.push_back(0x7f); continue; }
        auto it = cp2byte.find(cp);
        if (it == cp2byte.end()) {
            std::cerr << "Unknown Jelly codepoint: U+" << std::hex << cp << std::dec << "\n";
            std::exit(1);
        }
        out.push_back(it->second);
    }
    return out;
}

static std::vector<uint8_t> extract_weights(const std::vector<uint8_t>& jelly) {
    // Jelly code page: 0xfe = “, 0xfc = ‘
    auto it1 = std::find(jelly.begin(), jelly.end(), 0xfe);
    auto it2 = std::find(it1 + 1, jelly.end(), 0xfc);
    if (it1 == jelly.end() || it2 == jelly.end()) {
        std::cerr << "Could not find weight string in jelly bytes\n";
        std::exit(1);
    }
    return std::vector<uint8_t>(it1 + 1, it2);
}

using Weights = std::array<std::vector<double>, 10>;

static Weights build_weights(const std::vector<uint8_t>& wbytes) {
    Weights W;
    for (int d = 0; d < 10; ++d) {
        W[d].resize(wbytes.size());
        for (size_t i = 0; i < wbytes.size(); ++i) {
            __uint128_t p = 1;
            for (int k = 0; k < d + 1; ++k) p *= wbytes[i];
            W[d][i] = std::sin(static_cast<double>(p));
        }
    }
    return W;
}

static int argmax_scores(const Weights& W, const std::vector<double>& F) {
    int best = 0;
    double best_s = -1e300;
    for (int d = 0; d < 10; ++d) {
        double s = 0.0;
        const size_t n = std::min(W[d].size(), F.size());
        for (size_t i = 0; i < n; ++i) s += W[d][i] * F[i];
        if (s > best_s) { best_s = s; best = d; }
    }
    return best;
}

using Mat = std::vector<std::vector<double>>;

static Mat mul_jelly(const Mat& a, const Mat& b) {
    size_t nr = std::max(a.size(), b.size());
    Mat out(nr);
    for (size_t r = 0; r < nr; ++r) {
        if (r < a.size() && r < b.size()) {
            size_t nc = std::max(a[r].size(), b[r].size());
            out[r].resize(nc);
            for (size_t c = 0; c < nc; ++c) {
                if (c < a[r].size() && c < b[r].size()) out[r][c] = a[r][c] * b[r][c];
                else if (c < a[r].size()) out[r][c] = a[r][c];
                else out[r][c] = b[r][c];
            }
        } else if (r < a.size()) {
            out[r] = a[r];
        } else {
            out[r] = b[r];
        }
    }
    return out;
}

static double dot_vec(const std::vector<double>& a, const std::vector<double>& b) {
    size_t n = std::min(a.size(), b.size());
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

static Mat make_basis(int rows, int cols, double divisor) {
    Mat B(rows, std::vector<double>(cols));
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < cols; ++i)
            B[j][i] = std::sin(static_cast<double>((i + 1) * (j + 1)) / divisor);
    return B;
}

// Squeeze order: ((j2 * width) + j1) * 3 + k  (used by ke_vgeniy 96B & _Wolfino 128B)
static std::vector<double> squeeze_order(const std::array<Mat, 3>& P, const Mat& B) {
    int w = static_cast<int>(B.size());
    std::vector<std::array<std::vector<double>, 3>> once(w);
    for (int j1 = 0; j1 < w; ++j1) {
        for (int k = 0; k < 3; ++k) {
            once[j1][k].resize(P[k].size());
            for (size_t r = 0; r < P[k].size(); ++r)
                once[j1][k][r] = dot_vec(P[k][r], B[j1]);
        }
    }
    std::vector<double> F;
    F.reserve(w * w * 3);
    for (int j2 = 0; j2 < w; ++j2)
        for (int j1 = 0; j1 < w; ++j1)
            for (int k = 0; k < 3; ++k)
                F.push_back(dot_vec(once[j1][k], B[j2]));
    return F;
}

// Project order: ((j1 * 3) + k) * width + j2  (used by SanderGi 88B, 126B & SolsticeEm 128B)
static std::vector<double> project_order(const std::array<Mat, 3>& P, const Mat& B) {
    int w = static_cast<int>(B.size());
    std::vector<double> F;
    F.reserve(w * 3 * w);
    for (int j1 = 0; j1 < w; ++j1) {
        for (int k = 0; k < 3; ++k) {
            const Mat& m = P[k];
            size_t R = m.size();
            size_t C = 0;
            for (const auto& row : m) C = std::max(C, row.size());
            std::vector<double> col_dots(C, 0.0);
            for (size_t r = 0; r < R; ++r) {
                double br = B[j1][r];
                for (size_t c = 0; c < m[r].size(); ++c) col_dots[c] += br * m[r][c];
            }
            for (int j2 = 0; j2 < w; ++j2) F.push_back(dot_vec(col_dots, B[j2]));
        }
    }
    return F;
}

// 1) SanderGi 88B (no skew, +ƝZ+ƝµḊ_,IŒċP€, width=5, div=11)
static int pred_sandergi88(const uint8_t* img, const Weights& W, const Mat& B5_11) {
    double z1[27][28];
    for (int r = 0; r < 27; ++r)
        for (int c = 0; c < 28; ++c)
            z1[r][c] = static_cast<double>(img[r*28 + c]) + static_cast<double>(img[(r+1)*28 + c]);
    double T[27][27];
    for (int c = 0; c < 27; ++c)
        for (int r = 0; r < 27; ++r)
            T[c][r] = z1[r][c] + z1[r][c+1];
    Mat gx(27, std::vector<double>(27)), gy(27, std::vector<double>(26));
    for (int i = 0; i < 26; ++i)
        for (int j = 0; j < 27; ++j) gx[i][j] = T[i+1][j] - T[i][j];
    for (int j = 0; j < 27; ++j) gx[26][j] = T[26][j];
    for (int i = 0; i < 27; ++i)
        for (int j = 0; j < 26; ++j) gy[i][j] = T[i][j+1] - T[i][j];
    std::array<Mat, 3> P = { mul_jelly(gx, gx), mul_jelly(gx, gy), mul_jelly(gy, gy) };
    return argmax_scores(W, project_order(P, B5_11));
}

// 2) ke_vgeniy 96B (no skew, 2-step gradients, width=5, div=11)
static int pred_kevgeniy96(const uint8_t* img, const Weights& W, const Mat& B5_11) {
    Mat down(27, std::vector<double>(26));
    for (int c = 0; c < 27; ++c)
        for (int r = 0; r < 26; ++r)
            down[c][r] = static_cast<double>(img[(r+2)*28 + c + 1]) - static_cast<double>(img[r*28 + c + 1]);
    Mat along(26, std::vector<double>(27));
    for (int c = 0; c < 26; ++c)
        for (int r = 0; r < 27; ++r)
            along[c][r] = static_cast<double>(img[(r+1)*28 + c + 2]) - static_cast<double>(img[(r+1)*28 + c]);
    std::array<Mat, 3> P = { mul_jelly(down, down), mul_jelly(down, along), mul_jelly(along, along) };
    return argmax_scores(W, squeeze_order(P, B5_11));
}

// 3 & 4) SanderGi 126B & SolsticeEm73365 128B (skew / 1e6, +ƝZ+ƝµḊ_,IŒċP€, width=6, div=11)
static int pred_jellywide(const uint8_t* img, const Weights& W, const Mat& B6_11) {
    double skew = 0.0;
    for (int r = 0; r < 28; ++r) {
        double row_dot = 0.0;
        for (int c = 0; c < 28; ++c) row_dot += static_cast<double>(img[r*28 + c]) * (c - 14);
        skew += row_dot * (r - 14);
    }
    int shifts[29];
    for (int i = 0; i < 29; ++i) shifts[i] = static_cast<int>(std::floor(skew * (i - 14) / 1e6));
    double Y[29][28];
    for (int r = 0; r < 28; ++r) {
        int s = ((shifts[r] % 28) + 28) % 28;
        for (int c = 0; c < 28; ++c) Y[r][c] = static_cast<double>(img[r*28 + ((c + s) % 28)]);
    }
    for (int c = 0; c < 28; ++c) Y[28][c] = static_cast<double>(shifts[28]);
    double z1[28][28];
    for (int r = 0; r < 28; ++r)
        for (int c = 0; c < 28; ++c) z1[r][c] = Y[r][c] + Y[r+1][c];
    double T[27][28];
    for (int c = 0; c < 27; ++c)
        for (int r = 0; r < 28; ++r) T[c][r] = z1[r][c] + z1[r][c+1];
    Mat gx(27, std::vector<double>(28)), gy(27, std::vector<double>(27));
    for (int i = 0; i < 26; ++i)
        for (int j = 0; j < 28; ++j) gx[i][j] = T[i+1][j] - T[i][j];
    for (int j = 0; j < 28; ++j) gx[26][j] = T[26][j];
    for (int i = 0; i < 27; ++i)
        for (int j = 0; j < 27; ++j) gy[i][j] = T[i][j+1] - T[i][j];
    std::array<Mat, 3> P = { mul_jelly(gx, gx), mul_jelly(gx, gy), mul_jelly(gy, gy) };
    return argmax_scores(W, project_order(P, B6_11));
}

// 5) _Wolfino 128B (skew / total, 2-step gradients, width=5, div=10)
static int pred_wolfino128(const uint8_t* img, const Weights& W, const Mat& B5_10) {
    double total = 0.0;
    for (int i = 0; i < 784; ++i) total += static_cast<double>(img[i]);
    if (total == 0.0) return 0;
    double skew = 0.0;
    for (int r = 0; r < 28; ++r) {
        double rd = 0.0;
        for (int c = 0; c < 28; ++c) rd += static_cast<double>(img[r*28 + c]) * ((c - 14) / 3.0);
        skew += rd * ((r - 14) / 3.0);
    }
    double Y[28][28];
    for (int r = 0; r < 28; ++r) {
        int sh = static_cast<int>(std::floor(skew * ((r - 14) / 3.0) / total));
        int s = ((sh % 28) + 28) % 28;
        for (int c = 0; c < 28; ++c) Y[r][c] = static_cast<double>(img[r*28 + ((c + s) % 28)]);
    }
    Mat gx(28);
    for (int r = 0; r < 27; ++r) {
        gx[r].resize(26);
        for (int c = 0; c < 26; ++c) gx[r][c] = Y[r+1][c+2] - Y[r+1][c];
    }
    Mat gy(26, std::vector<double>(27));
    for (int r = 0; r < 26; ++r)
        for (int c = 0; c < 27; ++c) gy[r][c] = Y[r+2][c+1] - Y[r][c+1];
    std::array<Mat, 3> P = { mul_jelly(gx, gx), mul_jelly(gx, gy), mul_jelly(gy, gy) };
    return argmax_scores(W, squeeze_order(P, B5_10));
}

int main(int argc, char** argv) {
    const std::string base = (argc > 1) ? std::string(argv[1]) : ".";
    auto page_cps = utf8_to_codepoints(read_file_str(base + "/top5/page.txt"));
    std::unordered_map<uint32_t, uint8_t> cp2byte;
    for (size_t i = 0; i < page_cps.size(); ++i) cp2byte[page_cps[i]] = static_cast<uint8_t>(i);

    // Encode tweet programs to exact Jelly code-page bytes
    for (const std::string& stem : {"02_ke_vgeniy_96b", "04_solstice_128b", "05_wolfino_128b"}) {
        auto txt = read_file_str(base + "/top5/" + stem + ".txt");
        auto raw = encode_jelly(txt, cp2byte);
        write_file_bytes(base + "/top5/" + stem + ".jelly", raw);
    }

    auto images = read_file_bytes(base + "/mnist-data/t10k-images-idx3-ubyte");
    auto labels = read_file_bytes(base + "/mnist-data/t10k-labels-idx1-ubyte");
    const uint8_t* img_ptr = images.data() + 16;
    const uint8_t* lbl_ptr = labels.data() + 8;

    auto B5_11 = make_basis(5, 28, 11.0);
    auto B6_11 = make_basis(6, 28, 11.0);
    auto B5_10 = make_basis(5, 28, 10.0);

    struct Entry {
        int rank;
        std::string name;
        std::string file;
        int expected_correct;
        std::string ref_pred;
        int kind;
    };
    std::vector<Entry> entries = {
        {1, "SanderGi",        "01_sandergi_88b.jelly",  9523, base + "/MNIST-Golf/model88.jelly.pred",  1},
        {2, "ke_vgeniy",       "02_ke_vgeniy_96b.jelly", 9513, "",                                       2},
        {3, "SanderGi",        "03_sandergi_126b.jelly", 9721, base + "/MNIST-Golf/model126.jelly.pred", 3},
        {4, "SolsticeEm73365", "04_solstice_128b.jelly", 9718, "",                                       3},
        {5, "_Wolfino",        "05_wolfino_128b.jelly",  9666, "",                                       5},
    };

    for (const auto& e : entries) {
        auto raw = read_file_bytes(base + "/top5/" + e.file);
        auto W = build_weights(extract_weights(raw));
        auto t0 = std::chrono::steady_clock::now();
        int correct = 0;
        std::vector<uint8_t> preds(10000);
        for (int i = 0; i < 10000; ++i) {
            const uint8_t* x = img_ptr + i * 784;
            int p = 0;
            if (e.kind == 1) p = pred_sandergi88(x, W, B5_11);
            else if (e.kind == 2) p = pred_kevgeniy96(x, W, B5_11);
            else if (e.kind == 3) p = pred_jellywide(x, W, B6_11);
            else p = pred_wolfino128(x, W, B5_10);
            preds[i] = static_cast<uint8_t>(p);
            if (p == lbl_ptr[i]) ++correct;
        }
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        std::string ref_note = "";
        if (!e.ref_pred.empty() && std::ifstream(e.ref_pred).good()) {
            auto ref = read_file_bytes(e.ref_pred);
            ref_note = (ref == preds) ? " [10000/10000 match .pred]" : " [MISMATCH .pred]";
        }
        std::printf("#%d %-16s %3zuB  %5d/10000 (%.2f%%) expected=%d  %lldms%s\n",
            e.rank, e.name.c_str(), raw.size(), correct, correct / 100.0, e.expected_correct, (long long)ms, ref_note.c_str());
    }
    return 0;
}
