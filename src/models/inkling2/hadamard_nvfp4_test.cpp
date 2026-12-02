// src/models/inkling2/hadamard_nvfp4_test.cpp - CPU unit tests for normalized block-wise Walsh-Hadamard transforms
// (hadamard.cuh): orthogonality, self-inverse round-trip, inner-product invariance, env parsing, and deterministic
// NVFP4 quantization MSE / cosine / dynamic-range improvement on outlier-heavy tensors across H_16/H_32/H_64/H_128 vs RTN.
#include "basalt/kernels/hadamard.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

int failures = 0;

void check(const char* name, bool ok) {
    std::printf("%-52s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

// Reference UE4M3 (non-negative FP8 E4M3, max 448, min normal 2^-6, min subnormal 2^-9, round-to-nearest-even).
double ue4m3_quant(double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 448.0) return 448.0;
    if (x < (1.0 / 64.0)) {
        const double step = 1.0 / 512.0;
        return std::nearbyint(x / step) * step;
    }
    const double e = std::floor(std::log2(x));
    const double step = std::ldexp(1.0, (int) e - 3);
    const double q = std::nearbyint(x / step) * step;
    return std::min(448.0, q);
}

// Reference E2M1 RTNE matching nvfp4_planes.cu (e2m1_rtne).
double e2m1_quant(double x) {
    const double a = std::fabs(x);
    const double mag = a <= 0.25 ? 0.0
                     : a < 0.75  ? 0.5
                     : a <= 1.25 ? 1.0
                     : a < 1.75  ? 1.5
                     : a <= 2.5  ? 2.0
                     : a < 3.5   ? 3.0
                     : a <= 5.0  ? 4.0
                                 : 6.0;
    return x < 0.0 ? -mag : mag;
}

// Quantize a [rows x K] matrix to NVFP4 (global scale + 16-element UE4M3 block scales + E2M1 codes) and dequantize.
std::vector<double> nvfp4_roundtrip(const std::vector<double>& x, int rows, int K, bool per_row_gs) {
    std::vector<double> out(x.size(), 0.0);
    double global_amax = 0.0;
    if (!per_row_gs) {
        for (double v : x) global_amax = std::max(global_amax, std::fabs(v));
    }
    for (int r = 0; r < rows; ++r) {
        double amax = global_amax;
        if (per_row_gs) {
            amax = 0.0;
            for (int c = 0; c < K; ++c) amax = std::max(amax, std::fabs(x[(size_t) r * K + c]));
        }
        const double gs = amax > 0.0 ? amax / (6.0 * 448.0) : 1.0;
        for (int g = 0; g < K / 16; ++g) {
            double m = 0.0;
            for (int j = 0; j < 16; ++j) m = std::max(m, std::fabs(x[(size_t) r * K + g * 16 + j]));
            const double sd = ue4m3_quant(m / (6.0 * gs));
            const double inv = sd > 0.0 ? 1.0 / (sd * gs) : 0.0;
            for (int j = 0; j < 16; ++j) {
                const double q = e2m1_quant(x[(size_t) r * K + g * 16 + j] * inv);
                out[(size_t) r * K + g * 16 + j] = q * sd * gs;
            }
        }
    }
    return out;
}

void test_env_parsing() {
    check("parse_hadamard_env: null/empty/0 -> 0",
          parse_hadamard_env(nullptr) == 0 && parse_hadamard_env("") == 0 && parse_hadamard_env("0") == 0);
    check("parse_hadamard_env: 1 -> default (128)", parse_hadamard_env("1") == 128);
    check("parse_hadamard_env: 16/32/64/128",
          parse_hadamard_env("16") == 16 && parse_hadamard_env("32") == 32 &&
          parse_hadamard_env("64") == 64 && parse_hadamard_env("128") == 128);
    check("valid_hadamard_block",
          valid_hadamard_block(0) && valid_hadamard_block(16) && valid_hadamard_block(32) &&
          valid_hadamard_block(64) && valid_hadamard_block(128) &&
          !valid_hadamard_block(8) && !valid_hadamard_block(256) && !valid_hadamard_block(-1));
}

void test_orthogonality() {
    std::mt19937 rng(2026);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int K : {2304, 3072}) {
        const int R = 4;
        std::vector<double> x((size_t) R * K), w((size_t) R * K);
        for (double& v : x) v = nd(rng);
        for (double& v : w) v = nd(rng);
        for (int B : {16, 32, 64, 128}) {
            std::vector<double> hx = x, hw = w;
            hadamard_rows_cpu(hx.data(), R, K, B);
            hadamard_rows_cpu(hw.data(), R, K, B);

            // Inner-product invariance: <H(x), H(w)> == <x, w>
            double max_dot_err = 0.0;
            for (int r = 0; r < R; ++r) {
                double d_ref = 0.0, d_rot = 0.0;
                for (int c = 0; c < K; ++c) {
                    d_ref += x[(size_t) r * K + c] * w[(size_t) r * K + c];
                    d_rot += hx[(size_t) r * K + c] * hw[(size_t) r * K + c];
                }
                max_dot_err = std::max(max_dot_err, std::fabs(d_rot - d_ref) / std::max(std::fabs(d_ref), 1.0));
            }
            // Self-inverse round-trip: H(H(x)) == x
            std::vector<double> hhx = hx;
            hadamard_rows_cpu(hhx.data(), R, K, B);
            double max_rt_err = 0.0;
            for (size_t i = 0; i < x.size(); ++i) max_rt_err = std::max(max_rt_err, std::fabs(hhx[i] - x[i]));

            // Float32 round-trip
            std::vector<float> xf(x.begin(), x.end());
            std::vector<float> hhxf = xf;
            hadamard_rows_cpu(hhxf.data(), R, K, B);
            hadamard_rows_cpu(hhxf.data(), R, K, B);
            float max_f32_err = 0.0f;
            for (size_t i = 0; i < xf.size(); ++i) max_f32_err = std::max(max_f32_err, std::fabs(hhxf[i] - xf[i]));

            char label[96];
            std::snprintf(label, sizeof label, "FHT K=%d B=%d: ortho/dot/roundtrip", K, B);
            check(label, max_dot_err < 1e-12 && max_rt_err < 1e-12 && max_f32_err < 2e-6f);
        }
    }
}

void test_outlier_quantization_improvement() {
    // QuaRot/SmoothQuant outlier regime at Inkling-2-Mini width K=2304:
    // Activations have massive channel outliers (60x) paired with small weight columns (0.5x) inside 16-element blocks
    // whose neighbor channels hold 8x weight columns, so RTN crushes the outlier-weighted columns while H_32/H_64/H_128
    // diffuse both weight and activation outliers across multiple 16-element NVFP4 blocks.
    std::mt19937 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr int R = 128, T = 8, K = 2304;
    std::vector<double> W((size_t) R * K), X((size_t) T * K);
    for (double& v : W) v = nd(rng) * 0.05;
    for (double& v : X) v = nd(rng) * 0.5;
    for (int k = 0; k < 8; ++k) {
        const int ch = k * (K / 8) + 3;
        for (int r = 0; r < R; ++r) {
            W[(size_t) r * K + ch] *= 0.5;
            W[(size_t) r * K + ch + 1] *= 8.0;
        }
        for (int t = 0; t < T; ++t) X[(size_t) t * K + ch] *= 60.0;
    }

    std::vector<double> Y_ref((size_t) T * R, 0.0);
    double ref_n2 = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) acc += X[(size_t) t * K + c] * W[(size_t) r * K + c];
            Y_ref[(size_t) t * R + r] = acc;
            ref_n2 += acc * acc;
        }
    }

    struct Metric { double w4a16_rel, w4a16_cos, w4a4_rel, w_amax, x_amax; };
    auto eval = [&](int B) -> Metric {
        std::vector<double> Wr = W, Xr = X;
        if (B > 0) {
            hadamard_rows_cpu(Wr.data(), R, K, B);
            hadamard_rows_cpu(Xr.data(), T, K, B);
        }
        double w_amax = 0.0, x_amax = 0.0;
        for (double v : Wr) w_amax = std::max(w_amax, std::fabs(v));
        for (double v : Xr) x_amax = std::max(x_amax, std::fabs(v));
        const std::vector<double> Wq = nvfp4_roundtrip(Wr, R, K, false);
        const std::vector<double> Xq = nvfp4_roundtrip(Xr, T, K, true);
        double e16 = 0.0, e4 = 0.0, dot16 = 0.0, n16 = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < R; ++r) {
                double a16 = 0.0, a4 = 0.0;
                for (int c = 0; c < K; ++c) {
                    a16 += Xr[(size_t) t * K + c] * Wq[(size_t) r * K + c];
                    a4 += Xq[(size_t) t * K + c] * Wq[(size_t) r * K + c];
                }
                const double y = Y_ref[(size_t) t * R + r];
                e16 += (a16 - y) * (a16 - y);
                e4 += (a4 - y) * (a4 - y);
                dot16 += a16 * y;
                n16 += a16 * a16;
            }
        }
        return {std::sqrt(e16 / ref_n2), dot16 / std::sqrt(n16 * ref_n2), std::sqrt(e4 / ref_n2), w_amax, x_amax};
    };

    const Metric m0 = eval(0);
    const Metric m16 = eval(16);
    const Metric m32 = eval(32);
    const Metric m64 = eval(64);
    const Metric m128 = eval(128);
    std::printf("  NVFP4 outlier diffusion (K=2304):\n");
    auto show = [](const char* tag, const Metric& m) {
        std::printf("    %-6s W4A16_rel=%.4f cos=%.6f  W4A4_rel=%.4f  W_amax=%.3f  X_amax=%.3f\n",
                    tag, m.w4a16_rel, m.w4a16_cos, m.w4a4_rel, m.w_amax, m.x_amax);
    };
    show("RTN", m0);
    show("H_16", m16);
    show("H_32", m32);
    show("H_64", m64);
    show("H_128", m128);

    check("H_32 improves W4A16 MSE & cosine over RTN", m32.w4a16_rel < m0.w4a16_rel && m32.w4a16_cos > m0.w4a16_cos);
    check("H_64 improves W4A16 MSE & cosine over H_32", m64.w4a16_rel < m32.w4a16_rel && m64.w4a16_cos > m32.w4a16_cos);
    check("H_128 improves W4A16 & W4A4 MSE over RTN & H_64",
          m128.w4a16_rel < m64.w4a16_rel && m128.w4a4_rel < m0.w4a4_rel && m128.w4a16_cos > m64.w4a16_cos);
    check("H_32/H_64/H_128 reduce W_amax and X_amax > 3x",
          m32.w_amax < m0.w_amax / 3.0 && m32.x_amax < m0.x_amax / 3.0 &&
          m64.w_amax < m0.w_amax / 3.0 && m64.x_amax < m0.x_amax / 4.0 &&
          m128.w_amax < m0.w_amax / 4.0 && m128.x_amax < m0.x_amax / 6.0);
}

}  // namespace

int main() {
    test_env_parsing();
    test_orthogonality();
    test_outlier_quantization_improvement();
    std::printf("inkling2_hadamard_nvfp4_test: %d failures\n", failures);
    return failures ? 1 : 0;
}
