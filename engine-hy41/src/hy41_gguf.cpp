#include "hy41_gguf.hpp"
#include "../../engine-ds4/src/ds4_tables.h"
#include "../../engine-ds4/src/ds41_tables.h"
#include <cstring>
#include <immintrin.h>

namespace hy41::iq {
const Grids& grids() {
    static const Grids table = [] {
        Grids g{};
        auto expand = [](unsigned code) {
            constexpr uint8_t levels[] = {8, 25, 43};
            uint64_t v = 0;
            for (int i = 0; i < 8; ++i) v |= uint64_t(levels[(code >> (2 * i)) & 3]) << (8 * i);
            return v;
        };
        for (int i = 0; i < 256; ++i) g.xxs[i] = expand(ds4::iq2xxs_code[i]);
        for (int i = 0; i < 1024; ++i) g.s[i] = expand(ds4::iq2s_code[i]);
        std::memcpy(g.xs, ds4::iq2xs_grid, sizeof(g.xs));
        std::memcpy(g.iq3, ds4::iq3xxs_grid, sizeof(g.iq3));
        return g;
    }();
    return table;
}

Model::Model(const GgufMin& main, const GgufMin& table) : engram(table.t("per_layer_token_embd.weight")) {
    if (engram.type != G_MXFP4 || engram.n_dims != 2 || engram.ne[0] != EDIM || engram.ne[1] != 660006416)
        throw std::runtime_error("hy41: expected the 96-column MXFP4 Engram table");
    for (int l = 1; l < NL; ++l) {
        int j = 0;
        for (const char* kind : {"gate", "up", "down"}) {
            const GTensor& t = main.t("blk." + std::to_string(l) + ".ffn_" + kind + "_exps.weight");
            if (t.n_dims != 3 || t.ne[0] != LAT || t.ne[1] != LAT || t.ne[2] != NE)
                throw std::runtime_error("hy41: bad shape for " + t.name);
            dispatch(t.type, [](auto) {});
            layers[l][j++] = {t.data, t.type, int(t.row_bytes())};
        }
        if (layers[l][0].type != layers[l][1].type)
            throw std::runtime_error("hy41: gate and up have different types in layer " + std::to_string(l));
    }
}
Expert Model::expert(int layer, int id) const {
    if (layer < 1 || layer >= NL || id < 0 || id >= NE) throw std::out_of_range("hy41: bad expert index");
    auto m = layers[layer];
    for (auto& w : m) w.data += id * w.bytes();
    return {m[0], m[1], m[2]};
}

static float fp32(uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Dequantize directly to AVX lanes. A dot needs no materialized row.
template<int Q, bool Dot> static float product(const uint8_t* p, int n, const float* x, float* y) {
    const Grids& g = grids();
    const __m256i bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    __m256 sum = _mm256_setzero_ps();
    for (int a = 0; a < n; a += 8 * groups<Q>, p += block_bytes<Q>) {
        const float d = _cvtsh_ss(u16(p));
        for (int j = 0; j < groups<Q>; ++j) {
            const Group v = unpack<Q>(p, j, g);
            const __m256i m = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(v.mag));
            const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(v.neg)), bits);
            const __m256i s = _mm256_sub_epi32(_mm256_xor_si256(m, neg), neg);
            const __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(d * v.mul));
            if constexpr (Dot) sum = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + a + j * 8), sum);
            else _mm256_storeu_ps(y + a + j * 8, w);
        }
    }
    __m128 z = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    z = _mm_hadd_ps(z, z);
    return _mm_cvtss_f32(_mm_hadd_ps(z, z));
}
float dot(const Matrix& m, int r, const float* x) {
    if (r < 0 || r >= LAT) throw std::out_of_range("hy41: bad expert row");
    return dispatch(m.type, [&](auto q) { return product<q, true>(m.data + r * m.stride, LAT, x, nullptr); });
}

void row(const GTensor& t, size_t index, float* dst) {
    const size_t stride = t.row_bytes();
    if (index >= t.nbytes / stride) throw std::out_of_range("hy41: bad row of " + t.name);
    const uint8_t* p = t.data + index * stride;
    const int n = int(t.ne[0]);
    const GTypeInfo ti = gtype_info(t.type);
    if (t.type == G_F32) return void(std::memcpy(dst, p, stride));
    if (t.type == G_BF16) {
        for (int i = 0; i < n; ++i) dst[i] = fp32(u16(p + i * 2) << 16);
        return;
    }
    static constexpr uint32_t iq3s[512] = {
#include "hy41_iq3s.inc"
    };
    constexpr int iq4[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    constexpr int mx[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int i = 0; i < n; i += ti.block, p += ti.bytes) {
        float* y = dst + i;
        const float d = t.type == G_MXFP4 ? fp32(p[0] < 2 ? 0x200000u << p[0] : (p[0] - 1u) << 23) : _cvtsh_ss(u16(p));
        switch (t.type) {
            case G_Q8_0:
                for (int j = 0; j < 32; ++j) y[j] = d * int8_t(p[2 + j]);
                break;
            case G_MXFP4:
                for (int j = 0; j < 32; ++j) y[j] = d * mx[(p[1 + j % 16] >> (4 * (j / 16))) & 15];
                break;
            case G_IQ4_XS:
                for (int k = 0; k < 8; ++k) {
                    const int lo = (p[4 + k / 2] >> (4 * (k % 2))) & 15;
                    const float a = d * (lo + 16 * int((u16(p + 2) >> (2 * k)) & 3) - 32);
                    for (int j = 0; j < 32; ++j) y[k * 32 + j] = a * iq4[(p[8 + k * 16 + j % 16] >> (4 * (j / 16))) & 15];
                }
                break;
            case G_Q4_K: {
                const uint8_t* s = p + 4;
                for (int k = 0; k < 8; ++k) {
                    const int sc = k < 4 ? s[k] & 63 : (s[k + 4] & 15) | ((s[k - 4] >> 2) & 48);
                    const int mn = k < 4 ? s[k + 4] & 63 : (s[k + 4] >> 4) | ((s[k] >> 2) & 48);
                    const float a = d * sc, b = _cvtsh_ss(u16(p + 2)) * mn;
                    for (int j = 0; j < 32; ++j) y[k * 32 + j] = a * ((p[16 + k / 2 * 32 + j] >> (4 * (k % 2))) & 15) - b;
                }
                break;
            }
            case G_IQ3_S:
                for (int k = 0; k < 64; ++k) {
                    const unsigned code = p[2 + k] + 256 * ((p[66 + k / 8] >> (k % 8)) & 1);
                    const int sc = (p[106 + k / 16] >> (4 * ((k / 8) % 2))) & 15;
                    const int neg = p[74 + k / 2] >> (4 * (k % 2));
                    for (int j = 0; j < 4; ++j) {
                        const int v = (iq3s[code] >> (8 * j)) & 255;
                        y[k * 4 + j] = d * (1 + 2 * sc) * ((neg >> j) & 1 ? -v : v);
                    }
                }
                break;
            default:
                dispatch(t.type, [&](auto q) { product<q, false>(p, n, nullptr, dst); });
                return;
        }
    }
}
} // namespace hy41::iq
