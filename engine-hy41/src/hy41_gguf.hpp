// Read a row or address a complete expert without repacking the GGUF.
#pragma once
#include "gguf_min.hpp"
#include "hy41_shapes.h"
#include <array>
#include <stdexcept>
#include <type_traits>

namespace hy41::iq {
using namespace q4e;

struct Grids {
    uint64_t xxs[256], xs[512], s[1024];
    uint32_t iq3[256];
};
const Grids& grids();

struct Matrix {
    const uint8_t* data;
    uint32_t type;
    int stride;
    size_t bytes() const { return size_t(stride) * LAT; }
};
struct Expert { Matrix gate, up, down; };

// Borrows mappings from main and table. Check layout once, before placing experts.
class Model {
    std::array<std::array<Matrix, 3>, NL> layers{};
public:
    const GTensor& engram;
    Model(const GgufMin& main, const GgufMin& table);
    Expert expert(int layer, int id) const;
};
void row(const GTensor& t, size_t index, float* dst);
float dot(const Matrix& m, int row, const float* x);

// Each group of eight has one sign mask, eight byte magnitudes and a multiplier
// of the block's FP16 scale. GGUF blocks are only two-byte aligned.
#ifdef __CUDACC__
#define IQ_INLINE __host__ __device__ __forceinline__
#else
#define IQ_INLINE inline
#endif
IQ_INLINE unsigned u16(const uint8_t* p) { return p[0] | (unsigned(p[1]) << 8); }
IQ_INLINE unsigned u32(const uint8_t* p) { return u16(p) | (u16(p + 2) << 16); }
IQ_INLINE unsigned signs(unsigned s) {
    s &= 127;
#ifdef __CUDA_ARCH__
    return s | ((__popc(s) & 1) << 7);
#else
    return s | (__builtin_parity(s) << 7);
#endif
}
struct Group { uint64_t mag; unsigned neg; float mul; };
template<int Q> constexpr int block_bytes = Q == G_Q1_0 ? 18 : Q == G_IQ2_XXS ? 66 :
    Q == G_IQ2_XS ? 74 : Q == G_IQ2_S ? 82 : 98;
template<int Q> constexpr int groups = Q == G_Q1_0 ? 16 : 32;

template<int Q> IQ_INLINE Group unpack(const uint8_t* b, int j, const Grids& g) {
    static_assert(Q == G_Q1_0 || Q == G_IQ2_XXS || Q == G_IQ2_XS || Q == G_IQ2_S || Q == G_IQ3_XXS);
    if constexpr (Q == G_Q1_0) {
        return {0x0101010101010101ull, unsigned(b[2 + j] ^ 255), 1.f};
    } else if constexpr (Q == G_IQ2_XXS || Q == G_IQ3_XXS) {
        const uint8_t* p = b + 2 + (j / 4) * 8;
        const unsigned a = u32(Q == G_IQ2_XXS ? p + 4 : b + 66 + (j / 4) * 4);
        const unsigned neg = signs(a >> (7 * (j % 4)));
        const float m = (a >> 28) + 0.5f;
        if constexpr (Q == G_IQ2_XXS) return {g.xxs[p[j % 4]], neg, m * 0.25f};
        const uint8_t* q = b + 2 + 2 * j;
        return {g.iq3[q[0]] | (uint64_t(g.iq3[q[1]]) << 32), neg, m * 0.5f};
    } else {
        const int sc = (b[block_bytes<Q> - 8 + j / 4] >> (4 * ((j / 2) % 2))) & 15;
        const float m = (sc + 0.5f) * 0.25f;
        if constexpr (Q == G_IQ2_XS) {
            const unsigned q = u16(b + 2 + 2 * j);
            return {g.xs[q & 511], signs(q >> 9), m};
        }
        const unsigned hi = (b[66 + j / 4] >> (2 * (j % 4))) & 3;
        return {g.s[b[2 + j] + 256 * hi], b[34 + j], m};
    }
}
#undef IQ_INLINE

// One dispatch per product, not per block. Gate and up share a type; down need not.
template<class F> decltype(auto) dispatch(uint32_t q, F f) {
    switch (q) {
        case G_Q1_0: return f(std::integral_constant<int, G_Q1_0>{});
        case G_IQ2_XXS: return f(std::integral_constant<int, G_IQ2_XXS>{});
        case G_IQ2_XS: return f(std::integral_constant<int, G_IQ2_XS>{});
        case G_IQ2_S: return f(std::integral_constant<int, G_IQ2_S>{});
        case G_IQ3_XXS: return f(std::integral_constant<int, G_IQ3_XXS>{});
        default: throw std::runtime_error("hy41: not a supported routed GGUF type: " + std::to_string(q));
    }
}
} // namespace hy41::iq
