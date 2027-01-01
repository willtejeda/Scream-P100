// Whole experts, packed as gate | up | down in their original GGUF formats.
// A tile holds one expert's consecutive entries in picks, never token padding.
#pragma once
#include "hy41_gguf.hpp"
#include "hy41_pf8.cuh"

namespace hy41::iq {
constexpr int Batch = 64;
struct Tile { const uint8_t* base; int first, n; };
struct Work {
    const Grids* grid;
    const int* picks;       // sorted indices into [token][TK]
    const __half* x;        // [token][LAT], x_at layout as in k_ex8
    const float* xs;        // restore scale for each input row
    const float* weights;   // indexed by pick, not tile position
    __half* hidden;         // [sorted position][FE], x_at layout
    float* y;               // [pick][LAT], unpermuted
    int down_offset;
};

template<int Q> constexpr int row_bytes = LAT / (8 * groups<Q>) * block_bytes<Q>;

// Construct (i, i+4) in half2. 0x6400 has unit ULP, so subtracting 1024
// recovers the exact unsigned byte before applying signs and group scale.
__device__ __forceinline__ __half2 pair(Group g, int i) {
    const unsigned m = (unsigned(g.mag) >> (8 * i) & 255) | ((unsigned(g.mag >> 32) >> (8 * i) & 255) << 16);
    const unsigned s = ((g.neg >> i) & 1) << 15 | ((g.neg >> (4 + i)) & 1) << 31;
    const __half2 a = __hadd2(as_h2(m | 0x64006400u), as_h2(0xe400e400u));
    return as_h2(h2_bits(a) ^ s);
}
__device__ __forceinline__ __half activate(float gate, float up) {
    const float g = fminf(gate, CLAMP), u = fmaxf(-CLAMP, fminf(CLAMP, up));
    return __float2half_rn(0.5f * g * sigm(g) * u);
}

// Windows: a warp owns a row. Reduce in FP32; each lane takes eight adjacent
// columns of each 256-column stripe. Q1_0 has two blocks per stripe.
template<int Q> __device__ __forceinline__ float warp_dot(const uint8_t* w, const __half* x, const Grids& grid) {
    const int lane = threadIdx.x & 31;
    float sum = 0;
#pragma unroll 2
    for (int a = 0; a < LAT / 8; a += 32) {
        const int j = a + lane;
        const uint8_t* b = w + j / groups<Q> * block_bytes<Q>;
        const Group v = unpack<Q>(b, j % groups<Q>, grid);
        const float d = __half2float(__ushort_as_half(u16(b))) * v.mul;
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(x) + j);
        const unsigned xx[4] = {u.x, u.y, u.z, u.w};
        __half2 h = as_h2(0);
#pragma unroll
        for (int i = 0; i < 4; ++i) h = __hfma2(pair(v, i), as_h2(xx[i]), h);
        const float2 f = __half22float2(h);
        sum = fmaf(d, f.x + f.y, sum);
    }
#pragma unroll
    for (int i = 16; i; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
    return sum;
}

template<int Q, bool GU> __global__ void window(const Tile* tiles, Work a) {
    const Tile t = tiles[blockIdx.y];
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const uint8_t* w = t.base + (GU ? 0 : a.down_offset) + r * row_bytes<Q>;
    for (int p = t.first; p < t.first + t.n; ++p) {
        const int pick = a.picks[p], tok = pick / TK;
        const __half* x = GU ? a.x + tok * LAT : a.hidden + p * FE;
        const float v = warp_dot<Q>(w, x, *a.grid);
        if constexpr (GU) {
            const float u = warp_dot<Q>(w + FE * row_bytes<Q>, x, *a.grid);
            if (!(threadIdx.x & 31)) a.hidden[p * FE + x_at(r)] = activate(v * a.xs[tok], u * a.xs[tok]);
        } else if (!(threadIdx.x & 31)) a.y[pick * LAT + r] = v * (2.f * a.weights[pick]);
    }
}

// Chunks: one GGUF group is decoded once for up to 64 picks. Keep the native
// tile8 half2 inner loop and its gate/up interleave, but take all FE rows.
template<int Q, bool GU> __global__ void __launch_bounds__(Batch, 4) chunk(const Tile* tiles, Work a) {
    constexpr int CS = 16;
    __shared__ __align__(16) uint32_t ws[CS / 2][BR8 + 4], xw[CS / 2][Batch + 4];
    const Tile t = tiles[blockIdx.y];
    const int id = threadIdx.x, tg = (id >> 3) * 8, r0 = blockIdx.x * (GU ? 32 : 64);
    const int row = GU ? r0 + (id / 8) * 4 + id % 4 + ((id & 4) ? FE : 0) : r0 + id;
    const uint8_t* w = t.base + (GU ? 0 : a.down_offset) + row * row_bytes<Q>;
    const int pos = t.first + id;
    const __half* x = id >= t.n ? nullptr : GU ? a.x + (a.picks[pos] / TK) * LAT : a.hidden + pos * FE;
    Group v[2];
    __half2 scale[2];
    uint4 u[2];
    float sum[8][8];
    tile8<Batch, CS, 256>(LAT, tg < t.n, ws, xw,
        [&](int step) {
            const uint8_t* b = w + (step * 2 / groups<Q>) * block_bytes<Q>;
            const float d = __half2float(__ushort_as_half(u16(b))) * XN;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                v[j] = unpack<Q>(b, (step * 2) % groups<Q> + j, *a.grid);
                scale[j] = __float2half2_rn(d * v[j].mul);
                u[j] = x ? __ldg(reinterpret_cast<const uint4*>(x) + step * 2 + j) : make_uint4(0, 0, 0, 0);
            }
        }, [&](int) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int k = 0; k < 4; ++k) ws[j * 4 + k][id] = h2_bits(__hmul2(pair(v[j], k), scale[j]));
                xw[j * 4][id] = u[j].x;
                xw[j * 4 + 1][id] = u[j].y;
                xw[j * 4 + 2][id] = u[j].z;
                xw[j * 4 + 3][id] = u[j].w;
            }
        }, sum);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (tg + i >= t.n) break;
        const int p = t.first + tg + i, pick = a.picks[p];
        if constexpr (GU) {
            const float s = a.xs[pick / TK] / XN;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                a.hidden[p * FE + x_at(r0 + (id & 7) * 4 + j)] = activate(s * sum[i][j], s * sum[i][4 + j]);
        } else {
            const float s = a.weights[pick] * (2.f / XN);
#pragma unroll
            for (int j = 0; j < 8; ++j) a.y[pick * LAT + r0 + (id & 7) * 8 + j] = sum[i][j] * s;
        }
    }
}

inline void products(const Tile* tiles, int n, Work a, int gate, int down, bool small, cudaStream_t s, int warps = 4) {
    if (!n) return;
    dispatch(gate, [&](auto q) {
        if (small) window<q, true><<<dim3(FE / warps, n), 32 * warps, 0, s>>>(tiles, a);
        else chunk<q, true><<<dim3(FE / 32, n), Batch, 0, s>>>(tiles, a);
    });
    dispatch(down, [&](auto q) {
        if (small) window<q, false><<<dim3(LAT / warps, n), 32 * warps, 0, s>>>(tiles, a);
        else chunk<q, false><<<dim3(LAT / 64, n), Batch, 0, s>>>(tiles, a);
    });
}
} // namespace hy41::iq
