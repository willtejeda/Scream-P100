// Text-only GGUF backend. The official safe-tensors build doesn't include this file.
#pragma once
#include "hy41_iq.cuh"
#include "hy41_iq_dense.hpp"
#include "hy41_iq_plan.hpp"

namespace hy41::iq {
constexpr int MaxChunk = 4096, Stage = 32;
// Optional diagnostic, only card 0 in one-token windows. Read after both heads finish.
struct Transfer {
    cudaEvent_t before, after, wait, resume;
};
struct Profile {
    Transfer transfers[NL][TK];
    int used[NL]{};
    double dma = 0, wait = 0;
    int windows = 0;
};
struct Placement {
    uint8_t* base = nullptr;
    uint8_t* host = nullptr;
    int gate = 0, down = 0;
    size_t stride = 0, down_offset = 0;
};
struct Device {
    Placement layer[NL];
    Plan plan;
    Grids* grid = nullptr;
    Tile *tiles = nullptr, *htiles = nullptr;
    int *picks = nullptr, *hpicks = nullptr;
    float* y = nullptr;
    __half* hidden = nullptr;
    uint8_t* stage[2]{};
    cudaEvent_t ready[2]{}, done[2]{};
    size_t hits = 0, misses = 0, bytes = 0, copies = 0;
};

// A 51-byte table row in the native chunk reader's 56-byte slot. No aligned loads.
__global__ void engram_rows(const uint8_t* raw, const float* nw, float* out) {
    __shared__ float red[32];
    constexpr int mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int i = threadIdx.x, j = i & 31;
    const size_t row = size_t(blockIdx.x) * ECOL + blockIdx.y;
    const uint8_t* p = raw + row * 56 + (i >> 5) * 17;
    const int q = (p[1 + (j & 15)] >> (j < 16 ? 0 : 4)) & 15;
    const float d = __uint_as_float(p[0] < 2 ? 0x200000u << p[0] : (p[0] - 1u) << 23);
    const float v = d * (q < 8 ? mag[q] : -mag[q & 7]);
    out[row * EDIM + i] = v * rsqrtf(block_sum(v * v, red) / EDIM + ENGRAM_EPS) * nw[blockIdx.y * EDIM + i];
}

// Missing picks on this card are zero. Preserve router order, including for partial last chunks.
__global__ void reduce(const float* y, float* out) {
    const int tok = blockIdx.x;
    for (int i = threadIdx.x; i < LAT; i += blockDim.x) {
        float v = 0;
#pragma unroll
        for (int k = 0; k < TK; ++k) v += y[(tok * TK + k) * LAT + i];
        out[tok * LAT + i] = v;
    }
}
} // namespace hy41::iq
