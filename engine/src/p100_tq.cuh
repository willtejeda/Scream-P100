// Trellis state decoding and Hadamard butterflies adapted from p100k iq_kernels.cu,
// itself transcribed from agention's MIT-licensed ggml-cuda/tq.cuh.
#pragma once
#include "p100_tq_codebook.cuh"

namespace fnx {
namespace {

__device__ __forceinline__ float tq_value(uint32_t bits) {
    return __half2float(__ushort_as_half((unsigned short) bits));
}

template<int K>
__device__ __forceinline__ void tq_states(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* q = (const uint16_t*) qs;
    constexpr int nwords = 2 * K;
    const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
    const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
    const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
    const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
    uint64_t v = (uint64_t) __ldg(q + wb) | ((uint64_t) __ldg(q + wi1) << 16) |
                 ((uint64_t) __ldg(q + wi2) << 32);
    if constexpr (K != 6) v |= (uint64_t) __ldg(q + wi3) << 48;
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xffffu;
}

// Eight lanes per output row, matching p100k's half2 decode accumulation.
template<int K, typename J>
__global__ void tq_moe_kernel(const char* const* ep, const FFSlice* ff, const J* jobs,
                              const int* njobs, const __half* x, float* out,
                              int n_in, int n_out, int phase) {
    __shared__ uint32_t lut[2048];
    const int j = blockIdx.y;
    if (j >= *njobs) return;
    const J& job = jobs[j];
    const int first = blockIdx.z * 4;
    if (first >= job.n) return;
    const int w = job.w;
    if ((phase == 1 && w < 0) || (phase == 2 && w >= 0)) return;
    const int expert = w < 0 ? ~w : w;
    const int width = ff[expert].hi - ff[expert].lo;
    constexpr bool gu = K == 6;
    const int first_row = blockIdx.x * 32;
    const int half_out = n_out / 2;
    if (gu && (first_row >= half_out ? first_row - half_out : first_row) >= width) return;
    const int row = first_row + threadIdx.x / 8;
    const int local = gu && row >= half_out ? row - half_out : row;
    const bool live = row < n_out && (!gu || local < width);
    const int weight_row = live ? (gu && row >= half_out ? width + local : row) : 0;
    const int cols = gu ? n_in : width;
    constexpr int block_bytes = 2 + 4 * K;
    const char* wr = ep[expert] + (size_t) weight_row * (cols / 128) * block_bytes;
    const int lane = threadIdx.x & 7;
    const uint32_t* gl = (const uint32_t*) tq_lut_f16;
    for (int i = threadIdx.x; i < 2048; i += 256) lut[i] = gl[i];
    __syncthreads();
    float sums[4] = {};
    for (int b = 0; b < cols / 128; ++b) {
        const char* block = wr + b * block_bytes;
        const __half2 scale = __half2half2(*reinterpret_cast<const __half*>(block));
        uint32_t states[4];
        tq_states<K>((const uint8_t*) block + 2, lane, states);
        __half2 weights[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t h = (states[i] & TQ_STATE_MASK) * 0x9e3779b1u;
            const uint32_t a = lut[h >> 21], c = lut[(h >> 10) & 2047u];
            weights[2 * i] = __hmul2(*reinterpret_cast<const __half2*>(&a), scale);
            weights[2 * i + 1] = __hmul2(*reinterpret_cast<const __half2*>(&c), scale);
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (first + t < job.n) {
                const __half2* v = reinterpret_cast<const __half2*>(
                    x + (size_t) job.y[first + t] * n_in + b * 128 + lane * 16);
                __half2 acc = __float2half2_rn(0.f);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc = __hfma2(weights[i], v[i], acc);
                const float2 f = __half22float2(acc);
                sums[t] += f.x + f.y;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
        for (int d = 4; d; d >>= 1) sums[t] += __shfl_xor_sync(0xffffffffu, sums[t], d);
        if (live && lane == 0 && first + t < job.n)
            out[(size_t) job.out[first + t] * n_out + row] = sums[t];
    }
}

// p100k's 64-K, half2/HFMA2 prompt tile, adapted to compact per-card rows
// and the routed input/output indices used by Megla.
template<int K, typename J>
__global__ void __launch_bounds__(256, 2) tq_prompt_kernel(
        const char* const* ep, const FFSlice* ff, const J* jobs, const int* njobs,
        const __half* x, float* out, int n_in, int n_out) {
    __shared__ __align__(16) __half2 ap[32][64];
    __shared__ __align__(16) __half2 bp[32][16];
    __shared__ uint32_t lut[2048];
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    const J& job = jobs[ji];
    const int expert = job.w < 0 ? ~job.w : job.w;
    const int width = ff[expert].hi - ff[expert].lo;
    constexpr bool gu = K == 6;
    const int cols = gu ? n_in : width;
    const int m0 = blockIdx.x * 64, p0 = blockIdx.z * 16;
    const int half_out = n_out / 2;
    if (p0 >= job.n || (gu && (m0 >= half_out ? m0 - half_out : m0) >= width)) return;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int lr = tid >> 2, lp = tid & 3;
    const int bpair = tid >> 4, bq = tid & 15;
    const uint32_t* gl = (const uint32_t*) tq_lut_f16;
    for (int i = tid; i < 2048; i += 256) lut[i] = gl[i];
    __syncthreads();
    float acc[4] = {};
    constexpr int block_bytes = 2 + 4 * K;
    for (int k0 = 0; k0 < cols; k0 += 64) {
        const int m = m0 + lr;
        const int local = gu && m >= half_out ? m - half_out : m;
        const bool valid = m < n_out && (!gu || local < width);
        if (valid) {
            const int wr = gu && m >= half_out ? width + local : m;
            const char* b = ep[expert] + ((size_t) wr * (cols / 128) + k0 / 128) * block_bytes;
            const float d = __half2float(*reinterpret_cast<const __half*>(b));
            uint32_t states[4];
            tq_states<K>((const uint8_t*) b + 2, 4 * ((k0 % 128) / 64) + lp, states);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t h = (states[i] & TQ_STATE_MASK) * 0x9e3779b1u;
                const uint32_t a = lut[h >> 21], c = lut[(h >> 10) & 2047u];
                ap[8 * lp + 2 * i][lr] = __floats2half2_rn(d * tq_value(a & 0xffffu), d * tq_value(a >> 16));
                ap[8 * lp + 2 * i + 1][lr] = __floats2half2_rn(d * tq_value(c & 0xffffu), d * tq_value(c >> 16));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) ap[8 * lp + i][lr] = __float2half2_rn(0.f);
        }
        const int p = p0 + bpair;
        if (p < job.n) {
            const __half2* src = (const __half2*)(x + (size_t) job.y[p] * n_in + k0);
            bp[2 * bq][bpair] = src[2 * bq];
            bp[2 * bq + 1][bpair] = src[2 * bq + 1];
        } else {
            bp[2 * bq][bpair] = __float2half2_rn(0.f);
            bp[2 * bq + 1][bpair] = __float2half2_rn(0.f);
        }
        __syncthreads();
        __half2 h[4] = {__float2half2_rn(0.f), __float2half2_rn(0.f),
                        __float2half2_rn(0.f), __float2half2_rn(0.f)};
#pragma unroll 8
        for (int kp = 0; kp < 32; ++kp) {
            const __half2 v = bp[kp][tx];
#pragma unroll
            for (int i = 0; i < 4; ++i) h[i] = __hfma2(ap[kp][4 * ty + i], v, h[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(h[i]);
            acc[i] += v.x + v.y;
        }
        __syncthreads();
    }
    const int p = p0 + tx;
    if (p < job.n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + 4 * ty + i;
            const int local = gu && m >= n_out / 2 ? m - n_out / 2 : m;
            if (m < n_out && (!gu || local < width))
                out[(size_t) job.out[p] * n_out + m] = acc[i];
        }
    }
}

template<typename J>
void tq_prompt_launch(const DW& a, const J* jobs, const int* njobs, int cap, int tokens,
                      const uint16_t* x, float* out, cudaStream_t s) {
    if (!a.ep || !a.ff || a.n_in % 128 || (a.n_in > a.n_out && a.n_out % 256))
        throw std::runtime_error("p100 trellis: invalid expert layout");
    if (cap <= 0 || tokens <= 0) return;
    dim3 grid((a.n_out + 63) / 64, cap, (tokens + 15) / 16);
    if (a.type == T_GYRO_GU)
        tq_prompt_kernel<6><<<grid, 256, 0, s>>>(a.ep, a.ff, jobs, njobs, (const __half*) x, out, a.n_in, a.n_out);
    else
        tq_prompt_kernel<7><<<grid, 256, 0, s>>>(a.ep, a.ff, jobs, njobs, (const __half*) x, out, a.n_in, a.n_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("p100 trellis prompt: ") + cudaGetErrorString(e));
}

template<typename J>
void tq_moe_launch(const DW& a, const J* jobs, const int* njobs, int cap, int tokens,
                   const uint16_t* x, float* out, int phase, cudaStream_t s) {
    if (!a.ep || !a.ff || a.n_in % 128 || (a.n_in > a.n_out && a.n_out % 256))
        throw std::runtime_error("p100 trellis: invalid expert layout");
    if (cap <= 0 || tokens <= 0) return;
    dim3 grid((a.n_out + 31) / 32, cap, (tokens + 3) / 4);
    if (a.type == T_GYRO_GU)
        tq_moe_kernel<6><<<grid, 256, 0, s>>>(a.ep, a.ff, jobs, njobs, (const __half*) x, out, a.n_in, a.n_out, phase);
    else
        tq_moe_kernel<7><<<grid, 256, 0, s>>>(a.ep, a.ff, jobs, njobs, (const __half*) x, out, a.n_in, a.n_out, phase);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("p100 trellis: ") + cudaGetErrorString(e));
}

// Same float butterfly order as p100k's hadamard_rows_kernel; conversion is last.
__device__ __forceinline__ float tq_hadamard_block(float v, float* buf) {
    const int i = threadIdx.x;
    buf[i] = v;
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        if ((i & len) == 0) {
            const float a = buf[i], b = buf[i + len];
            buf[i] = a + b;
            buf[i + len] = a - b;
        }
    }
    __syncthreads();
    return buf[i] * 0.08838834764831845f;
}

template<bool ROUND_INPUT>
__global__ void tq_hadamard_kernel(const float* x, __half* y, int width, const float* signs) {
    __shared__ float buf[128];
    const int col = blockIdx.x * 128 + threadIdx.x;
    const size_t at = (size_t) blockIdx.y * width + col;
    float v = x[at];
    if constexpr (ROUND_INPUT) v = __half2float(__float2half_rn(v));
    y[at] = __float2half_rn(tq_hadamard_block(v * signs[col], buf));
}

template<bool ROUND_INPUT>
__global__ void tq_swiglu_kernel(const float* gu, __half* h, int stride, const int* topi,
                                 const FFSlice* ff, const float* signs) {
    __shared__ float buf[128];
    const int row = blockIdx.y, col = blockIdx.x * 128 + threadIdx.x;
    const FFSlice slice = ff[topi[row]];
    // Each slice is block-aligned, so the whole CTA skips an absent 128-value block.
    if (col >= slice.hi - slice.lo) return;
    const float* g = gu + (size_t) row * 2 * stride;
    const float gate = g[col];
    float v = (gate / (1.0f + __expf(-gate))) * g[stride + col];
    if constexpr (ROUND_INPUT) v = __half2float(__float2half_rn(v));
    v *= signs[slice.lo + col];
    h[(size_t) row * stride + col] = __float2half_rn(tq_hadamard_block(v, buf));
}

} // namespace

void p100_tq_hadamard(const float* x, uint16_t* y, int rows, int width, const float* signs, void* st, bool round_input) {
    if (width <= 0 || width % 128) throw std::runtime_error("p100 trellis: invalid Hadamard width");
    if (rows <= 0) return;
    if (round_input)
        tq_hadamard_kernel<true><<<dim3(width / 128, rows), 128, 0, (cudaStream_t) st>>>(x, (__half*) y, width, signs);
    else
        tq_hadamard_kernel<false><<<dim3(width / 128, rows), 128, 0, (cudaStream_t) st>>>(x, (__half*) y, width, signs);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("p100 Hadamard: ") + cudaGetErrorString(e));
}

void p100_tq_swiglu(const float* gu, uint16_t* h, int rows, int stride, const int* topi,
                    const FFSlice* ff, const float* signs, void* st, bool round_input) {
    if (stride <= 0 || stride % 128) throw std::runtime_error("p100 trellis: invalid SwiGLU stride");
    if (rows <= 0) return;
    // 8192 prompt tokens × 10 picks can exceed CUDA's 65535 blocks in grid.y.
    for (int r0 = 0; r0 < rows; r0 += 65535) {
        const dim3 grid(stride / 128, std::min(rows - r0, 65535));
        const float* g = gu + (size_t) r0 * 2 * stride;
        __half* dst = reinterpret_cast<__half*>(h) + (size_t) r0 * stride;
        if (round_input)
            tq_swiglu_kernel<true><<<grid, 128, 0, (cudaStream_t) st>>>(g, dst, stride, topi + r0, ff, signs);
        else
            tq_swiglu_kernel<false><<<grid, 128, 0, (cudaStream_t) st>>>(g, dst, stride, topi + r0, ff, signs);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("p100 SwiGLU: ") + cudaGetErrorString(e));
}
} // namespace fnx
