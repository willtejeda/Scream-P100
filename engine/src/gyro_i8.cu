// Gyro-S decode experts on Strata p100k's int8 path (strata::kernels::native_expert_grouped: the trellis TQK6 / TQK7
// kernels with q8_1 activations and the VMAD dot, the kernels the live p100k engine decodes with). Each card holds a
// slice of every expert's FF width, 384 or 256 values by the expert's parity (gyro.hpp), stored as one blob
// [gate | up | down] (model.cpp gyro_experts), so a layer is two grouped calls per card, one per width.
// FNX_GYRO_I8=0: the FP16 row kernels (p100_tq.cuh) instead.
#include "gyro_i8.hpp"
#include "gyro.hpp"
#include "kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace fnx {
namespace sk = strata::kernels;

bool gyro_i8_on() {
    static const bool on = [] {
        const char* e = std::getenv("FNX_GYRO_I8");
        return !(e && e[0] == '0');
    }();
    return on;
}

namespace {
constexpr int P = MAXT * TOPK;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gyro i8: ") + what + ": " + cudaGetErrorString(e));
}

// The router's jobs (one per routed expert: rows y = tokens, out = pairs t * TOPK + k) as native_expert_grouped's tables,
// split by the expert's parity (its slice width on this card). One thread: at most P jobs.
__global__ void k_gyro_tables(const Job* jobs, const int* njobs, const char* const* ep, unsigned long long* gptr,
                              int* gstart, int* gn, int* gtok, int* gdst) {
    const int nj = njobs[0];
    for (int par = 0; par < 2; ++par) {
        int g = 0, ent = 0;
        for (int j = 0; j < nj; ++j) {
            const int w = jobs[j].w;
            const int e = w < 0 ? ~w : w;
            if ((e & 1) != par) continue;
            gptr[par * P + g] = (unsigned long long) ep[e];
            gstart[par * (P + 1) + g] = ent;
            for (int k = 0; k < jobs[j].n; ++k, ++ent) {
                gtok[par * P + ent] = jobs[j].y[k];
                gdst[par * P + ent] = jobs[j].out[k];
            }
            ++g;
        }
        gstart[par * (P + 1) + g] = ent;
        gn[par] = g;
    }
}

template<typename T>
T* dmalloc(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    return (T*) p;
}
}  // namespace

struct GyroI8 {
    sk::NativeExpertLayout lay[2];   // by expert parity
    float* xr = nullptr;             // the rotated layer input, MAXT x N floats
    void* xq = nullptr;              // its q8_1 rows
    void* scratch = nullptr;
    unsigned long long* gptr = nullptr;
    int *gstart = nullptr, *gn = nullptr, *gtok = nullptr, *gdst = nullptr;
};

GyroI8* gyro_i8_make(int card, const float* d_signs) {
    auto* g = new GyroI8;
    for (int par = 0; par < 2; ++par) {
        const FFSlice s = gyro_ff_slice(card, par);
        const int width = s.hi - s.lo;
        if (!sk::native_expert_supported(145, 146, N, width))
            throw std::runtime_error("gyro i8: p100k's grouped kernels do not take TQK6/TQK7 at width " + std::to_string(width));
        sk::NativeExpertLayout L = sk::native_expert_layout(145, 146, N, width);
        const size_t gu_row = N / 128 * 26;
        if (L.gu_row != gu_row || L.up_off != (size_t) width * gu_row || L.down_off != 2 * (size_t) width * gu_row ||
            L.d_row != (size_t) width / 128 * 30)
            throw std::runtime_error("gyro i8: the native layout differs from the Gyro blob (model.cpp gyro_experts)");
        L.had_block = 128;
        L.d_signs = d_signs + s.lo;   // this slice's down-input signs (device, the card's copy)
        g->lay[par] = L;
        if (card == 0 && par == 0)
            std::fprintf(stderr, "fnx: Gyro decode experts on p100k's int8 grouped kernels (FNX_GYRO_I8=0: the FP16 rows)\n");
    }
    g->xr = dmalloc<float>((size_t) MAXT * N);
    g->xq = dmalloc<unsigned char>((size_t) MAXT * (N / 32) * 36);
    g->scratch = dmalloc<unsigned char>(sk::native_expert_scratch_bytes(P, P));
    g->gptr = dmalloc<unsigned long long>(2 * P);
    g->gstart = dmalloc<int>(2 * (P + 1));
    g->gn = dmalloc<int>(2);
    g->gtok = dmalloc<int>(2 * P);
    g->gdst = dmalloc<int>(2 * P);
    return g;
}

void gyro_i8_moe(GyroI8* g, const float* mixed, int T, const float* gu_signs, const Job* jobs, const int* njobs,
                 const char* const* ep_gu, float* part, void* st) {
    cudaStream_t s = (cudaStream_t) st;
    sk::hadamard_rows(mixed, g->xr, T, N, 128, gu_signs, s);
    sk::quantize_q8_1_rows(g->xr, T, N, g->xq, s);
    k_gyro_tables<<<1, 1, 0, s>>>(jobs, njobs, ep_gu, g->gptr, g->gstart, g->gn, g->gtok, g->gdst);
    ck(cudaGetLastError(), "tables");
    const int cap = T * TOPK;
    for (int par = 0; par < 2; ++par)
        sk::native_expert_grouped(g->lay[par], g->gptr + par * P, g->gstart + par * (P + 1), g->gn + par, g->gdst + par * P,
                                  g->gtok + par * P, cap, cap, g->xq, g->scratch, part, s);
}

}  // namespace fnx
