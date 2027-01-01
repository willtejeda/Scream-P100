// Time the same complete expert on a window and a chunk. No model or tokenizer launch.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "../src/hy41_iq.cuh"

using namespace hy41::iq;
static void check(cudaError_t e, const char* op) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(e));
}
#define CK(op) check((op), #op)
template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { CK(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    void upload(const T* x, size_t n) { CK(cudaMemcpy(p, x, n * sizeof(T), cudaMemcpyHostToDevice)); }
};

template<class F> static double timed(int reps, F f) {
    cudaEvent_t start, end;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    f();
    CK(cudaEventRecord(start));
    for (int i = 0; i < reps; ++i) f();
    CK(cudaEventRecord(end));
    CK(cudaGetLastError());
    CK(cudaEventSynchronize(end));
    float ms;
    CK(cudaEventElapsedTime(&ms, start, end));
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(end));
    return ms / reps;
}
static int swizzle(int i) { return (i & ~7) | (i % 4) * 2 | ((i / 4) % 2); }
struct Error {
    double err = 0, ref = 0;
    void add(double r, double a) {
        if (!std::isfinite(a) || !std::isfinite(r)) throw std::runtime_error("non-finite product");
        err += (a - r) * (a - r);
        ref += r * r;
    }
    double relative() const { return std::sqrt(err / std::max(1e-30, ref)); }
};

// The reference does not read the GPU hidden state for down: measure error
// through both products, including the nonlinearity, output permutation and gain.
static double verify(const Model& model, int layer, const std::vector<Tile>& tiles, const std::vector<int>& picks,
                     const std::vector<__half>& input, const std::vector<float>& xs, const std::vector<float>& weights,
                     Work a, int tokens) {
    Error hidden, out;
    for (const auto& tile : tiles) {
        const int id = tile.first / tokens;
        const Expert e = model.expert(layer, id);
        const int pos = tile.first + tile.n - 1, pick = picks[pos], tok = pick / TK;
        float x[LAT], h[FE], y[LAT];
        __half actual[FE];
        CK(cudaMemcpy(actual, a.hidden + pos * FE, sizeof(actual), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y, a.y + pick * LAT, sizeof(y), cudaMemcpyDeviceToHost));
        for (int i = 0; i < LAT; ++i) x[i] = __half2float(input[tok * LAT + swizzle(i)]) * xs[tok];
        for (int i = 0; i < FE; ++i) {
            const float g = std::min(dot(e.gate, i, x), CLAMP);
            const float u = std::clamp(dot(e.up, i, x), -CLAMP, CLAMP);
            h[i] = g * u / (1.f + std::exp(-g));
            hidden.add(h[i], 2.f * __half2float(actual[swizzle(i)]));
        }
        for (int i = 0; i < LAT; ++i) out.add(dot(e.down, i, h) * weights[pick], y[i]);
    }
    return std::max(hidden.relative(), out.relative());
}

int main(int argc, char** argv) try {
    if (argc != 8 && argc != 9) throw std::runtime_error("usage: mb_iq MAIN.gguf ENGRAM.gguf GPU LAYER(0=all) PICKS_PER_EXPERT(1..2048) EXPERTS(1..16) REPS [WARPS]");
    const int warps = argc == 9 ? std::stoi(argv[8]) : 4;
    if (warps != 2 && warps != 4 && warps != 8) throw std::runtime_error("expected 2, 4 or 8 warps");
    const int device = std::stoi(argv[3]), layer = std::stoi(argv[4]), tokens = std::stoi(argv[5]);
    const int count = std::stoi(argv[6]), reps = std::stoi(argv[7]);
    if (layer < 0 || layer >= NL || tokens < 1 || tokens > 2048 || count < 1 || count > TK || reps < 1)
        throw std::runtime_error("invalid layer, picks, experts or repetitions");
    GgufMin main_file(argv[1]), table(argv[2]);
    Model model(main_file, table);
    CK(cudaSetDevice(device));
    const int np = tokens * count;
    const bool small = tokens <= TW;
    Device<Grids> dg(1);
    dg.upload(&grids(), 1);
    std::mt19937 rng(45);
    std::vector<__half> x(tokens * LAT);
    std::vector<float> xs(tokens), weights(tokens * TK);
    std::vector<int> picks(np);
    for (auto& f : x) f = __float2half_rn(float(int(rng() % 8193) - 4096) / 512.f);
    for (int t = 0; t < tokens; ++t) {
        xs[t] = std::ldexp(1.f, -(t % 3 + 2));
        for (int e = 0; e < count; ++e) {
            const int pick = ((tokens - 1 - t + e) % tokens) * TK + e;
            picks[e * tokens + t] = pick;
            weights[pick] = (1 + rng() % 16) / 64.f;
        }
    }
    Device<__half> dx(x.size()), dh(np * FE);
    Device<float> ds(tokens), dw(weights.size()), dy(tokens * TK * LAT);
    Device<int> dp(np);
    Device<Tile> dt(count * ((tokens + Batch - 1) / Batch));
    dx.upload(x.data(), x.size()); ds.upload(xs.data(), xs.size());
    dw.upload(weights.data(), weights.size()); dp.upload(picks.data(), picks.size());
    size_t cap = 0;
    for (int l = 1; l < NL; ++l) {
        const Expert e = model.expert(l, 0);
        cap = std::max(cap, e.gate.bytes() + e.up.bytes() + e.down.bytes());
    }
    Device<uint8_t> db(count * cap);
    uint8_t* host;
    CK(cudaMallocHost(&host, count * cap));
    double math = 0, copy = 0, worst = 0;
    size_t bytes = 0;
    for (int l = layer ? layer : 1; l <= (layer ? layer : NL - 1); ++l) {
        const Expert e = model.expert(l, 0);
        const size_t off = e.gate.bytes() + e.up.bytes(), size = off + e.down.bytes();
        std::vector<Tile> tiles;
        for (int k = 0; k < count; ++k) {
            const Expert src = model.expert(l, k);
            uint8_t* p = host + k * size;
            for (auto& m : {src.gate, src.up, src.down}) {
                std::memcpy(p, m.data, m.bytes());
                p += m.bytes();
            }
            for (int j = 0; j < tokens; j += Batch)
                tiles.push_back({db.p + k * size, k * tokens + j, std::min(Batch, tokens - j)});
        }
        dt.upload(tiles.data(), tiles.size());
        const Work a{dg.p, dp.p, dx.p, ds.p, dw.p, dh.p, dy.p, int(off)};
        const double h2d = timed(reps, [&] {
            for (int k = 0; k < count; ++k)
                CK(cudaMemcpyAsync(db.p + k * size, host + k * size, size, cudaMemcpyHostToDevice));
        });
        CK(cudaMemset(dy.p, 0xff, tokens * TK * LAT * sizeof(float)));
        CK(cudaMemset(dh.p, 0xff, np * FE * sizeof(__half)));
        const double ms = timed(reps, [&] { products(dt.p, int(tiles.size()), a, e.gate.type, e.down.type, small, nullptr, warps); });
        const double err = verify(model, l, tiles, picks, x, xs, weights, a, tokens);
        std::printf("layer=%d gate=%u down=%u bytes=%zu H2D_ms=%.4f math_ms=%.4f rel_RMS=%.6g\n",
                    l, e.gate.type, e.down.type, count * size, h2d, ms, err);
        worst = std::max(worst, err);
        bytes += count * size;
        math += ms;
        copy += h2d;
    }
    CK(cudaFreeHost(host));
    const int layers = layer ? 1 : NL - 1;
    std::printf("gpu=%d layers=%d experts=%d picks_per_expert=%d H2D_GiB_s=%.3f math_ms=%.4f useful_TF_s=%.3f worst_rel_RMS=%.6g\n",
                device, layers, count, tokens, bytes / (copy * .001 * (1ull << 30)), math,
                6.0 * LAT * FE * np * layers / (math * 1e9), worst);
    return worst <= (small ? .005 : .03) ? 0 : 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
