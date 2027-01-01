// Binary row stream for check_gguf.py. No CUDA dependency or full tensor copies.
#include "../src/hy41_gguf.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <iostream>

using namespace hy41::iq;
int main(int argc, char** argv) try {
    const bool time_cpu = argc == 4 && std::string(argv[3]) == "--cpu-ms";
    if (argc != 3 && !time_cpu) throw std::runtime_error("usage: mb_gguf MAIN.gguf ENGRAM.gguf [--cpu-ms] < rows");
    GgufMin main(argv[1]), table(argv[2]);
    Model model(main, table);
    std::array<float, LAT> x;
    for (int i = 0; i < LAT; ++i) x[i] = float(i * 17 % 97 - 48) / 64;
    if (time_cpu) {
        // Optimistic bound: hot weights, just the three projections. No activation,
        // synchronization, transfers, or competition with routing and Engram threads.
        for (int il : {1, 20, 41}) {
            const auto e = model.expert(il, 0);
            double sum = 0, best = 1e9;
            for (int pass = 0; pass < 6; ++pass) {
                const auto start = std::chrono::steady_clock::now();
                for (const Matrix* m : {&e.gate, &e.up, &e.down})
                    for (int i = 0; i < LAT; ++i) sum += dot(*m, i, x.data());
                const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
                if (pass) best = std::min(best, elapsed.count());
            }
            std::printf("layer=%d gate=%u down=%u AVX2_ms=%.4f ideal_4core_ms=%.4f sum=%.6g\n",
                        il, e.gate.type, e.down.type, best, best / 4, sum);
        }
        return 0;
    }
    std::string name;
    size_t index;
    int layer, kind;
    while (std::cin >> name >> index >> layer >> kind) {
        const auto& t = layer == -1 ? model.engram : main.t(name);
        std::vector<float> y(t.ne[0]);
        row(t, index, y.data());
        if (layer > 0) {
            const auto e = model.expert(layer, int(index / LAT));
            const auto& m = kind == 0 ? e.gate : kind == 1 ? e.up : e.down;
            const float actual = dot(m, int(index % LAT), x.data());
            double ref = 0, norm = 0;
            for (int k = 0; k < LAT; ++k) {
                const double a = double(y[k]) * x[k];
                ref += a;
                norm += std::abs(a);
            }
            if (!std::isfinite(actual) || std::abs(actual - ref) > 2e-6 * norm + 1e-10)
                throw std::runtime_error("AVX2 dot mismatch: " + name);
        }
        if (std::fwrite(y.data(), sizeof(float), y.size(), stdout) != y.size()) return 2;
    }
    return std::cin.eof() ? 0 : 2;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
