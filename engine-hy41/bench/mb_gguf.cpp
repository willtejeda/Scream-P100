// Binary row stream for check_gguf.py. No CUDA dependency or full tensor copies.
#include "../src/hy41_gguf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>

using namespace hy41::iq;
int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: mb_gguf MAIN.gguf ENGRAM.gguf < rows");
    GgufMin main(argv[1]), table(argv[2]);
    Model model(main, table);
    std::array<float, LAT> x;
    for (int i = 0; i < LAT; ++i) x[i] = float(i * 17 % 97 - 48) / 64;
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
