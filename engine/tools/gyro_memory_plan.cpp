// Plan the two-card Gyro-S load from GGUF geometry only; do not read weights.
#include "kernels.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace fnx;

constexpr double GiB = 1073741824.0;

void bytes(const char* label, size_t n) {
    std::printf("  %-39s %13zu B  %7.3f GiB\n", label, n, n / GiB);
}

size_t dense_bytes(const Gguf& g, int card) {
    // Mirror the resident formats and the split axes in load_card. Q8S is 32 int8s + one half per block.
    const auto q8 = [](size_t values) { return values / 32 * 34; };
    const size_t conv = (2 * khead_count(NCARD, card) + NVH / NCARD) * HS;
    const size_t sh = ff_hi(NCARD, card) - ff_lo(NCARD, card);
    const size_t v = (size_t) g.t("output.weight").ne[1];
    const size_t vstep = (v + NCARD - 1) / NCARD;
    size_t total = (NVH / NCARD) * sizeof(int);  // vmap
    for (int l = 0; l < NL; ++l) {
        total += 2 * (4 * D + 2 * q8(D * LR) + 2 * D * HC);  // HC norms, projections, inject
        total += 2 * (NEXP + 1) * N;  // router and shared gate, BF16
        total += q8(3 * sh * N);      // shared gate/up rows and down columns
        if (is_attn(l)) {
            total += q8((NQH * 2 * HD + 2 * NKVH * HD + NQH / NCARD * HD) * N);
            total += 4 * (2 * HD + 2 * QSA_KEY) + 2 * (QSA_HEADS + 1) * QSA_KEY * N;
        } else {
            const size_t z = NVH / NCARD * HS;
            total += q8((conv + 2 * z) * N);  // qkvz and SSM out
            total += 4 * (2 * (NVH / NCARD) * N + 4 * conv + 2 * (NVH / NCARD) + HS);
        }
    }
    total += q8(N * (D + N)) + 4 * (3 * D + 4 * D);               // PLE projections, norms, conv
    total += q8(N * (std::min(v, (card + 1) * vstep) - card * vstep)) + 2 * q8(D * LR) + 4 * D;
    return total;
}

std::array<size_t, 2> expert_bytes(const Gguf& g) {
    std::array<size_t, 2> total{};
    for (int l = 0; l < NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".ffn_";
        const auto& gate = g.t(b + "gate_exps.weight");
        const auto& up = g.t(b + "up_exps.weight");
        const auto& down = g.t(b + "down_exps.weight");
        const size_t per_layer = gate.nbytes + up.nbytes + down.nbytes;
        const size_t per_column = gate.row_bytes() + up.row_bytes() + down.row_bytes() * down.ne[1] / FF;
        for (int e = 0; e < NEXP; ++e) {
            const FFSlice a = gyro_ff_slice(0, e), b = gyro_ff_slice(1, e);
            // Contract: even/odd alternate the wider shard; no gap, duplicate, or split TQK block.
            if (a.lo != 0 || a.hi != (e % 2 ? 256 : 384) || b.lo != a.hi || b.hi != FF)
                throw std::runtime_error("invalid alternating expert split");
            total[0] += (a.hi - a.lo) * per_column;
            total[1] += (b.hi - b.lo) * per_column;
        }
        if (per_column * FF * NEXP != per_layer)
            throw std::runtime_error("routed byte count does not match GGUF: " + gate.name);
    }
    return total;
}

size_t kv_bytes(int card, int context, bool q8) {
    const size_t fp16_page = kvp_page(card, false) * sizeof(uint16_t);
    const size_t page = kvp_page(card, q8) * sizeof(uint16_t);
    // Engine reserves (ctx / KVP_POS + 2) FP16 pages' budget even with INT8; the latter gets more pages.
    return ((context / KVP_POS + 2) * fp16_page / page) * page;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: gyro_memory_plan MODEL.gguf\n");
        return 2;
    }
    try {
        const fnx::Gguf g(argv[1], true);
        if (!fnx::is_gyro(g)) throw std::runtime_error("not a Gyro-S GGUF");
        const auto fold = fnx::gyro_fold(g);
        const auto expert = expert_bytes(g);
        std::printf("Gyro-S: 2 cards, all experts resident, 1 lane, no drafter weights (its KV slot is reserved)\n");
        for (int c = 0; c < fnx::NCARD; ++c) {
            std::printf("Card %d\n", c);
            const size_t dense = dense_bytes(g, c);
            const size_t index = 2 * fnx::NL * fnx::NEXP * sizeof(void*) + fnx::NEXP * sizeof(fnx::FFSlice) +
                                 (fold.gu.size() + fold.down.size()) * sizeof(float);
            bytes("TQK6/TQK7 experts (compact)", expert[c]);
            bytes("Expert pointers, slices and signs", index);
            bytes("Dense weights (including PLE projections)", dense);
            const size_t rollback = size_t(MAXT - 1) * (NVH / NCARD) * HS * HS *
                                    (NL - NL / 4) * sizeof(float);
            bytes("GDN rollback snapshots (FP32)", rollback);
            for (int context : {4096, 32768}) {
                std::printf("  context %d\n", context);
                bytes("KV pool INT8 (default)", kv_bytes(c, context, true));
                bytes("KV pool FP16 (FNX_KV8=0)", kv_bytes(c, context, false));
                bytes("Subtotal (default KV)", expert[c] + index + dense + kv_bytes(c, context, true));
                bytes("Subtotal + GDN snapshots", expert[c] + index + dense + kv_bytes(c, context, true) + rollback);
            }
        }
        std::puts("Host (one copy across both cards)");
        bytes("Token embedding Q6_K (RAM)", g.t("token_embd.weight").nbytes);
        bytes("PLE IQ4_NL (file-backed by default)", g.t("per_layer_token_embd.weight").nbytes);
        std::puts("Subtotals exclude CUDA/runtime/graph overhead, live recurrent state, staging and other scratch.");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gyro_memory_plan: %s\n", e.what());
        return 1;
    }
}
