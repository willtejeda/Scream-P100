#pragma once

// Gyro-S format metadata and expert partitioning. This header has no CUDA dependency.
#include "gguf.hpp"
#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace fnx {


struct FFSlice { int lo, hi; };

inline FFSlice gyro_ff_slice(int card, int expert) {
    if (card < 0 || card >= 2 || expert < 0 || expert >= 512)
        throw std::runtime_error("invalid Gyro expert partition");
    const int split = (expert & 1) ? 256 : 384;
    return card == 0 ? FFSlice{0, split} : FFSlice{split, 640};
}

inline bool is_gyro(const Gguf& g) {
    for (const auto& item : g.tensors())
        if (item.second.type == T_GYRO_GU || item.second.type == T_GYRO_DOWN) return true;
    return false;
}

struct GyroFold { std::vector<float> gu, down; };

inline GyroFold gyro_fold(const Gguf& g) {
    auto require = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported Gyro: ") + what);
    };
    const std::string p = "prism.hadamard.";
    require(g.s("general.architecture") == "qwen4exp", "architecture");
    require(g.i(p + "version") == 1 && g.i(p + "block_size") == 128, "Hadamard version or block size");
    require(g.s(p + "transform") == "normalized-sylvester-walsh-hadamard" &&
            g.s(p + "axis") == "input-last-dimension" && g.s(p + "sign_mode") == "explicit", "Hadamard transform");
    require(g.ia(p + "sign_widths") == std::vector<int64_t>({640, 2560}), "sign widths");
    const auto signs = g.ia(p + "sign_values");
    require(signs.size() == 3200, "sign count");
    GyroFold out;
    out.down.reserve(640); out.gu.reserve(2560);
    for (size_t i = 0; i < signs.size(); ++i) {
        require(signs[i] == -1 || signs[i] == 1, "sign value");
        (i < 640 ? out.down : out.gu).push_back(static_cast<float>(signs[i]));
    }
    const std::string a = "qwen4exp.";
    const std::pair<const char*, int> geometry[] = {
        {"block_count", 48}, {"embedding_length", 2560}, {"full_attention_interval", 4},
        {"expert_count", 512}, {"expert_used_count", 10}, {"expert_feed_forward_length", 640},
        {"expert_shared_feed_forward_length", 640}, {"attention.head_count", 24},
        {"attention.head_count_kv", 2}, {"attention.key_length", 256}, {"attention.value_length", 256},
        {"rope.dimension_count", 64}, {"ssm.conv_kernel", 4}, {"ssm.state_size", 128},
        {"ssm.group_count", 16}, {"ssm.time_step_rank", 48}, {"ssm.inner_size", 6144},
        {"hyper_connection.count", 4}, {"hyper_connection.low_rank", 320},
        {"attention.indexer.head_count", 4}, {"attention.indexer.key_length", 128},
        {"attention.indexer.top_k", 2048}
    };
    for (const auto& kv : geometry) require(g.i(a + kv.first) == kv.second, kv.first);
    auto shape = [&](const std::string& name, int64_t n0, int64_t n1) {
        const Tensor& t = g.t(name);
        require(t.ne[0] == n0 && t.ne[1] == n1 && t.n_dims == 2, name.c_str());
    };
    const Tensor& emb = g.t("token_embd.weight");
    require(emb.type == T_Q6_K && emb.n_dims == 2 && emb.ne[0] == 2560 && emb.ne[1] > 0, "token embedding");
    shape("output.weight", 2560, emb.ne[1]);
    shape("blk.1.ple_key.weight", 2560, 10240);
    shape("blk.1.ple_value.weight", 2560, 2560);
    shape("blk.1.ple_conv1d.weight", 4, 10240);
    std::set<std::string> names;
    for (int layer = 0; layer < 48; ++layer) {
        const std::string b = "blk." + std::to_string(layer) + ".";
        shape(b + "ffn_gate_inp.weight", 2560, 512);
        const Tensor& shared_gate = g.t(b + "ffn_gate_inp_shexp.weight");
        require(shared_gate.ne[0] == 2560 && shared_gate.ne[1] == 1 && shared_gate.n_dims <= 2,
                "shared gate input shape");
        shape(b + "ffn_gate_shexp.weight", 2560, 640);
        shape(b + "ffn_up_shexp.weight", 2560, 640);
        shape(b + "ffn_down_shexp.weight", 640, 2560);
        if ((layer + 1) % 4 == 0) {
            shape(b + "indexer.q_proj.weight", 2560, 512);
            shape(b + "indexer.k_proj.weight", 2560, 128);
        }
        for (const char* role : {"gate", "up", "down"}) {
            std::string name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
            names.insert(name);
            const Tensor& t = g.t(name);
            const bool down = std::string(role) == "down";
            require(t.type == (down ? T_GYRO_DOWN : T_GYRO_GU), "expert tensor type");
            require(t.n_dims == 3 && t.ne[0] == (down ? 640 : 2560) &&
                    t.ne[1] == (down ? 2560 : 640) && t.ne[2] == 512, "expert tensor shape");
        }
    }
    const auto& listed = g.sa(p + "weight_names");
    require(listed.size() == names.size() && std::set<std::string>(listed.begin(), listed.end()) == names,
            "weight names");
    for (const auto& kv : g.tensors())
        if (kv.second.type == T_GYRO_GU || kv.second.type == T_GYRO_DOWN)
            require(names.count(kv.first) != 0, "unexpected Gyro tensor");
    return out;
}

} // namespace fnx
