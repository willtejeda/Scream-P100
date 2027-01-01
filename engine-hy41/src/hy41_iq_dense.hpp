// GGUF has already split and transposed K_b and packed the Engram affine terms.
// Describe slices in logical rows, never split a quant block at a column boundary.
#pragma once
#include "hy41_gguf.hpp"
#include "hy41_engram.h"
#include <algorithm>
#include <iterator>

namespace hy41::iq {
struct View {
    const GTensor* t = nullptr;
    int rows = 0, cols = 0, r0 = 0, c0 = 0;
    View rows_at(int r, int n) const { return {t, n, cols, r0 + r, c0}; }
    View cols_at(int c, int n) const { return {t, rows, n, r0, c0 + c}; }
    size_t size() const { return size_t(rows) * cols; }
};
struct Weights {
    const GgufMin& file;
    std::string prefix;
    View operator()(const std::string& key, int cols, int rows = 1, int heads = 1) const {
        const auto& t = file.t(prefix + key + (key == "exp_probs_b" ? ".bias" : ".weight"));
        if (t.ne[0] != cols || t.ne[1] != rows || t.ne[2] != heads || t.ne[3] != 1)
            throw std::runtime_error("hy41: wrong shape for " + t.name);
        switch (t.type) {
            case G_F32: case G_BF16: case G_Q8_0: case G_Q4_K: case G_IQ4_XS: case G_IQ3_S: break;
            default: throw std::runtime_error("hy41: unsupported dense type for " + t.name);
        }
        return {&t, rows * heads, cols};
    }
};
// DFly v2.1 shares the target's token embedding, output projection and five sparse KV planes.
struct Draft {
    struct Layer {
        View an, pn, fn, qa, qn, kva, cn, sink, qb, gate, o, kb, vb, up, fg, down;
    } layer[5];
    View eh, en, hn, gates[3], norm, lhn, len, lg, lu, ld, out, scale, confidence, bias;
    Draft(const GgufMin& file, int c) {
        const std::string p = "hy_v4_next_dfly.";
        const std::vector<int64_t> planes{25, 29, 33, 37, 41};
        if (file.i(p + "schema_version") != 2 || file.i(p + "block_size") != TW || file.i(p + "block_count") != 5 ||
            file.i(p + "logit_correction_rank") != 128 || file.s(p + "mtp_fusion") != "fuse012" ||
            file.s(p + "rope_layout") != "norm_adjacent" || file.ia(p + "target_kv_layers") != planes ||
            file.ia(p + "target_index_layers") != planes) throw std::runtime_error("hy41: incompatible DFly GGUF");
        auto rows = [c](View v) { return v.rows_at(c * (v.rows / NC), v.rows / NC); };
        auto cols = [c](View v) { return v.cols_at(c * (v.cols / NC), v.cols / NC); };
        for (int i = 0; i < 5; ++i) {
            const Weights w{file, "blk." + std::to_string(i) + "."};
            auto& l = layer[i];
            l.an = w("attn_norm", N), l.pn = w("post_attention_norm", N), l.fn = w("ffn_norm", N);
            l.qa = w("attn_q_a", N, QLR), l.qn = w("attn_q_a_norm", QLR);
            l.kva = w("attn_kv_a_mqa", N, KROW), l.cn = w("attn_kv_a_norm", KVL);
            l.sink = cols(w("attn_sinks", 32));
            l.qb = rows(w("attn_q_b", QLR, 32 * HD)), l.gate = rows(w("attn_gate", N, 32 * HD));
            l.o = cols(w("attn_output", 32 * HD, N));
            l.kb = rows(w("attn_k_b", NOPE, KVL, 32)), l.vb = rows(w("attn_v_b", KVL, HD, 32));
            l.up = rows(w("ffn_up", N, 9216)), l.fg = rows(w("ffn_gate", N, 9216)), l.down = cols(w("ffn_down", 9216, N));
        }
        const Weights w{file, ""};
        eh = w("dfly_fusion_eh", 2 * N, N), en = w("dfly_fusion_enorm", N), hn = w("dfly_fusion_hnorm", N);
        gates[0] = w("dfly_fusion_gate", N), gates[1] = w("dfly_fusion_gate1", N), gates[2] = w("dfly_fusion_gate2", N);
        norm = w("output_norm", N), lhn = w("dfly_correction_hnorm", N), len = w("dfly_correction_enorm", N);
        lg = w("dfly_correction_gate", 2 * N, N), lu = w("dfly_correction_up", 2 * N, N);
        ld = w("dfly_correction_down", N, 128), out = rows(w("dfly_correction_out", 128, NV));
        scale = w("dfly_correction_scale", TW - 1), confidence = w("dfly_confidence", N + 128);
        const auto& b = file.t("dfly_confidence.bias");
        if (b.type != G_F32 || b.nbytes != 4) throw std::runtime_error("hy41: DFly confidence bias");
        bias = {&b, 1, 1};
    }
};
struct Mix {
    View fn, scale, base;
    Mix(const Weights& w, const std::string& p, int n)
        : fn(w(p + "_fn", DR, n)), scale(w(p + "_scale", n / HC)), base(w(p + "_base", n)) {}
};
struct DenseLayer {
    Mix attn, ffn;
    View an, ao, fn, fo, qa, qn, kva, cn, sink, qb, gate, o, kb, vb;
    View ik, ikn, iqb, iwp, value, key_gate, ape, norm;
    View fg, fu, fd, router, bias, rdown, rup;
    View ekv[HC + 1], ern, eb, eg, gamma, scale;
    DenseLayer(const GgufMin& file, int il, int card)
        : DenseLayer(Weights{file, "blk." + std::to_string(il) + "."}, il, card) {}
private:
    DenseLayer(const Weights& w, int il, int c) : attn(w, "hc_attn", HC * 2), ffn(w, "hc_ffn", HC * 2) {
        auto rows = [c](View v) { return v.rows_at(c * (v.rows / NC), v.rows / NC); };
        auto cols = [c](View v) { return v.cols_at(c * (v.cols / NC), v.cols / NC); };
        const int h = layer_heads(il);
        an = w("attn_norm", N), ao = w("post_attention_norm", N);
        fn = w("ffn_norm", N), fo = w("post_ffw_norm", N);
        qa = w("attn_q_a", N, QLR), qn = w("attn_q_a_norm", QLR);
        kva = w("attn_kv_a_mqa", N, KROW), cn = w("attn_kv_a_norm", KVL);
        sink = cols(w("attn_sinks", h));
        qb = rows(w("attn_q_b", QLR, h * HD)), gate = rows(w("attn_gate", N, h * HD));
        o = cols(w("attn_output", h * HD, N));
        kb = rows(w("attn_k_b", NOPE, KVL, h)), vb = rows(w("attn_v_b", KVL, HD, h));
        if (sparse_layer(il)) {
            ik = w("indexer.attn_k", N, IXD), ikn = w("indexer.k_norm", IXD);
            iqb = w("indexer.attn_q_b", QLR, IXH * IXD), iwp = w("indexer.proj", N, IXH);
            value = w("indexer_compressor_value", IXD, IXD), key_gate = w("indexer_compressor_gate", IXD, IXD);
            ape = w("indexer_compressor_ape", IXD, KPOOL), norm = w("indexer_compressor_norm", IXD);
        }
        if (!il) {
            fg = rows(w("ffn_gate", N, FFD)), fu = rows(w("ffn_up", N, FFD)), fd = cols(w("ffn_down", FFD, N));
        } else {
            fg = rows(w("ffn_gate_shexp", N, FE)), fu = rows(w("ffn_up_shexp", N, FE));
            fd = cols(w("ffn_down_shexp", FE, N));
            router = w("ffn_gate_inp", N, NE), bias = w("exp_probs_b", NE);
            rdown = w("ffn_routed_down", N, LAT), rup = w("ffn_routed_up", LAT, N);
        }
        if (ple_index(il) >= 0) {
            const View m = w("engram_kv", EW, N * (HC + 1));
            for (int i = 0; i <= HC; ++i) ekv[i] = m.rows_at(i * N, N);
            ern = w("engram_lookup_norm", EDIM, ECOL), eb = w("engram_kv_b", N, HC + 1);
            eg = w("engram_gate", N, HC), gamma = w("engram_pre_gamma", N), scale = w("engram_hc_scale", N, HC);
        }
    }
};
struct Dense {
    View embedding, norm, head;
    Mix mix;
    std::vector<int32_t> token_map;
    explicit Dense(const GgufMin& file) : mix({file, ""}, "output_hc", HC) {
        const Weights w{file, ""};
        embedding = w("token_embd", N, NV), norm = w("output_norm", N), head = w("output", N, NV);
        const std::string p = "hy_v4_flash.";
        auto check = [&](const char* key, const auto& expected) {
            auto a = file.ua(p + "ple." + key);
            if (!std::equal(a.begin(), a.end(), std::begin(expected), std::end(expected)))
                throw std::runtime_error(std::string("hy41: incompatible Engram ") + key);
        };
        check("layers", std::array<uint64_t, 4>{1, 11, 21, 31});
        check("layer_multipliers", EG_MUL), check("head_offsets", EG_OFF), check("head_vocab_sizes", EG_VOC);
        const auto m = file.ia(p + "engram.token_map");
        if (embedding.t->type != G_BF16 || file.i(p + "engram.pad_token_id") != EG_PAD || m.size() != NV ||
            file.i(p + "expert_count") != NE || file.i(p + "expert_used_count") != TK || file.i(p + "block_count") != NL)
            throw std::runtime_error("hy41: incompatible GGUF model or token map");
        token_map.assign(m.begin(), m.end());
    }
};
} // namespace hy41::iq
