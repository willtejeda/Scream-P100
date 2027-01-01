"""Logical weights for hy41_ref. Only the current layer's dense tensors stay expanded."""
import ctypes as ct
import mmap
from pathlib import Path

import gguf
import numpy as np


NAMES = {
    'input_layernorm.weight': 'attn_norm', 'post_attention_layernorm.weight': 'ffn_norm',
    'self_attn.q_a_proj.weight': 'attn_q_a', 'self_attn.q_a_layernorm.weight': 'attn_q_a_norm',
    'self_attn.q_b_proj.weight': 'attn_q_b', 'self_attn.kv_a_proj_with_mqa.weight': 'attn_kv_a_mqa',
    'self_attn.kv_a_layernorm.weight': 'attn_kv_a_norm', 'self_attn.learnable_sink_param': 'attn_sinks',
    'self_attn.linear_gate.weight': 'attn_gate', 'self_attn.o_proj.weight': 'attn_output',
    'self_attn.post_proj_norm.weight': 'post_attention_norm', 'mlp.gate.weight': 'ffn_gate_inp',
    'mlp.gate.e_score_correction_bias': 'exp_probs_b', 'mlp.post_fc2_norm.weight': 'post_ffw_norm',
    'mlp.routed_expert_down_proj.weight': 'ffn_routed_down', 'mlp.routed_expert_up_proj.weight': 'ffn_routed_up',
    'mlp.combine_output_norm.weight': 'post_ffw_norm', 'engram_layer.unified_pre_gamma': 'engram_pre_gamma',
}
for proj in ('gate', 'up', 'down'):
    NAMES[f'mlp.{proj}_proj.weight'] = f'ffn_{proj}'
    NAMES[f'mlp.shared_experts.{proj}_proj.weight'] = f'ffn_{proj}_shexp'
for part in ('fn', 'scale', 'base'):
    NAMES[f'hc_attn_layer.hc_pre.hc_{part}'] = f'hc_attn_{part}'
    NAMES[f'hc_mlp_layer.hc_pre.hc_{part}'] = f'hc_ffn_{part}'


class GG:
    def __init__(self, path):
        reader = gguf.GGUFReader(path)
        self.token_map = reader.fields['hy_v4_flash.engram.token_map'].contents()
        self.tensors = {t.name: t for t in reader.tensors}
        self.mapping = reader.data._mmap
        self.cache = {}
        lib = ct.CDLL(str(Path(__file__).resolve().parents[2] / 'build/hy41-gguf/ref_rows.so'))
        self.unpack = lib.unpack_rows
        self.unpack.argtypes = (ct.c_void_p, ct.c_size_t, ct.c_uint32, ct.c_int, ct.c_int, ct.c_void_p)
        self.unpack.restype = ct.c_int

    def release(self):
        self.cache.clear()
        self.mapping.madvise(mmap.MADV_DONTNEED)

    def row(self, name, lo=0, hi=None):
        t = self.tensors[name + ('.bias' if name.endswith('exp_probs_b') else '.weight')]
        shape = tuple(map(int, reversed(t.shape)))
        data = t.data
        if hi is not None:
            data = data[lo:hi]
            shape = (hi - lo, *shape[1:])
        out = np.empty(shape, dtype=np.float32)
        if self.unpack(data.ctypes.data, data.nbytes, int(t.tensor_type), shape[-1], out.size // shape[-1], out.ctypes.data):
            raise ValueError(f'incompatible GGUF tensor: {name}')
        return out

    def get(self, il, name):
        key = f'blk.{il}.{name}'
        if key not in self.cache:
            self.cache[key] = self.row(key)
        return self.cache[key]

    def expert(self, il, proj, e):
        return self.row(f'blk.{il}.ffn_{proj}_exps', e, e + 1)[0]

    def __call__(self, key):
        _, _, il, field = key.split('.', 3)
        if field in NAMES:
            return self.get(il, NAMES[field])
        _, part, *rest = field.split('.')
        if part in ('key_projs', 'value_proj'):
            i = 4 if part == 'value_proj' else int(rest[0])
            if rest[-1] == 'bias': return self.get(il, 'engram_kv_b')[i]
            return self.get(il, 'engram_kv')[i * 3072:(i + 1) * 3072]
        i = int(rest[0])
        if part == 'lookup_per_head_norms': return self.get(il, 'engram_lookup_norm')[i]
        if part == 'unified_per_hc_scales': return self.get(il, 'engram_hc_scale')[i]
        # GGUF already stores the product of the two normalization weights.
        if part == 'norm_key': return self.get(il, 'engram_gate')[i]
        if part == 'norm_query': return np.float32(1)
        raise KeyError(key)
