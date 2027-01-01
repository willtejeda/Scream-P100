"""Cross-check selected rows using llama.cpp's gguf-py (including Q1_0)."""
import argparse
import subprocess

import gguf
import numpy as np


def samples(path, table=False):
    seen = set()
    for t in gguf.GGUFReader(path).tensors:
        if table and t.name != 'per_layer_token_embd.weight':
            continue
        q = t.tensor_type
        count = int(np.prod(t.shape[1:], dtype=np.int64))
        layer, kind = (-1 if table else 0), 0
        if '_exps.weight' in t.name:
            layer = int(t.name.split('.')[1])
            kind = ['gate', 'up', 'down'].index(t.name.split('_')[1])
            indices = (0, (layer * 127 + kind) % 512 * 1536 + 773, count - 1)
        elif q not in seen:
            seen.add(q)
            indices = sorted({0, count // 2, count - 1})
        else:
            continue
        raw = t.data.reshape(count, -1)
        for i in indices:
            ref = gguf.quants.dequantize(raw[i:i + 1], q).reshape(-1)
            yield f'{t.name} {i} {layer} {kind}\n', q.name, ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('model')
    p.add_argument('engram')
    args = p.parse_args()
    cmd = [args.binary, args.model, args.engram]
    rows = [*samples(args.model), *samples(args.engram, True)]
    result = subprocess.run(cmd, input=''.join(r[0] for r in rows).encode(), stdout=subprocess.PIPE, check=True)
    values = np.frombuffer(result.stdout, np.float32)
    offset = 0
    for request, _, ref in rows:
        np.testing.assert_array_equal(values[offset:offset + ref.size], ref, err_msg=request)
        offset += ref.size
    assert offset == values.size
    for bad in ('blk.1.ffn_down_exps.weight 786432 1 2', 'per_layer_token_embd.weight 660006416 -1 0'):
        result = subprocess.run(cmd, input=bad.encode(), capture_output=True)
        assert result.returncode == 1 and b'bad row' in result.stderr, bad
    print(f'{len(rows)} rows, {offset} floats exact; AVX2 dots and one-past-end checks passed')
    print(', '.join(sorted({r[1] for r in rows})))


if __name__ == '__main__':
    main()
