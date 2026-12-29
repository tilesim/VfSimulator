#!/usr/bin/env python3
"""Build a standalone FP32 example with an independent, exact golden."""
import argparse
import json
import random
import struct
from pathlib import Path

WRAPPER = """#define __aicore__ [aicore]
__attribute__((always_inline)) inline [aicore] void poly_vf(
    __ubuf__ float *x, __ubuf__ float *y) {
    __VEC_SCOPE__ {
        vector_bool mask = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < 16; ++i) {
@BODY@
        }
    }
}

extern "C" __global__ __aicore__ void poly(__gm__ float *input, __gm__ float *output) {
    __ubuf__ float *x = (__ubuf__ float *)get_imm(0);
    __ubuf__ float *y = (__ubuf__ float *)get_imm(0x4000);
    copy_gm_to_ubuf_align_v2(x, input, 0, 1, 16384, 0, 0, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, (event_t)0);
    wait_flag(PIPE_MTE2, PIPE_V, (event_t)0);
    poly_vf(x, y);
    set_flag(PIPE_V, PIPE_MTE3, (event_t)0);
    wait_flag(PIPE_V, PIPE_MTE3, (event_t)0);
    copy_ubuf_to_gm_align_v2(output, y, 0, 1, 16384, 0, 0, 0);
}
"""


def example(folder):
    folder.mkdir(parents=True)
    rng = random.Random(7)
    x = [rng.randint(-16, 16)/8 for _ in range(4096)]
    (folder/'x.bin').write_bytes(struct.pack('<4096f', *x))
    (folder/'y.bin').write_bytes(b'\xff'*16384)
    (folder/'gold.bin').write_bytes(struct.pack('<4096f', *(v*v*v+v for v in x)))
    case = dict(kernel='poly', buffers=[['x.bin', 'x.bin'], ['y.bin', 'gold.bin']],
                ccec_flags=['--cce-simd-vf-fusion=false', '-mllvm', '-cce-aicore-vec-misched=0'])
    (folder/'case.json').write_text(json.dumps(case, indent=2))
    nodes = []
    for j in range(4):
        offset = f'i * 256 + {64*j}'
        chain = [f'vlds(x{j}, x + {offset}, 0, NORM);',
                 f'vmul(a{j}, x{j}, x{j}, mask, MODE_ZEROING);',
                 f'vmul(b{j}, a{j}, x{j}, mask, MODE_ZEROING);',
                 f'vadd(c{j}, b{j}, x{j}, mask, MODE_ZEROING);',
                 f'vsts(c{j}, y + {offset}, 0, NORM_B32, mask);']
        for k, line in enumerate(chain):
            nodes.append(dict(id=f'{j}.{k}', after=[f'{j}.{k-1}'] if k else [], code=line))
    decl = ''.join(f'            vector_f32 x{j}, a{j}, b{j}, c{j};\n' for j in range(4))
    template = WRAPPER.replace('@BODY@', decl+'@BODY@')
    (folder/'dag.json').write_text(json.dumps(dict(template=template, nodes=nodes), indent=2))
    source = template.replace('@BODY@', '\n'.join('            '+n['code'] for n in nodes))
    (folder/'base.cce').write_text(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    example(parser.parse_args().out)
