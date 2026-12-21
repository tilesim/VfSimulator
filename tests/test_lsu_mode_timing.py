"""Shared A5 load slots, unrolled offsets and vector store timing."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from api.input_api import InputAPI
from core.params.database import ParamDB
from core.simulator import CoreVfCostModel
from tests.core_support import expanded, parse_vector_body, records


class LsuModeTimingTest(unittest.TestCase):
    def test_shared_special_load_slot(self):
        model = CoreVfCostModel(out_dir=None)
        for mode, gap in [('US_B8', 1), ('UNPK_B16', 1), ('NORM', 0), ('BLK', 0)]:
            with self.subTest(mode=mode):
                vf = parse_vector_body(f'vlds(x,a,0,BRC_B8); vlds(y,out,0,{mode});')
                wide = replace(vf, uarch={'lsu_special_load_issue_width': 2})
                self.assertEqual(model.predict_vf_cycles(vf) - model.predict_vf_cycles(wide), gap)

    def test_store_beats_and_setup(self):
        db = ParamDB()
        for op in ('VST', 'VSTS'):
            for mode in ('ONEPT_B8', 'ONEPT_B16', 'PK4_B32'):
                profile = db.resolve_inst(op, 'uint32', memory_mode=mode)
                self.assertEqual((profile.lsu_issue_interval, profile.latency), (5, 13))
            for mode in ('INTLV_B8', 'INTLV_B16', 'INTLV_B32'):
                profile = db.resolve_inst(op, 'uint32', memory_mode=mode)
                self.assertEqual((profile.lsu_issue_interval, profile.ub_write_beats,
                                  profile.store_setup_cycles, profile.latency), (2, 2, 1, 12))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stores.cce'
            path.write_text("""void stores(__ubuf__ uint32_t *out) {
                __VEC_SCOPE__ {
                  vector_u32 x;
                  vector_bool p = pset_b32(PAT_ALL);
                  vdup(x, 0u, p, MODE_ZEROING);
                  vsts(x, out, 0, PK4_B32, p);
                  vsts(x, out, 128, NORM_B32, p);
                  vsts(x, x, out, 256, INTLV_B32, p);
                  vsts(x, x, out, 384, INTLV_B32, p);
                  vsts(x, out, 512, NORM_B32, p);
                }
            }""")
            vf = replace(InputAPI.load_cce(path), uarch={'ub_bandwidth_bytes_per_cycle': 256})
            CoreVfCostModel(out_dir=tmp).run_vf_info(vf)
            starts = [r['cy'] for r in records(Path(tmp) / 'start_by_cycle.json') if r['op'] == 'VSTS']
            self.assertEqual([t - starts[0] for t in starts], [0, 5, 7, 10, 12])

    def test_effective_unroll_and_reused_offsets(self):
        for factor in (1, 2, 4, 8):
            vf = parse_vector_body(f"""
                for (int j=0; j<2; ++j) {{
                  #pragma unroll {factor}
                  for (int i=0; i<8; ++i) {{
                    vlds(x,a,128*i,UNPK_B8);
                    vlds(y,out,1024*j+128*i,BRC_B8);
                  }}
                }}""")
            loads = [i for i in expanded(vf) if i.op == 'VLDS']
            self.assertEqual(len(loads), 32)
            for inst in loads:
                expected = factor < 8 and inst.attributes['catalog_mode'] == 'UNPK_B8'
                self.assertEqual(bool(inst.offset_update_id), expected, (factor, inst))
