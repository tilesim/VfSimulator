"""IFU supply and back-edge timing shared with the native A5 model."""
from dataclasses import replace
import unittest

from api.input_api import InputAPI
from core.execution.instruction import DynamicInstruction
from core.execution.scoring_stream import scoring_stream_enabled, set_scoring_stream_enabled
from core.params.uarch import parse_uarch
from core.simulator import CoreVfCostModel
from core.uarch.ifu import IFU
from tests.core_support import parse_vector_body


class LoopRefetchTest(unittest.TestCase):
    def test_supply_boundary_and_partial_overlap(self):
        cfg = parse_uarch(dict(IDU_issue_width=5, ifu_loop_buffer_size=32,
                               ifu_loop_refetch_latency=7, ifu_refetch_overlap_instructions=12))

        def exercise(count, delay_from, ready, config=cfg):
            ifu = IFU(())
            inst = DynamicInstruction('instruction', top_block_id=3, iter_stack=[0, 0])
            for i in range(count):
                cycle = 100 + i // 5 + (4 if i >= delay_from else 0)
                ifu.on_dispatch(inst, cycle, config)
            nxt = replace(inst, iter_stack=[0, 1])
            if ready > 6:
                self.assertFalse(ifu.can_supply(nxt, 100 + ready - 1, config))
            self.assertTrue(ifu.can_supply(nxt, 100 + ready, config))
            self.assertTrue(ifu.can_supply(replace(nxt, iter_stack=[1, 1]), 106, config))
            self.assertTrue(ifu.can_supply(replace(nxt, top_block_id=4), 106, config))

        exercise(32, 32, 6)
        exercise(33, 33, 14)
        exercise(40, 40, 15)
        exercise(40, 27, 19)
        exercise(40, 28, 15)
        exercise(40, 28, 19, replace(cfg, ifu_refetch_overlap_instructions=0))
        exercise(33, 33, 6, replace(cfg, theoretical_limit_mode=True))
        exercise(33, 33, 6, replace(cfg, theoretical_limit_vloop_only=True))
        exercise(33, 33, 6, replace(cfg, ifu_loop_refetch_latency=0))

    def test_invalid_configuration(self):
        for name in ('ifu_loop_buffer_size', 'ifu_loop_refetch_latency',
                     'ifu_refetch_overlap_instructions'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                parse_uarch({name: -1})
        with self.assertRaisesRegex(ValueError, 'IDU_issue_width'):
            parse_uarch(dict(ifu_loop_refetch_latency=7, IDU_issue_width=0))

    def test_only_back_edges_pay_refetch_latency(self):
        vf = parse_vector_body('for (uint16_t i=0; i<4; ++i) {'
                               'vlds(x,a,i*64,NORM); vlds(y,out,i*64,NORM); }')
        model = CoreVfCostModel(out_dir=None)

        def predict(capacity, latency):
            overrides = dict(ifu_loop_buffer_size=capacity, ifu_loop_refetch_latency=latency)
            return model.predict_vf_cycles(InputAPI.from_canonical(replace(vf, uarch=overrides)))

        self.addCleanup(set_scoring_stream_enabled, scoring_stream_enabled())
        for stream in (False, True):
            with self.subTest(stream=stream):
                set_scoring_stream_enabled(stream)
                resident = predict(2, 7)
                refill = predict(1, 7)
                self.assertGreater(refill, resident)
                self.assertEqual(predict(1, 8), refill + 3)
                self.assertEqual(predict(1, 0), resident)
