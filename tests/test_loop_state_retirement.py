"""Scoring retires dead loop state without changing dispatch readiness."""
from dataclasses import replace
from pathlib import Path
import unittest

from api.common.schema import CanonicalLoop, InductionVariable
from api.input_api import InputAPI
from core.execution.loop_control import LoopControl
from core.execution.prepare import prepare_program
from core.params.database import ParamDB
from core.params.uarch import resolve_uarch

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'VFtest/canonical/fixtures'


class LoopStateRetirementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = ParamDB(ROOT)

    def compare(self, vf, pause=0):
        cfg = resolve_uarch(self.db.base_uarch, vf.uarch)
        program = prepare_program(vf, self.db, cfg)
        args = (cfg, program.top_block_loop_bounds, program.empty_top_blocks,
                program.repeat_top_blocks, program.total_top_blocks)
        reference, reclaimed = LoopControl(*args), LoopControl(*args)
        reclaimed.set_trace_records_enabled(False)
        peak, cycle = reclaimed.retained_state_count(), 0
        for inst in program.instructions:
            if inst.type == 'membar':
                continue
            cycle += pause
            first_attempt = cycle
            while True:
                expected = reference.can_dispatch(inst, cycle)
                self.assertEqual(reclaimed.can_dispatch(inst, cycle), expected,
                                 f'dispatch differs at sequence {inst.stream_seq}')
                peak = max(peak, reclaimed.retained_state_count())
                if expected:
                    break
                cycle += 1
                self.assertLess(cycle - first_attempt, 1000000)
            reference.notify_dispatch(inst, cycle)
            reclaimed.notify_dispatch(inst, cycle)
            peak = max(peak, reclaimed.retained_state_count())
            cycle += 1
        self.assertFalse(reclaimed.vloop_trace)
        if any(inst.type == 'inst' for inst in program.instructions):
            self.assertTrue(reference.vloop_trace)
            self.assertGreater(reference.retained_state_count(), 0)
        return peak

    def test_repeated_row_state_is_bounded_and_preserves_each_dispatch(self):
        for name in ('compactA.json', 'compactB.json'):
            vf = InputAPI.load_json(FIXTURES / 'block_repeat' / name)
            for pause in (0, 3):
                peaks = []
                for rows in (8, 64, 256):
                    repeated = replace(vf, context=tuple(replace(node, count=rows)
                        if isinstance(node, CanonicalLoop) and node.block_repeat else node for node in vf.context))
                    with self.subTest(name=name, pause=pause, rows=rows):
                        peaks.append(self.compare(repeated, pause))
                self.assertEqual(len(set(peaks)), 1)

    def test_empty_blocks_preheaders_and_deep_nests(self):
        for name in ('v1_valid_top_blocks.json', 'v1_valid_empty_top_block.json',
                     'v1_valid_loop_carried.json', 'block_repeat/flat.json'):
            with self.subTest(name=name):
                self.compare(InputAPI.load_json(FIXTURES / name), 2)
        vf = InputAPI.load_json(FIXTURES / 'v1_valid_loop_carried.json')
        node = replace(vf.context[0], count=2)
        for level in range(4):
            node = CanonicalLoop(f'outer.{level}', InductionVariable(f'i.{level}'), 2, body=(node,))
        self.compare(InputAPI.from_canonical(replace(vf, context=(node,))), 1)


if __name__ == '__main__':
    unittest.main()
