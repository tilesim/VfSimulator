"""Streamed lowering preserves scheduling, value lifetimes and public controls."""
from dataclasses import replace
from pathlib import Path
import contextlib
import io
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from api.common.schema import CanonicalLoop, InductionVariable
from api.input_api import InputAPI
from api.json.serialization import canonical_vf_info_to_dict
from core.execution.engine import Engine
from core.execution.prepare import prepare_program, CoreLoweringPass
from core.execution.scoring_stream import (
    prepare_scoring_stream, run_scoring_stream, set_scoring_stream_enabled,
)
from core.params.database import ParamDB
from core.params.uarch import resolve_uarch
from core.simulator import CoreVfCostModel

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'VFtest/canonical/fixtures'


class ScoringStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = ParamDB(base_dir=ROOT)

    def tearDown(self):
        set_scoring_stream_enabled(False)

    def load(self, name='v1_valid_loop.json', rows=None):
        vf = InputAPI.load_json(FIXTURES / name)
        if rows is not None:
            vf = replace(vf, params={**vf.params, 'ROWS': rows}, context=tuple(
                replace(node, count=rows) if isinstance(node, CanonicalLoop) else node
                for node in vf.context
            ))
        return vf

    def routes(self, vf):
        result = []
        for enabled in (False, True):
            set_scoring_stream_enabled(enabled)
            result.append(CoreVfCostModel(ROOT, None).run_vf_info(vf))
        self.assertEqual(result[0]['scoring_mode'], 'eager')
        self.assertEqual(result[1]['scoring_mode'], 'scoring')
        for key in ('cycles_executed', 'vf_end_cycle', 'linear_inst_count'):
            self.assertEqual(result[0][key], result[1][key])
        return result

    def test_default_and_loop_carried_routes(self):
        for name in ('v1_valid_loop.json', 'v1_valid_loop_carried.json', 'v1_valid_top_blocks.json'):
            with self.subTest(name=name):
                self.routes(self.load(name))

    def test_static_plan_does_not_materialize_the_dynamic_stream(self):
        vf = self.load(rows=4096)
        cfg = resolve_uarch(self.db.base_uarch, vf.uarch)
        with patch('core.execution.expansion.DynamicExpander.prepare_structured_stream', side_effect=AssertionError('eager scan')):
            plan = prepare_scoring_stream(vf, self.db, cfg)
        self.assertEqual(plan.program.instructions, ())
        self.assertEqual(plan.cursor.event_count, 4096)
        self.assertLessEqual(plan.cursor.lifetimes.abstract_event_count, 6)

    def test_lifetime_flags_match_eager_at_interior_and_exit_iterations(self):
        for name in ('v1_valid_loop.json', 'v1_valid_loop_carried.json'):
            vf = self.load(name, rows=32)
            cfg = resolve_uarch(self.db.base_uarch, vf.uarch)
            eager = prepare_program(vf, self.db, cfg)
            plan = prepare_scoring_stream(vf, self.db, cfg)
            streamed = list(plan.cursor)
            self.assertEqual(len(eager.instructions), len(streamed))
            for expected, actual in zip(eager.instructions, streamed):
                with self.subTest(name=name, sequence=expected.stream_seq):
                    for field in ('op', 'form', 'src', 'dst', 'iteration_path', 'block_key_by_level', 'block_end_levels'):
                        self.assertEqual(getattr(expected, field), getattr(actual, field))
                    self.assertEqual(tuple(expected.src_value_instance_release), actual.src_value_instance_release)
                    self.assertEqual(tuple(expected.dst_value_instance_keep), actual.dst_value_instance_keep)

    def test_unrolled_carried_lifetimes_and_static_counters(self):
        for unroll in (2, 4):
            vf = self.load('v1_valid_loop_carried.json', rows=32)
            vf = replace(vf, context=(replace(vf.context[0], unroll=unroll),))
            cfg = resolve_uarch(self.db.base_uarch, vf.uarch)
            eager = prepare_program(vf, self.db, cfg)
            plan = prepare_scoring_stream(vf, self.db, cfg, include_counters=True)
            stream = list(plan.cursor)
            self.assertEqual([(tuple(i.src_value_instance_release),tuple(i.dst_value_instance_keep)) for i in eager.instructions],
                             [(i.src_value_instance_release,i.dst_value_instance_keep) for i in stream])
            self.routes(vf)
        vf = self.load(rows=32)
        plan = prepare_scoring_stream(vf, self.db, resolve_uarch(self.db.base_uarch, vf.uarch), include_counters=True)
        self.assertEqual(plan.counters.loop_loads, 32)
        self.assertEqual(plan.counters.vector_dups, 0)

    def test_unrolled_loop_tail_keeps_its_dispatch_gate(self):
        vf = self.load('v1_valid_loop_carried.json', rows=64)
        loop = replace(vf.context[0], unroll=4)
        update = loop.body[0]
        tail = replace(update, instruction_id='tail', inputs=(
            replace(update.inputs[0], value_id='acc.exit'), update.inputs[1],
        ), outputs=(replace(update.outputs[0], value_id='final'),))
        vf = InputAPI.from_canonical(replace(vf, context=(loop, tail), values={
            **vf.values, 'final': replace(vf.values['acc.back'], definition_id='final',
                                        logical_id='final', producer_node_id='tail'),
        }, params={**vf.params, 'max_cycles': 1000}))
        self.routes(vf)

    def test_preparation_refusal_falls_back_but_budget_errors_propagate(self):
        vf = self.load()
        set_scoring_stream_enabled(True)
        lower = CoreLoweringPass().lower
        with patch('core.execution.cursor_lifetime.MAX_ABSTRACT_EVENTS', 1), \
                patch.object(CoreLoweringPass, 'lower', wraps=lower) as lowering:
            result = CoreVfCostModel(ROOT, None).run_vf_info(vf)
        lowering.assert_called_once()
        self.assertEqual(result['scoring_mode'], 'eager-fallback:abstract-event-cap')
        limited = replace(vf, uarch={**vf.uarch, 'canonical_dynamic_instruction_limit': 1})
        with self.assertRaisesRegex(RuntimeError, 'canonical_dynamic_instruction_limit=1'):
            CoreVfCostModel(ROOT, None).run_vf_info(limited)

    def test_stream_engine_and_plan_are_single_use_and_provider_is_detached(self):
        vf = self.load()
        cfg = resolve_uarch(self.db.base_uarch, vf.uarch)
        for fail in (False, True):
            current = replace(vf, params={**vf.params, 'max_cycles': 1}) if fail else vf
            plan = prepare_scoring_stream(current, self.db, cfg)
            engine = Engine(plan.program, cfg, self.db)
            engine.trace.enabled = False
            if fail:
                with self.assertRaisesRegex(RuntimeError, 'max_cycles'):
                    run_scoring_stream(plan, engine)
            else:
                run_scoring_stream(plan, engine)
            self.assertIsNone(engine.ifu._provider)
            with self.assertRaisesRegex(RuntimeError, 'exactly one run'):
                engine.run(None)
            with self.assertRaisesRegex(RuntimeError, 'exactly one run'):
                run_scoring_stream(plan, Engine(plan.program, cfg, self.db))

    def test_trace_request_keeps_eager_and_preserves_logs(self):
        vf = self.load()
        with tempfile.TemporaryDirectory() as temp:
            outputs = [Path(temp)/str(i) for i in range(2)]
            for enabled, output in zip((False, True), outputs):
                set_scoring_stream_enabled(enabled)
                result = CoreVfCostModel(ROOT, output).run_vf_info(vf)
                self.assertEqual(result['scoring_mode'], 'eager')
            for filename in ('trace.json', 'sim_history.json', 'start_by_cycle.json', 'done_by_cycle.json'):
                self.assertEqual((outputs[0]/filename).read_bytes(), (outputs[1]/filename).read_bytes())

    def test_block_repeat_matches_flat_rows_and_roundtrips(self):
        cases = [InputAPI.load_json(FIXTURES/'block_repeat'/name) for name in ('flat.json','compactA.json','compactB.json')]
        results = [self.routes(vf)[1] for vf in cases]
        # PAND, PSEL and dual-destination VDINTLV split at dispatch in all layouts.
        self.assertEqual({r['vf_end_cycle'] for r in results}, {270})
        self.assertEqual({r['scoring_event_count'] for r in results}, {335})
        self.assertTrue(any(node.get('block_repeat') for node in canonical_vf_info_to_dict(cases[1])['context']))
        bad = replace(cases[1], context=tuple(replace(n, unroll=2) if isinstance(n, CanonicalLoop) and n.block_repeat else n for n in cases[1].context))
        with self.assertRaisesRegex(ValueError, 'block_repeat'):
            CoreVfCostModel(ROOT, None).run_vf_info(bad)

    def test_deep_loops_and_theoretical_modes(self):
        original = self.load()
        for depth in (4, 8, 16):
            node = replace(original.context[0], count=2)
            for level in range(depth-1):
                node = CanonicalLoop(f'outer.{level}', InductionVariable(f'outer_i{level}'), 1, body=(node,))
            vf = InputAPI.from_canonical(replace(original, context=(node,), params={**original.params,'max_cycles':1000}))
            self.routes(vf)
        for direct in (False, True):
            vf = self.load()
            results=[]
            for enabled in (False, True):
                set_scoring_stream_enabled(enabled)
                results.append(CoreVfCostModel(ROOT,None,theoretical_limit_vloop_only=not direct,
                                              theoretical_limit_direct_issue=direct).run_vf_info(vf))
            self.assertEqual(results[0]['vf_end_cycle'],results[1]['vf_end_cycle'])

    def test_cli_switch_accepts_only_one_and_explicit_output_wins(self):
        import main as cli
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            shutil.copytree(ROOT/'configs',path/'configs')
            for value in ('0','false','no','off','true','1'):
                for explicit in (False, True):
                    args=['main.py','--trace',str(FIXTURES/'v1_valid_loop.json')]
                    if explicit: args += ['--out_dir',str(path/'logs')]
                    output=io.StringIO()
                    with patch.object(cli,'__file__',str(path/'main.py')),patch('sys.argv',args),patch.dict(os.environ,{'VFSIM_SCORING_STREAM':value}),contextlib.redirect_stdout(output):
                        self.assertEqual(cli.main(),0)
                    expected='scoring' if value=='1' and not explicit else 'eager'
                    self.assertIn('scoringMode='+expected,output.getvalue())


if __name__ == '__main__':
    unittest.main()
