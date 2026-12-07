"""Streamed lifetimes preserve delayed carried values and runtime failures."""
from dataclasses import replace
from pathlib import Path
import unittest

from api.common.schema import (
    AccessKind, AffineExpression, AffineTerm, CanonicalInstruction, CanonicalLoop,
    CanonicalOperand, CanonicalStorageObject, CanonicalValue, CanonicalVfInfo,
    InductionVariable, InstructionClass, LoopCarriedValue, MemoryAccess,
    OperandRole, StorageKind,
)
from api.input_api import InputAPI
from core.execution.cursor_lifetime import UnsupportedStream
from core.execution.prepare import prepare_program
from core.execution.scoring_stream import prepare_scoring_stream, set_scoring_stream_enabled
from core.params.database import ParamDB
from core.params.uarch import resolve_uarch
from core.simulator import CoreVfCostModel

ROOT = Path(__file__).resolve().parents[1]


def carried_chain(stages=3, trips=20, unroll=1, registers=8):
    """Use each load immediately, then again after 'stages' loop iterations."""
    values = {
        'mem.in': CanonicalValue('mem.in', 'mem', StorageKind.UB, 'fp32', (64,), storage_object_id='ub.mem'),
        'v.load.0': CanonicalValue('v.load.0', 'ld0', StorageKind.REGISTER, 'fp32', (64,), 'vload.0'),
        'o.add.0': CanonicalValue('o.add.0', 'add0', StorageKind.REGISTER, 'fp32', (64,), 'vadd.0'),
    }
    carried = []
    for stage in range(stages):
        entry, exit_id, logical = f'entry.{stage}', f'exit.{stage}', f'state.{stage}'
        values[entry] = CanonicalValue(entry, logical, StorageKind.REGISTER, 'fp32', (64,))
        values[exit_id] = replace(values[entry], definition_id=exit_id, producer_node_id='loop.0')
        carried.append(LoopCarriedValue(logical, entry,
                       'v.load.0' if stage == 0 else f'entry.{stage-1}', exit_id))
    load = CanonicalInstruction('vload.0', 'VLDS', InstructionClass.LOAD, 'fp32',
        inputs=(CanonicalOperand('mem.in', OperandRole.MEMORY, 'fp32', MemoryAccess(
            'ub.mem', AffineExpression(terms=(AffineTerm('i0', 64),)), AccessKind.READ, 64)),),
        outputs=(CanonicalOperand('v.load.0', OperandRole.DESTINATION, 'fp32'),))
    add = CanonicalInstruction('vadd.0', 'VADD', InstructionClass.COMPUTE, 'fp32',
        inputs=(CanonicalOperand(f'entry.{stages-1}', OperandRole.SOURCE, 'fp32'),
                CanonicalOperand('v.load.0', OperandRole.SOURCE, 'fp32')),
        outputs=(CanonicalOperand('o.add.0', OperandRole.DESTINATION, 'fp32'),))
    loop = CanonicalLoop('loop.0', InductionVariable('i0'), trips, unroll,
                         tuple(carried), (load, add))
    return InputAPI.from_canonical(CanonicalVfInfo((loop,), values,
        storage_objects={'ub.mem': CanonicalStorageObject('ub.mem', StorageKind.UB, (4096,))},
        params={'max_cycles': 1000}, uarch={'vreg_num': registers}))


class CarriedLifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = ParamDB(ROOT)
        cls.model = CoreVfCostModel(ROOT, None)

    def tearDown(self):
        set_scoring_stream_enabled(False)

    def compare(self, vf, should_stream):
        cfg = resolve_uarch(self.db.base_uarch, vf.uarch)
        if should_stream:
            eager = prepare_program(vf, self.db, cfg)
            plan = prepare_scoring_stream(vf, self.db, cfg)
            streamed = list(plan.cursor)
            self.assertEqual(len(eager.instructions), len(streamed))
            self.assertEqual(
                [(tuple(i.src_value_instance_release), tuple(i.dst_value_instance_keep)) for i in eager.instructions],
                [(i.src_value_instance_release, i.dst_value_instance_keep) for i in streamed],
            )
        else:
            with self.assertRaisesRegex(UnsupportedStream, 'alias-back-edge'):
                prepare_scoring_stream(vf, self.db, cfg)
        results = []
        for enabled in (False, True):
            set_scoring_stream_enabled(enabled)
            try:
                result = self.model.run_vf_info(vf)
            except RuntimeError as error:
                results.append(('error', str(error)))
            else:
                results.append(('success', result['cycles_executed'], result['vf_end_cycle'], result['linear_inst_count']))
                if enabled:
                    if should_stream:
                        self.assertEqual(result['scoring_mode'], 'scoring')
                    else:
                        self.assertIn('alias-back-edge', result['scoring_mode'])
                        self.assertEqual(result['scoring_event_count'], -1)
        self.assertEqual(results[0], results[1])
        if results[0][0] == 'error':
            self.assertIn('max_cycles', results[0][1])
        return results[0]

    def test_delayed_carried_chains_unroll_and_register_pressure(self):
        for stages in (1, 2, 3, 5):
            for trips, unroll in ((0, 1), (4, 1), (6, 1), (7, 1), (20, 1), (12, 2), (28, 4)):
                for registers in (8, 16):
                    with self.subTest(stages=stages, trips=trips, unroll=unroll, registers=registers):
                        self.compare(carried_chain(stages, trips, unroll, registers),
                                     stages == 1 or trips // unroll <= 6)

    def test_original_regression_and_safe_back_edges(self):
        self.assertEqual(self.compare(carried_chain(), False)[2], 142)
        for invariant in (False, True):
            vf = carried_chain(stages=1)
            loop = vf.context[0]
            back = 'invariant' if invariant else 'entry.0'
            if invariant:
                vf = replace(vf, values={**vf.values, back: replace(vf.values['entry.0'], definition_id=back, logical_id=back)})
            loop = replace(loop, carried_values=(replace(loop.carried_values[0], back_edge_value_id=back),))
            self.compare(InputAPI.from_canonical(replace(vf, context=(loop,))), True)

    def test_nested_exit_transfers_and_non_register_states(self):
        for storage in StorageKind:
            vf = carried_chain(stages=1)
            dtype = ('bool' if storage == StorageKind.PREDICATE_REGISTER else
                     'uint32' if storage == StorageKind.SCALAR else 'fp32')
            entry = CanonicalValue('nested.entry', 'nested', storage, dtype,
                storage_object_id='ub.mem' if storage == StorageKind.UB else None)
            values = {**vf.values, entry.definition_id: entry,
                'nested.back': replace(entry, definition_id='nested.back', producer_node_id='nested'),
                'nested.exit': replace(entry, definition_id='nested.exit', producer_node_id='loop.0')}
            inner = CanonicalLoop('nested', InductionVariable('j'), 1,
                carried_values=(LoopCarriedValue('nested', 'nested.entry', 'nested.entry', 'nested.back'),))
            outer = replace(vf.context[0], body=(*vf.context[0].body, inner), carried_values=(
                *vf.context[0].carried_values, LoopCarriedValue('nested', 'nested.entry', 'nested.back', 'nested.exit')))
            context = (outer,)
            if storage == StorageKind.PREDICATE_REGISTER:
                values['nested.entry'] = replace(entry, producer_node_id='pset.entry')
                pset = CanonicalInstruction('pset.entry', 'PSET_B32', InstructionClass.COMPUTE, 'b32',
                    outputs=(CanonicalOperand('nested.entry', OperandRole.DESTINATION, 'bool'),))
                load, add, inner = outer.body
                add = replace(add, inputs=(*add.inputs, CanonicalOperand('nested.entry', OperandRole.PREDICATE, 'bool')))
                context = (pset, replace(outer, body=(load, add, inner)))
            with self.subTest(storage=storage):
                self.compare(InputAPI.from_canonical(replace(vf, values=values, context=context,
                             schema_version=2 if storage == StorageKind.PREDICATE_REGISTER else 1)),
                             storage not in (StorageKind.REGISTER, StorageKind.PREDICATE_REGISTER))


if __name__ == '__main__':
    unittest.main()
