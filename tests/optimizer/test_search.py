import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

from vfsimulator import (
    StorageKind as K, VfSimInst as I, VfSimLoop as L, VfSimMembar as Bar,
    VfSimMemoryAccess as Mem, VfSimProgram as P, VfSimValue as V,
    predict_from_program, program_to_canonical,
)
from vfsimulator.optimizer import SearchOptions, optimize_from_program
from vfsimulator.optimizer.reorder import schedule_order
from vfsimulator.optimizer.unroll import expand, factors


def fixture():
    values = {s: V(s, K.REGISTER, 'fp32') for s in ('x', 'y', 'z', 'acc')}
    values['buf'] = V('buf', K.UB, 'fp32', (512,), 'ub')
    body = [
        I('VLDS', ['buf'], ['x'], memory_accesses=(Mem('buf', 'read', '64*i', 64),)),
        I('VABS', ['x'], ['y']),
        I('VADD', ['acc', 'y'], ['acc']),
        I('VSTS', ['acc'], ['buf'], memory_accesses=(Mem('buf', 'write', '64*i', 64),)),
    ]
    return P([L(8, body, name='i')], values=values)


class OptimizerTests(unittest.TestCase):
    def test_only_candidate_cycle_limit_can_be_skipped(self):
        from vfsimulator.core.execution.engine import SimulationCycleLimit
        p = fixture()
        def score(candidate, **kw):
            if candidate is not p and len(candidate.body[0].body) > 8:
                raise SimulationCycleLimit("larger candidate timed out")
            return {"cycles": 100 if candidate is p else 80, "raw": {"ok": True}}
        with patch("vfsimulator.optimizer.search.predict_from_program", side_effect=score):
            r = optimize_from_program(p, options=SearchOptions(unroll=True))
            self.assertEqual(r.prediction, {"cycles": 80, "raw": {"ok": True}})
        for effects, error in [([SimulationCycleLimit()], SimulationCycleLimit),
                               ([{"cycles": 100}, RuntimeError("internal")], RuntimeError),
                               ([{"cycles": 100}, TimeoutError()], TimeoutError)]:
            with patch("vfsimulator.optimizer.search.predict_from_program", side_effect=effects):
                with self.assertRaises(error):
                    optimize_from_program(p, options=SearchOptions(unroll=True))

    def test_default_scores_only_once(self):
        p = fixture()
        with patch('vfsimulator.optimizer.search.predict_from_program',
                   wraps=predict_from_program) as scorer:
            result = optimize_from_program(p)
            self.assertIs(result.best_program, p)
            self.assertEqual(result.plan.loops, ())
            self.assertEqual(scorer.call_count, 1)

    def test_search_replay(self):
        for unroll, reorder in [(True, False), (False, True), (True, True)]:
            p = fixture()
            snapshot = copy.deepcopy(p)
            r = optimize_from_program(p, options=SearchOptions(unroll, reorder))
            self.assertLessEqual(r.best_cycles, r.baseline_cycles)
            self.assertEqual(p, snapshot)
            self.assertEqual(r.best_cycles, predict_from_program(r.best_program, out_dir=None)['cycles'])

    def test_unroll_address_and_carried_value(self):
        p = fixture()
        vf = program_to_canonical(p)
        loop, values, ids = expand(p.body[0], vf.context[0], vf, p.values, 2)
        self.assertEqual(loop.count, 4)
        self.assertEqual(ids, tuple((i, lane) for lane in range(2) for i in range(4)))
        self.assertEqual(loop.body[6].src[0], loop.body[2].dst[0])
        self.assertEqual(loop.body[2].src[0], 'acc')
        self.assertEqual(loop.body[6].dst[0], 'acc')
        nodes = program_to_canonical(replace(p, body=[loop], values=values)).context[0].body
        for i, lane in [(0, 0), (4, 1)]:
            offset = nodes[i].inputs[0].memory_access.offset
            self.assertEqual(offset.constant, 64 * lane)
            self.assertEqual(offset.terms[0].coefficient, 128)

    def test_delivered_winner_replays(self):
        p = fixture()
        loop = p.body[0]
        loop.body[1:3] = [I('VABS', ['x'], ['x']) for _ in range(8)]
        loop.body[-1].src = ['x']
        result = optimize_from_program(p, options=SearchOptions(True, True))
        self.assertLess(result.best_cycles, result.baseline_cycles)
        step, = result.plan.loops
        self.assertEqual(sorted(step.order), sorted(
            (i, lane) for lane in range(step.factor) for i in range(len(loop.body))))
        self.assertEqual(predict_from_program(result.best_program, out_dir=None)['cycles'],
                         result.best_cycles)

    def test_oversize_candidate_skipped_before_scoring(self):
        p = fixture()
        def fits(candidate):
            return len(candidate.body[0].body) <= 8  # original 4, U2 8, U4 16
        def score(candidate, **kwargs):
            self.assertTrue(fits(candidate))
            return {'cycles': 1000 - 10 * len(candidate.body[0].body)}
        with patch('vfsimulator.optimizer.search.fits_register_banks', side_effect=fits), \
             patch('vfsimulator.optimizer.search.predict_from_program', side_effect=score):
            r = optimize_from_program(p, options=SearchOptions(unroll=True))
        self.assertEqual(r.plan.loops[0].factor, 2)
        with patch('vfsimulator.optimizer.search.fits_register_banks', return_value=False):
            r = optimize_from_program(p, options=SearchOptions(True, True))
        self.assertIs(r.best_program, p)

    def test_final_gain_gate(self):
        for cycles, accepted in [(976, False), (975, False), (974, True)]:
            with self.subTest(cycles=cycles):
                p = fixture()
                with patch('vfsimulator.optimizer.search.predict_from_program',
                           side_effect=lambda candidate, **kw: {
                               'cycles': 1000 if candidate is p else cycles}):
                    result = optimize_from_program(p, options=SearchOptions(unroll=True))
                self.assertEqual(result.best_cycles, cycles if accepted else 1000)
                self.assertEqual(bool(result.plan.loops), accepted)
                self.assertEqual(result.best_program is p, not accepted)

    def test_ready_order_and_barrier(self):
        p = fixture()
        body = [I('VABS', ['x'], ['z']), I('VABS', ['x'], ['y']),
                I('VABS', ['y'], ['acc']), Bar(), *p.body[0].body]
        p.body = [L(4, body, name='i')]
        vf = program_to_canonical(p)
        nodes = vf.context[0].body
        order = schedule_order(body, nodes, vf)
        self.assertEqual(order[0], 1)
        self.assertEqual(order[3], 3)
        self.assertEqual(set(order[:3]), {0, 1, 2})
        self.assertEqual(factors(p.body[0], nodes), ())

    def test_alias_predicate_and_post_update(self):
        from vfsimulator.optimizer.dependencies import predecessors, movable
        p = fixture()
        p.values.update({n: V(n, K.PREDICATE_REGISTER, 'bool') for n in ('m', 'p')})
        p.values['alias'] = replace(p.values['buf'], value_id='alias')
        body = [I('PSET_B32', [], ['m']), I('VLDS', ['buf'], ['x']),
                I('VCMP_GT', ['x', 'x', 'm'], ['p']), I('VSEL', ['x', 'x', 'p'], ['y']),
                I('VSTS', ['y', 'm'], ['buf']), I('VLDS', ['alias'], ['z'])]
        p.body = [L(4, body)]
        vf = program_to_canonical(p)
        nodes = vf.context[0].body
        pred = predecessors(body, nodes, vf)
        self.assertIn(2, pred[3])
        self.assertIn(3, pred[4])  # VSEL produces the stored value.
        self.assertNotIn(4, pred[5])
        op = nodes[5].inputs[0]
        stateful = replace(op, memory_access=replace(op.memory_access, address_state_id='ptr'))
        self.assertTrue(movable(replace(nodes[5], inputs=(stateful,))))
        updating = replace(stateful, memory_access=replace(stateful.memory_access, update_mode='post_update'))
        self.assertFalse(movable(replace(nodes[5], inputs=(updating,))))

    def test_unroll_only_scores_exact_interleave_with_invariant_pointer(self):
        p = fixture()
        loop = p.body[0]
        loop.count = 2
        loop.body.pop(2)  # remove recurrence, store the independent VABS result
        loop.body[-1].src = ['y']
        for inst in (loop.body[0], loop.body[-1]):
            inst.memory_accesses = (replace(inst.memory_accesses[0], address_state_id='ptr'),)
        def order_score(candidate, **kwargs):
            body = candidate.body[0].body
            if len(body) == 6:
                for inst in body:
                    if inst.memory_accesses:
                        self.assertEqual(inst.memory_accesses[0].address_state_id, 'ptr')
                if [n.op for n in body] == ['VLDS']*2 + ['VABS']*2 + ['VSTS']*2:
                    return {'cycles': 90}
            return {'cycles': 100}
        with patch('vfsimulator.optimizer.search.predict_from_program', side_effect=order_score):
            r = optimize_from_program(p, options=SearchOptions(unroll=True))
            self.assertEqual(r.best_cycles, 90)
            # Same view/offset is not an ordering constraint without a barrier.
            for inst in (loop.body[0], loop.body[-1]):
                inst.memory_accesses = (replace(inst.memory_accesses[0], offset=0),)
            self.assertEqual(optimize_from_program(p, options=SearchOptions(unroll=True)).best_cycles, 90)
            loop.body.append(Bar())
            self.assertEqual(optimize_from_program(p, options=SearchOptions(unroll=True)).best_cycles, 100)
