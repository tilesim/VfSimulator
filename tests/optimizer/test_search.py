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
        p.values['buf'] = replace(p.values['buf'], shape=(2048,))
        loop = p.body[0]
        loop.count = 32
        loop.body[1:3] = [I('VABS', ['x'], ['x']) for _ in range(8)]
        loop.body[-1].src = ['x']
        result = optimize_from_program(p, options=SearchOptions(True, True))
        self.assertLess(result.best_cycles, result.baseline_cycles)
        step, = result.plan.loops
        self.assertEqual(sorted(step.order), sorted(
            (i, lane) for lane in range(step.factor) for i in range(len(loop.body))))
        self.assertEqual(predict_from_program(result.best_program, out_dir=None)['cycles'],
                         result.best_cycles)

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
        self.assertIn(4, pred[5])
        op = nodes[5].inputs[0]
        stateful = replace(op, memory_access=replace(op.memory_access, address_state_id='ptr'))
        self.assertFalse(movable(replace(nodes[5], inputs=(stateful,))))
