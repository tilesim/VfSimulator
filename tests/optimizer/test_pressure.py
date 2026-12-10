import unittest

from vfsimulator import (StorageKind as K, VfSimInst as I, VfSimLoop as L,
                         VfSimProgram as P, VfSimValue as V)
from vfsimulator.optimizer.pressure import fits_register_banks


def block(kind, count):
    dtype = 'bool' if kind == K.PREDICATE_REGISTER else 'fp32'
    names = [f'{dtype}{i}' for i in range(count)]
    values = {n: V(n, kind, dtype) for n in names}
    return values, [I('define', [], [n]) for n in names], [I('use', [n]) for n in names]


class PressureTests(unittest.TestCase):
    def test_independent_limits_and_allocation_boundaries(self):
        for nv, np, fits in [(32, 7, True), (33, 0, False), (0, 8, False)]:
            v, vd, vu = block(K.REGISTER, nv)
            p, pd, pu = block(K.PREDICATE_REGISTER, np)
            self.assertEqual(fits_register_banks(P(vd + pd + vu + pu, values=v | p)), fits)

    def test_loop_back_edge_keeps_an_invariant_live(self):
        v, defs, uses = block(K.REGISTER, 33)
        body = [uses[-1], *defs[:-1], *uses[:-1]]
        self.assertTrue(fits_register_banks(P([L(1, body)], values=v)))
        self.assertFalse(fits_register_banks(P([L(2, body)], values=v)))
        self.assertFalse(fits_register_banks(P([L(1, body), uses[-1]], values=v)))

    def test_reuse_and_implicit_unroll(self):
        v, defs, uses = block(K.REGISTER, 5)
        self.assertFalse(fits_register_banks(P([L(16, defs + uses, unroll=8)], values=v)))
        self.assertTrue(fits_register_banks(P([L(16, defs[:-1] + uses, unroll=4)], values=v)))
        p, defs, uses = block(K.PREDICATE_REGISTER, 8)
        self.assertTrue(fits_register_banks(P(defs[:7] + [I('replace', uses[0].src, defs[7].dst)]
                                             + uses[1:], values=p)))
