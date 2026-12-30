import unittest
from dataclasses import replace

from tests.core_support import dispatch_budget, engine_for, expanded, parse_memory_body


class SplitDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vf = parse_memory_body(
            'vlds(a,p,0,NORM); vlds(b,p,64,NORM); vlds(c,p,128,NORM);'
            'vmula(a,b,c,mask,MODE_ZEROING); vadd(c,b,a,mask,MODE_ZEROING);'
        )
        cls.instructions = expanded(cls.vf)

    def batches(self, instructions, **uarch):
        engine = engine_for(replace(self.vf, uarch=uarch))
        for inst in instructions:
            engine.idu.accept(inst)
        result = []
        for cycle in range(100, 100 + len(instructions)):
            if engine.idu.empty():
                break
            batch = engine.idu.dispatch(cycle, dispatch_budget(engine))
            self.assertTrue(batch)
            result.append([i.op for i in batch])
        self.assertTrue(engine.idu.empty())
        return result

    def test_accumulator_needs_two_slots_and_closes_group(self):
        self.assertEqual(self.batches(self.instructions), [
            ['PSET_B32', 'VLDS', 'VLDS', 'VLDS'], ['VMULA'], ['VADD']
        ])
        _, _, _, _, acc, add = self.instructions
        self.assertEqual(self.batches([add, add, add, acc, add]),
                         [['VADD', 'VADD', 'VADD', 'VMULA'], ['VADD']])

    def test_register_files_and_operand_positions(self):
        mask = self.instructions[0].dst[0]
        add = self.instructions[-1]
        predicate = replace(add, op='PAND', src=[mask] * 3, dst=[mask])
        dual = replace(add, op='DUAL', dst=add.src[:2])
        self.assertEqual(self.batches([predicate, dual, add]),
                         [['PAND'], ['DUAL'], ['VADD']])

    def test_single_wide_and_theoretical_dispatch(self):
        acc = self.instructions[-2]
        self.assertEqual(self.batches([acc, acc], IDU_issue_width=1),
                         [['VMULA'], ['VMULA']])
        self.assertEqual(self.batches([acc, acc], theoretical_limit_mode=True),
                         [['VMULA', 'VMULA']])
