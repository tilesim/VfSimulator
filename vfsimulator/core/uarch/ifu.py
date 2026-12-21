from collections import deque

from vfsimulator.core.execution.instruction import DynamicInstruction
from vfsimulator.core.params.types import UarchParameters


def _enabled(cfg: UarchParameters) -> bool:
    return (cfg.ifu_loop_refetch_latency > 0 and not cfg.theoretical_limit_mode
            and not cfg.theoretical_limit_vloop_only)



class IFU:
    """Consume a prepared Canonical stream; no parsing, naming inference, or expansion."""

    def __init__(self, instructions):
        self.stream = deque(instructions)
        self._provider = None
        self._peeked = None

        self._block = -1
        self._iteration = ()
        self._body_size = self._first_cycle = self._prefix_cycle = 0
        self._tail_cycles = deque()

    def can_supply(self, inst: DynamicInstruction, cycle: int, cfg: UarchParameters) -> bool:
        """Apply refill timing only at a back edge of the same innermost loop."""
        if not _enabled(cfg) or self._body_size <= cfg.ifu_loop_buffer_size:
            return True
        nxt = inst.iter_stack
        if (inst.top_block_id != self._block or not nxt or len(nxt) != len(self._iteration)
                or nxt[-1] <= 0 or nxt[-1] != self._iteration[-1] + 1
                or tuple(nxt[:-1]) != self._iteration[:-1]):
            return True

        width = cfg.IDU_issue_width
        prefix = self._body_size - len(self._tail_cycles)
        late = 0
        if prefix:
            # Stalls in the overlapping tail do not delay the refill.
            late = max(0, self._prefix_cycle - self._first_cycle + 1
                       - (prefix + width - 1) // width)
        batches = (self._body_size + width - 1) // width
        return cycle >= self._first_cycle + batches + late + cfg.ifu_loop_refetch_latency

    def on_dispatch(self, inst: DynamicInstruction, cycle: int, cfg: UarchParameters) -> None:
        """Keep only the iteration identity and the last W dispatch timestamps."""
        if not _enabled(cfg):
            return
        iteration = tuple(inst.iter_stack)
        if not iteration or self._block != inst.top_block_id or self._iteration != iteration:
            self._block = inst.top_block_id
            self._iteration = iteration
            self._first_cycle = cycle
            self._body_size = 0
            self._tail_cycles.clear()
        if not iteration:
            return
        self._body_size += 1
        self._tail_cycles.append(cycle)
        if len(self._tail_cycles) > cfg.ifu_refetch_overlap_instructions:
            self._prefix_cycle = self._tail_cycles.popleft()

    def set_provider(self, provider):
        if self.stream:
            raise ValueError('instruction provider requires an empty prepared stream')
        self._provider = iter(provider)

    def clear_provider(self):
        self._provider = None
        self._peeked = None

    def done(self):
        if self._provider is not None:
            if self._peeked is None:
                self._peeked = next(self._provider, None)
            return self._peeked is None
        return not self.stream

    def next_inst(self):
        if self._provider is not None:
            if self.done():
                return None
            instruction, self._peeked = self._peeked, None
            return instruction
        return self.stream.popleft() if self.stream else None

    def take(self, count: int):
        result = []
        while len(result) < count and not self.done():
            result.append(self.next_inst())
        return result
