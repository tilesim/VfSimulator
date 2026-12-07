from __future__ import annotations
from vfsimulator.core.params.types import UarchParameters
from bisect import bisect_right

class LoopControl:

    def __init__(self, uarch: UarchParameters, top_block_loop_bounds, empty_top_blocks,
                 repeat_top_blocks=None, total_top_blocks=None):
        self.theoretical_limit_mode = uarch.theoretical_limit_mode
        self.theoretical_limit_vloop_only = uarch.theoretical_limit_vloop_only
        self.block_base_cycle = {}
        self.innermost_iter_dispatch_stride = uarch.innermost_iter_dispatch_stride
        self.vloop_to_dispatch_delay = uarch.vloop_to_dispatch_delay
        self.initial_top_block_vloop_start_cycle = uarch.initial_top_block_vloop_start_cycle
        self.nested_vloop_initial_start_gap = uarch.nested_vloop_initial_start_gap
        self.loop1_min_feedback_gap = uarch.loop1_min_feedback_gap
        self.total_top_blocks = len(top_block_loop_bounds) if total_top_blocks is None else total_top_blocks
        self.repeat_top_blocks = repeat_top_blocks or {}
        self.repeat_bases = sorted(self.repeat_top_blocks)
        self.empty_top_blocks = {int(item) for item in empty_top_blocks or ()}
        self.top_block_loop_bounds = {int(k): list(v or []) for k, v in top_block_loop_bounds.items()}
        self.top_block_vloop_start = {}
        self.top_block_body_open_time = {}
        self.vloop_start = {}
        self.body_open_time = {}
        self.last_dispatch_time = {}
        self.vloop_trace = []
        self.trace_records_enabled = True
        self._active_top_block = -1
        self._init_vloop_starts()

    def _get_block_bounds(self, top_block_id: int):
        repeat = self._repeat_at(top_block_id)
        if repeat is not None:
            return repeat[1]['bounds']
        return list(self.top_block_loop_bounds.get(int(top_block_id), []))

    def _repeat_at(self, top_block_id):
        index = bisect_right(self.repeat_bases, top_block_id) - 1
        if index >= 0:
            base = self.repeat_bases[index]
            repeat = self.repeat_top_blocks[base]
            if top_block_id < base + repeat['count']:
                return base, repeat
        return None

    def set_trace_records_enabled(self, enabled):
        self.trace_records_enabled = bool(enabled)
        if not enabled:
            self.vloop_trace.clear()

    def retained_state_count(self):
        """Live runtime entries, excluding static metadata and trace history."""
        return sum(len(table) for table in (
            self.top_block_vloop_start, self.top_block_body_open_time,
            self.vloop_start, self.body_open_time, self.last_dispatch_time, self.block_base_cycle,
        ))

    def _get_block_depth(self, top_block_id: int) -> int:
        return len(self._get_block_bounds(top_block_id))

    def _set_top_block_vloop(self, top_block_id: int, start_cycle: int):
        top_block_id = int(top_block_id)
        start_cycle = int(start_cycle)
        if top_block_id in self.top_block_vloop_start:
            return
        self.top_block_vloop_start[top_block_id] = start_cycle
        self.top_block_body_open_time[top_block_id] = start_cycle + self.vloop_to_dispatch_delay

    def _record_vloop(self, top_block_id: int, loop_id: str, it, start_cycle: int):
        if not self.trace_records_enabled:
            return
        self.vloop_trace.append({
            'top_block_id': int(top_block_id),
            'loop_id': loop_id,
            'iter': list(it),
            'start_cycle': int(start_cycle)
        })

    def _make_key(self, top_block_id: int, loop_id: str, it) -> tuple:
        return (int(top_block_id), str(loop_id), tuple(it))

    def _set_vloop_start(self, key, start_cycle: int):
        """
        key:
          (tbid, "loop0", ())
          (tbid, "loop1", (i,))
          (tbid, "loop2", (i,j))
        """
        if key in self.vloop_start:
            return
        start_cycle = int(start_cycle)
        self.vloop_start[key] = start_cycle
        self.body_open_time[key] = start_cycle + self.vloop_to_dispatch_delay
        tbid, loop_id, it = key
        self._record_vloop(tbid, loop_id, it, start_cycle)

    def _init_top_block_nested_starts(self, top_block_id: int, top_vloop_start: int):
        self._open_nested_chain(top_block_id, [], top_vloop_start,
                                self._get_block_bounds(top_block_id))

    def _open_nested_chain(self, top_block_id, iterations, start_cycle, bounds):
        level = len(iterations)
        while level < len(bounds):
            self._set_vloop_start(self._make_key(top_block_id, f'loop{level}', iterations), start_cycle)
            if bounds[level] <= 0:
                break
            iterations = [*iterations, 0]
            start_cycle += self.nested_vloop_initial_start_gap
            level += 1

    def _init_vloop_starts(self):
        """
        Initialize top_block 0 only:
          top_block 0 VLOOP = 19
        then initialize its nested starts.
        """
        if self.total_top_blocks <= 0:
            return
        first_top = self._next_nonempty_top_block(0)
        if first_top is None:
            return
        start_cycle = int(self.initial_top_block_vloop_start_cycle)
        self._set_top_block_vloop(first_top, start_cycle)
        self._init_top_block_nested_starts(first_top, start_cycle)

    def _next_nonempty_top_block(self, start: int):
        top_block_id = max(0, int(start))
        while top_block_id < self.total_top_blocks:
            repeat = self._repeat_at(top_block_id)
            if repeat is not None and repeat[1]['empty']:
                top_block_id = repeat[0] + repeat[1]['count']
                continue
            if top_block_id not in self.empty_top_blocks:
                return top_block_id
            top_block_id += 1
        return None

    def _normalize_block_key(self, raw_key, top_block_id: int):
        """
        IFU raw_key:
          ("loop0", ())
          ("loop1", (i,))
          ("loop2", (i,j))
        Here we prepend top_block_id namespace.
        """
        if isinstance(raw_key, (list, tuple)) and len(raw_key) == 2:
            loop_id = raw_key[0]
            it = tuple(raw_key[1]) if isinstance(raw_key[1], (list, tuple)) else ()
            return self._make_key(top_block_id, loop_id, it)
        return None

    def _current_inner_block_key(self, inst):
        """
        Pick the deepest loop block that this instruction actually belongs to.

        A top-level loop body can contain instructions before/after sibling
        inner loops. Those instructions only carry a loop0 key; gating them on
        the top block's maximum depth would incorrectly make them wait for an
        inner-loop VLOOP that has not started yet.
        """
        top_block_id = int(inst.top_block_id)
        depth = self._get_block_depth(top_block_id)
        bk = inst.block_key_by_level
        if isinstance(bk, list) and len(bk) >= 1:
            key = self._normalize_block_key(bk[-1], top_block_id)
            if key is not None:
                return key
        iter_stack = inst.iter_stack
        inst_depth = int(inst.loop_depth)
        active_depth = min(depth, inst_depth)
        if active_depth <= 0:
            return None
        if active_depth == 1:
            return self._make_key(top_block_id, 'loop0', ())
        if active_depth == 2 and len(iter_stack) >= 1:
            return self._make_key(top_block_id, 'loop1', (int(iter_stack[0]),))
        if active_depth == 3 and len(iter_stack) >= 2:
            return self._make_key(top_block_id, 'loop2', (int(iter_stack[0]), int(iter_stack[1])))
        return None

    def _update_last_dispatch(self, inst, cycle: int):
        """
        Record last dispatch time for all nested blocks this inst belongs to.
        """
        top_block_id = int(inst.top_block_id)
        depth = self._get_block_depth(top_block_id)
        bk = inst.block_key_by_level
        if isinstance(bk, list):
            for raw_key in bk:
                key = self._normalize_block_key(raw_key, top_block_id)
                if key is not None:
                    self.last_dispatch_time[key] = int(cycle)
            return
        iter_stack = inst.iter_stack
        if depth == 1:
            self.last_dispatch_time[self._make_key(top_block_id, 'loop0', ())] = int(cycle)
        elif depth == 2 and len(iter_stack) >= 1:
            self.last_dispatch_time[self._make_key(top_block_id, 'loop1', (int(iter_stack[0]),))] = int(cycle)
        elif depth == 3 and len(iter_stack) >= 2:
            self.last_dispatch_time[self._make_key(top_block_id, 'loop2', (int(iter_stack[0]), int(iter_stack[1])))] = int(cycle)
            self.last_dispatch_time[self._make_key(top_block_id, 'loop1', (int(iter_stack[0]),))] = int(cycle)
            self.last_dispatch_time[self._make_key(top_block_id, 'loop0', ())] = int(cycle)

    def _trigger_next_vloops(self, inst, cycle: int):
        """
        Dynamically trigger:
        1) next sibling top-level block
        2) next nested block inside current top-level block
        """
        top_block_id = int(inst.top_block_id)
        depth = self._get_block_depth(top_block_id)
        bounds = self._get_block_bounds(top_block_id)
        if bool(inst.is_last_in_top_block):
            next_tbid = self._next_nonempty_top_block(top_block_id + 1)
            if next_tbid is not None:
                if next_tbid not in self.top_block_vloop_start:
                    self._set_top_block_vloop(next_tbid, cycle)
                    self._init_top_block_nested_starts(next_tbid, cycle)
        if depth <= 0:
            return
        end_levels = inst.block_end_levels
        if not isinstance(end_levels, list) or not end_levels:
            return
        iter_stack = inst.iter_stack
        if not isinstance(iter_stack, list):
            return
        for level in range(1, depth):
            if level not in end_levels or len(iter_stack) < level:
                continue
            iterations = list(iter_stack[:level])
            if iterations[-1] + 1 >= bounds[level - 1]:
                continue
            key = self._make_key(top_block_id, f'loop{level}', iterations)
            end_cycle = self.last_dispatch_time.get(key, int(cycle))
            next_start = end_cycle
            if level == 1:
                next_start = max(end_cycle, self.vloop_start.get(key, end_cycle) + self.loop1_min_feedback_gap)
            iterations[-1] += 1
            self._open_nested_chain(top_block_id, iterations, next_start, bounds)

    def can_dispatch(self, inst, cycle):
        top_open = self.top_block_body_open_time.get(inst.top_block_id)
        if top_open is None or cycle < top_open:
            return False
        inner_key = self._current_inner_block_key(inst)
        if self.theoretical_limit_vloop_only or inner_key is None:
            return True
        open_cycle = self.body_open_time.get(inner_key)
        if open_cycle is None or cycle < open_cycle:
            return False
        if self.theoretical_limit_mode:
            return True
        iteration = inst.iter_stack[-1] if inst.iter_stack else 0
        if iteration == 0 and inner_key not in self.block_base_cycle:
            self.block_base_cycle[inner_key] = cycle
        base_cycle = self.block_base_cycle.get(inner_key)
        return base_cycle is not None and cycle >= base_cycle + int(iteration) * self.innermost_iter_dispatch_stride

    def notify_dispatch(self, inst, cycle):
        self._update_last_dispatch(inst, cycle)
        self._trigger_next_vloops(inst, cycle)
        if not self.trace_records_enabled:
            self._retire_closed_keys(inst)

    def _retire_closed_keys(self, inst):
        # Ordered IDU dispatch proves that blocks older than this instruction
        # cannot be queried again. Keep the current block and any lookahead.
        if inst.top_block_id > self._active_top_block:
            self._active_top_block = inst.top_block_id
            for table in (self.top_block_vloop_start, self.top_block_body_open_time):
                for block in tuple(table):
                    if block < self._active_top_block:
                        del table[block]
            for table in (self.vloop_start, self.body_open_time, self.last_dispatch_time, self.block_base_cycle):
                for key in tuple(table):
                    if key[0] < self._active_top_block:
                        del table[key]
        for level in inst.block_end_levels:
            if level == 0 and not inst.is_last_in_top_block:
                continue
            if level < len(inst.block_key_by_level):
                key = self._normalize_block_key(inst.block_key_by_level[level], inst.top_block_id)
                for table in (self.vloop_start, self.body_open_time, self.last_dispatch_time, self.block_base_cycle):
                    table.pop(key, None)
