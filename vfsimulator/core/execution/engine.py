from __future__ import annotations
from vfsimulator.core.params.types import UarchParameters
from collections import deque
from vfsimulator.core.execution.instruction import DynamicInstruction
from vfsimulator.core.execution.prepare import ValueStorageLookup
from vfsimulator.core.uarch.registers import Registers
from vfsimulator.core.uarch.shq import SHQ
from vfsimulator.core.uarch.exq import EXQ
from vfsimulator.core.uarch.exu import EXU
from vfsimulator.core.uarch.lsu import LSU
from vfsimulator.core.uarch.idu import DispatchBudget, IDU
from vfsimulator.core.uarch.ifu import IFU
from vfsimulator.core.execution.loop_control import LoopControl
from vfsimulator.core.execution.membar import MembarController, TimedMembarController
from vfsimulator.core.uarch.ooo import OoO
from vfsimulator.core.trace.recorder import TraceRecorder
from vfsimulator.core.trace.writer import SimulationResult, dump_logs
from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG


class SimulationCycleLimit(RuntimeError):
    """The simulation exhausted its cycle budget before completion."""


class Engine:
    def __init__(self, program, uarch: UarchParameters, db, fallback_dtype="fp32"):
        self.program = program
        self.uarch = uarch
        self.db = db
        self.fallback_dtype = fallback_dtype
        self.cycle = 0
        self.last_done_cycle = 0
        self.next_admission = 0
        self.active_uops = {}
        self._admission_cache = {}
        self.pipe = deque()
        values = ValueStorageLookup(program.values)
        self.registers = Registers(uarch, db, values, dtype=fallback_dtype)
        self.shq = SHQ(uarch)
        self.exu = EXU(uarch, db)
        self.exq = EXQ(uarch, db, self.registers, self.exu)
        self.trace = TraceRecorder(self.registers)
        startup = db.vf_timing.startup_cost
        self.control = (
            TimedMembarController(db, "fp32", uarch.membar_timing, issue_floor=startup)
            if uarch.membar_timing is not None
            else MembarController(db, "fp32")
        )
        self.lsu = LSU(uarch, db, self.registers, self.shq, self.trace, self.control)
        self.loops = LoopControl(
            uarch, program.top_block_loop_bounds, program.empty_top_blocks,
            program.repeat_top_blocks, program.total_top_blocks,
        )
        self.idu = IDU(uarch, db, self.loops, values)
        self.ooo = OoO(uarch, self.registers, self.shq, self.exq, self.exu, self.trace)
        self.ifu = IFU(program.instructions)
        self.explicit = uarch.use_explicit_idu_credit_bank
        self.vector_credit = self.registers.get_free_preg()
        self.predicate_credit = self.registers.get_free_predicate()
        self.shq_credit = self.shq.get_free_shq()
        self.pending_shq = 0
        self.pending_lsq = 0
        self._stream_single_run = False
        self._stream_consumed = False

    def use_instruction_stream(self, cursor):
        if self.program.instructions:
            raise ValueError('instruction stream requires an unmaterialized program')
        self.ifu.set_provider(cursor)
        self.loops.set_trace_records_enabled(False)
        self._stream_single_run = True

    def clear_instruction_stream(self):
        self.ifu.clear_provider()

    def _admission_info(self, inst):
        mode = inst.attributes.get("catalog_mode")
        key = (inst.op, inst.form, inst.instruction_class, mode)
        cached = self._admission_cache.get(key)
        if cached is not None:
            return cached
        profile = self.db.resolve_inst(
            inst.op,
            inst.form,
            dtype=self.fallback_dtype,
            instruction_class=inst.op_class,
            memory_mode=mode,
        )
        spec = None
        if profile.op_class in ("LOAD", "STORE"):
            spec = DEFAULT_INSTRUCTION_CATALOG.lookup(inst.op)
            if mode is not None:
                spec = spec.memory_modes.get(mode) if spec else None
            if spec is None or spec.ub_transfer_bytes <= 0:
                raise ValueError("Missing Catalog UB transfer semantics")
        self._admission_cache[key] = (profile, spec)
        return profile, spec

    def admit(self, inst):
        if not isinstance(inst, DynamicInstruction) or inst.type != "inst":
            raise TypeError("Engine admits only prepared Canonical instructions")
        profile, spec = self._admission_info(inst)
        u = self.registers.rename(inst, profile, self.cycle)
        u.admission_seq = self.next_admission
        self.next_admission += 1
        self.registers.bind_align_state(u, inst.attributes)
        if spec is not None:
            u.ub_transfer_bytes = spec.ub_transfer_bytes
            u.uses_special_load_slot = spec.uses_special_load_slot
            self.lsu.enqueue(u, self.cycle, self.uarch.ooo_to_lsq_delay)
        else:
            self.shq.enqueue(u, self.cycle, self.uarch.ooo_to_shq_delay)
        self.shq.reserve(u)
        self.active_uops[u.inst_id] = u
        return u

    def reservation(self, inst):
        values = self.registers.value_storage
        return (
            sum((values.is_register(x) for x in inst.dst)),
            sum((values.is_predicate(x) for x in inst.dst)),
            int(inst.op_class == "COMPUTE"),
            int(inst.op_class in ("LOAD", "STORE")),
            int(inst.op_class in ("COMPUTE", "STORE")),
        )

    def has_pending(self, seq, cls):
        return (
            any((i.stream_seq < seq and i.op_class == cls for i in self.idu.window))
            or any((i.stream_seq < seq and i.op_class == cls for _, i in self.pipe))
            or self.lsu.has_pending_before(seq, cls)
        )

    def backend_step(self):
        c = self.cycle
        for component in (self.registers, self.trace):
            component.cycle = c
        self.shq.run_shq_release_events(c)
        self.registers.run_src_release_events(c)
        completed = sorted(
            [*self.exu.finish(c), *self.lsu.finish(c)], key=lambda u: u.admission_seq
        )
        for u in completed:
            self.trace._log("done", u)
            self.trace._log_done_simple(u)
            self.last_done_cycle = max(self.last_done_cycle, u.done_cycle)
            self.registers.on_uop_done(u)
            self.registers.try_free_dests(u)
            self.active_uops.pop(u.inst_id)
        self.registers.try_free_eligible_pregs()
        self.lsu.update_ready(c)

        blocked = set()
        counts = self.lsu._issue_ready_lsu(c, 0, 0, 0, blocked)
        # First-pass loads may wake compute consumers in this cycle.
        self.shq.update_ready(c, self.registers)
        self.lsu.update_ready(c, stores_only=True)
        used = [False] * self.exu.issue_ports
        if self.uarch.enable_isu_queue_model:
            self.ooo.dispatch(c, set())
            for port in range(self.exu.issue_ports):
                if used[port]:
                    continue
                selected = self.exq.pop_ready(port, c)
                if selected is None:
                    continue
                fu_type, u = selected
                self.exu.start(u, port, fu_type, c, queued=True)
                self.registers.on_uop_start(u)
                self.trace._log("start", u)
                self.trace._log_start_simple(u)
                used[port] = True
        else:
            self.ooo.issue_direct_from_shq(c, set(), used)
        self.lsu.update_ready(c, stores_only=True)
        self.lsu._issue_ready_lsu(c, *counts, blocked)

    def run(self, out_dir):
        if self._stream_single_run:
            if self._stream_consumed:
                raise RuntimeError('streamed Engine supports exactly one run')
            if out_dir is not None:
                raise ValueError('streamed scoring cannot export a diagnostic trace')
            self._stream_consumed = True
        delay = self.uarch.idu_to_ooo_delay
        max_cycles = self.program.params.get("max_cycles", 1000000)
        completed = False
        while self.cycle < max_cycles:
            c = self.cycle
            self.registers.cycle = c
            self.trace.cycle = c
            delta = self.registers.update_visibility(c)
            shq_delta = self.shq.update_visibility(c)
            if self.explicit:
                self.vector_credit += delta["preg_free"]
                self.predicate_credit += delta["predicate_free"]
                self.shq_credit += shq_delta
            while self.pipe and self.pipe[0][0] <= c:
                _, inst = self.pipe.popleft()
                if self.explicit:
                    r = self.reservation(inst)
                    self.pending_shq -= r[2]
                    self.pending_lsq -= r[3]
                self.admit(inst)
            pending = [0] * 5
            if not self.explicit:
                for _, inst in self.pipe:
                    for index, count in enumerate(self.reservation(inst)):
                        pending[index] += count
            while self.idu.can_accept() and (not self.ifu.done()):
                inst = self.ifu.next_inst()
                if inst.type == "membar":
                    self.control.accept_membar(inst, c)
                    continue
                self.idu.accept(inst)
                self.control.observe_instruction(inst)
            self.control.update(
                self.has_pending,
                cycle=c,
                has_pending_dispatch=lambda seq: any(
                    (i.stream_seq < seq for i in self.idu.window)
                )
                or any((i.stream_seq < seq for _, i in self.pipe)),
            )
            budget = DispatchBudget(
                self.vector_credit
                if self.explicit
                else max(0, self.registers.get_free_preg() - pending[0]),
                self.predicate_credit
                if self.explicit
                else max(0, self.registers.get_free_predicate() - pending[1]),
                max(
                    0,
                    self.shq.get_free_shq_queue()
                    - (self.pending_shq if self.explicit else pending[2]),
                ),
                max(
                    0,
                    self.lsu.get_free_lsq()
                    - (self.pending_lsq if self.explicit else pending[3]),
                ),
                self.shq_credit
                if self.explicit
                else max(0, self.shq.get_free_shq() - pending[4]),
            )
            for inst in self.idu.dispatch(c, budget, self.ifu):
                if self.explicit:
                    r = self.reservation(inst)
                    self.vector_credit -= r[0]
                    self.predicate_credit -= r[1]
                    self.shq_credit -= r[4]
                    if delay > 0:
                        self.pending_shq += r[2]
                        self.pending_lsq += r[3]
                if delay > 0:
                    self.pipe.append((c + delay, inst))
                else:
                    self.admit(inst)
            self.backend_step()
            self.last_done_cycle = max(
                self.last_done_cycle,
                self.control.last_retire_cycle
                if hasattr(self.control, "last_retire_cycle")
                else 0,
            )
            if (
                self.ifu.done()
                and self.idu.empty()
                and (not self.active_uops)
                and (not self.pipe)
                and self.control.empty()
            ):
                completed = True
                break
            self.cycle += 1
        if not completed:
            raise SimulationCycleLimit(
                f"Simulation did not complete before max_cycles: cycle={self.cycle}"
            )
        trace_path = dump_logs(self, out_dir) if out_dir is not None else None
        return SimulationResult(
            self.cycle,
            self.last_done_cycle + self.db.vf_timing.drain_cost,
            str(out_dir) if out_dir is not None else None,
            trace_path,
        )
