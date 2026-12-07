"""Opt-in scoring preparation sharing the post-LICM static layout."""
from dataclasses import dataclass
from vfsimulator.core.execution.cursor import CanonicalCursor
from vfsimulator.core.execution.cursor_lifetime import LifetimePlan, UnsupportedStream
from vfsimulator.core.execution.expansion import DynamicExpander, _resolve_iters
from vfsimulator.core.execution.optimization import hoist_loop_invariants
from vfsimulator.core.execution.instruction_counters import InstructionCounters, count_instruction_counters
from vfsimulator.core.execution.prepare import CoreLoweringPass, PreparedProgram, _ProgramAnalysis, _StaticLayout

_enabled = False


def set_scoring_stream_enabled(enabled: bool):
    global _enabled
    _enabled = bool(enabled)


def scoring_stream_enabled():
    return _enabled


@dataclass
class ScoringStream:
    program: PreparedProgram
    cursor: CanonicalCursor
    counters: InstructionCounters | None = None
    consumed: bool = False


def prepare_scoring_stream(vf_info, db, uarch, *, include_counters=False):
    vf_info, stats = hoist_loop_invariants(vf_info)
    payload = CoreLoweringPass().lower(vf_info)
    params = payload['params']
    linear = _StaticLayout(params).flatten(payload['program'])
    layout = DynamicExpander(linear, params, pdb=db,
                             structured_dynamic_instruction_limit=uarch.canonical_dynamic_instruction_limit)
    # The static walk counts events and reachable blocks without a dynamic scan.
    multiplier, stack, count = 1, [], 0
    nonempty = set()
    for pc, node in enumerate(linear):
        kind = node['type']
        if kind == 'loop_begin':
            stack.append(multiplier)
            multiplier *= _resolve_iters(node['iters'], params)
        elif kind == 'loop_end':
            multiplier = stack.pop()
        elif kind in ('inst', 'membar'):
            count += multiplier
            if kind == 'inst' and multiplier:
                nonempty.add(layout.pc_top_block_id.get(pc, 0))
    limit = layout.structured_dynamic_instruction_limit
    if limit is not None and count > limit:
        raise RuntimeError(f'Canonical dynamic instruction count exceeds canonical_dynamic_instruction_limit={limit}. Reduce the loop count/unroll or raise the explicit limit.')
    lifetimes = LifetimePlan(layout, vf_info.values)
    program = PreparedProgram(
        (), payload['values'], params,
        _ProgramAnalysis(params).infer_top_block_loop_bounds(payload['program']),
        set(layout.begin_top_block_id.values()) - set(layout.repeat_top_blocks) - nonempty,
        payload['fallback_dtype'], len(linear), stats,
        layout.repeat_top_blocks, max(1, layout.total_top_blocks),
    )
    counters = count_instruction_counters(vf_info, vf_info.context) if include_counters else None
    return ScoringStream(program, CanonicalCursor(layout, lifetimes, count), counters)


def run_scoring_stream(plan, engine):
    if plan.consumed or plan.cursor.fetched:
        raise RuntimeError('scoring stream supports exactly one run')
    engine.use_instruction_stream(plan.cursor)
    plan.consumed = True
    try:
        result = engine.run(None).to_dict()
    finally:
        engine.clear_instruction_stream()
    result['scoring_mode'] = 'scoring'
    result['scoring_event_count'] = plan.cursor.fetched
    return result
