from dataclasses import replace

from vfsimulator.api.tilesim import VfSimLoop, predict_from_program, program_to_canonical
from .reorder import schedule_order
from .pressure import fits_register_banks
from vfsimulator.core.execution.engine import SimulationCycleLimit
from .types import LoopPlan, OptimizationPlan, SearchOptions, SearchResult
from .unroll import expand, factors


def _paths(body, prefix=()):
    for i, node in enumerate(body):
        if isinstance(node, VfSimLoop):
            path = (*prefix, i)
            if any(isinstance(child, VfSimLoop) for child in node.body):
                yield from _paths(node.body, path)
            else:
                yield path


def _at(body, path):
    for i in path:
        node = body[i]
        body = node.body
    return node


def _set(body, path, loop):
    result = list(body)
    i, *tail = path
    result[i] = replace(body[i], body=_set(body[i].body, tail, loop)) if tail else loop
    return result


def optimize_from_program(program, *, options=SearchOptions(), config_root=None):
    """Greedy per-loop search, scored on the entire VF. Never mutate the input."""
    def score(p):
        return predict_from_program(p, config_root=config_root, out_dir=None,
                                    dump_results=False)

    best = program
    baseline_result = best_result = score(program)
    baseline = cycles = baseline_result["cycles"]
    plans = []
    if options.unroll or options.allow_reorder:
        for path in _paths(program.body):
            seed = best
            vf = program_to_canonical(seed)
            loop, canon = _at(seed.body, path), _at(vf.context, path)
            existing = (seed.params or {}).get(loop.unroll, loop.unroll)
            selected = None
            for factor in (1, *(factors(loop, canon.body) if options.unroll else ())):
                if factor == 1:
                    trial, ids = seed, tuple((i, 0) for i in range(len(loop.body)))
                    clone, cv = loop, vf
                else:
                    clone, values, ids = expand(loop, canon, vf, seed.values, factor)
                    trial = replace(seed, body=_set(seed.body, path, clone), values=values)
                    cv = program_to_canonical(trial)
                identity = tuple(range(len(ids)))
                orders = [identity]
                nodes = _at(cv.context, path).body
                if factor > 1:
                    stages = [idx for idx, lane in ids]
                    interleaved = schedule_order(clone.body, nodes, cv, stages=stages)
                    exact = tuple(sorted(identity, key=stages.__getitem__))
                    # Unroll-only offers fixed layouts; partial interleaving
                    # is a scheduling decision, enabled only by allow_reorder.
                    if interleaved != identity and (interleaved == exact or options.allow_reorder):
                        orders.append(interleaved)
                if options.allow_reorder:
                    order = schedule_order(clone.body, nodes, cv, implicit_unroll=existing != 1)
                    if order not in orders:
                        orders.append(order)
                for order in orders:
                    if factor == 1 and order == identity:
                        continue
                    candidate = trial if order == identity else replace(
                        trial, body=_set(trial.body, path, replace(
                            clone, body=[clone.body[i] for i in order])))
                    if not fits_register_banks(candidate):
                        continue
                    try:
                        prediction = score(candidate)
                    except SimulationCycleLimit:
                        continue
                    candidate_cycles = prediction["cycles"]
                    if candidate_cycles < cycles:
                        best_result = prediction
                        best, cycles = candidate, candidate_cycles
                        if existing == 1:
                            selected = LoopPlan(path, factor, tuple(ids[i] for i in order))
                        else:
                            selected = LoopPlan(path, existing, tuple(
                                (i, lane) for i in order for lane in range(existing)))
            if selected:
                plans.append(selected)
    # Apply the strict 2.5% (1/40) gain gate once, after all loop improvements.
    if (baseline - cycles) * 40 <= baseline:
        return SearchResult(program, baseline, baseline, OptimizationPlan(), baseline_result)
    return SearchResult(best, baseline, cycles, OptimizationPlan(tuple(plans)), best_result)
