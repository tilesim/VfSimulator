from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG
from vfsimulator.api.common.schema import CanonicalInstruction, InstructionClass
from vfsimulator.api.common.symbols import dtype_element_bytes


def movable(node):
    if not isinstance(node, CanonicalInstruction):
        return False
    spec = DEFAULT_INSTRUCTION_CATALOG.lookup(node.opcode)
    if (not spec or spec.align_state_operation or spec.implicit_post_update_bytes
            or node.instruction_class == InstructionClass.CONTROL):
        return False
    if set(node.attributes) - {"catalog_mode"}:
        return False
    for op in (*node.inputs, *node.outputs):
        a = op.memory_access
        if a and (a.address_state_id or a.update_mode != "none" or a.post_update_delta_bytes):
            return False
    return True


def _memory_edge(a, b):
    x, y = a.memory_access, b.memory_access
    if x.access_kind.value == y.access_kind.value == "read":
        return False
    if x.base_object_id != y.base_object_id:
        return True  # do not infer disjointness across unknown allocations
    ux = x.address_unit_bytes or dtype_element_bytes(a.dtype)
    uy = y.address_unit_bytes or dtype_element_bytes(b.dtype)
    if not ux or not uy or not x.span or not y.span:
        return True
    def terms(expr, unit):
        return {t.variable_id: t.coefficient * unit for t in expr.terms}
    if terms(x.offset, ux) != terms(y.offset, uy):
        return True
    left, right = x.offset.constant * ux, y.offset.constant * uy
    return left < right + y.span * uy and right < left + x.span * ux


def predecessors(body, nodes, vf):
    """Canonical RAW plus name hazards when re-emitting a non-SSA TileSim program."""
    graph = [set() for _ in nodes]
    writers, readers, producers = {}, {}, {}
    memory = []
    for i, (inst, node) in enumerate(zip(body, nodes)):
        for op in node.inputs:
            producer = vf.values[op.value_id].producer_node_id
            if producer in producers:
                graph[i].add(producers[producer])
        producers[node.instruction_id] = i
        # UB operands denote views, not mutable register names. Use byte
        # ranges below instead of adding a false WAW/WAR for the whole view.
        ub_names = {vf.values[op.value_id].logical_id for op in (*node.inputs, *node.outputs)
                    if op.memory_access}
        src, dst = set(inst.src) - ub_names, set(inst.dst) - ub_names
        for name in src | dst:
            if name in writers:
                graph[i].add(writers[name])
        for name in dst:
            graph[i].update(readers.pop(name, ()))
            writers[name] = i
        for name in src - dst:
            readers.setdefault(name, set()).add(i)
        accesses = [op for op in (*node.inputs, *node.outputs) if op.memory_access]
        for j, old in memory:
            if any(_memory_edge(a, b) for a in old for b in accesses):
                graph[i].add(j)
        if accesses:
            memory.append((i, accesses))
    return graph
