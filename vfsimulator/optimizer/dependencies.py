from vfsimulator.api.common.instruction_catalog import DEFAULT_INSTRUCTION_CATALOG
from vfsimulator.api.common.schema import CanonicalInstruction, InstructionClass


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
        # Identifying a pointer does not imply that this instruction advances it.
        if a and (a.update_mode != "none" or a.post_update_delta_bytes is not None):
            return False
    return True


def predecessors(body, nodes, vf):
    """Canonical RAW plus name hazards when re-emitting a non-SSA TileSim program."""
    graph = [set() for _ in nodes]
    writers, readers, producers = {}, {}, {}
    for i, (inst, node) in enumerate(zip(body, nodes)):
        for op in node.inputs:
            producer = vf.values[op.value_id].producer_node_id
            if producer in producers:
                graph[i].add(producers[producer])
        producers[node.instruction_id] = i
        # UB ordering is supplied by explicit barriers, not inferred from views.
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
    return graph
