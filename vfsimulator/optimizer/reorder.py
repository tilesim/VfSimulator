from .dependencies import movable, predecessors


def schedule_order(body, nodes, vf, *, implicit_unroll=False, stages=None):
    """Topological list scheduling, by source stage or remaining chain length."""
    order = list(range(len(nodes)))
    def can_move(node):
        return movable(node) and not (implicit_unroll and any(
            op.memory_access for op in (*node.inputs, *node.outputs)))

    start = 0
    while start < len(nodes):
        if not can_move(nodes[start]):
            start += 1
            continue
        end = start + 1
        while end < len(nodes) and can_move(nodes[end]):
            end += 1
        pred = predecessors(body[start:end], nodes[start:end], vf)
        successors = [[] for _ in pred]
        for i, parents in enumerate(pred):
            for p in parents:
                successors[p].append(i)
        height = [1] * len(pred)
        for i in reversed(range(len(pred))):
            height[i] += max((height[j] for j in successors[i]), default=0)
        ready = {i for i, parents in enumerate(pred) if not parents}
        for slot in range(start, end):
            i = min(ready, key=lambda j: (stages[start+j] if stages else -height[j], j))
            ready.remove(i)
            order[slot] = start + i
            for j in successors[i]:
                pred[j].remove(i)
                if not pred[j]:
                    ready.add(j)
        start = end
    return tuple(order)
