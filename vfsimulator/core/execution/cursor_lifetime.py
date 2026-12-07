"""Static release/keep flags from representative loop iteration classes.

Locally refreshed loop bindings use two entry, two interior and two exit groups.
Alias-only carried transfers can keep an identity alive for more iterations;
they require exact enumeration or a preparation-time fallback.
"""
from dataclasses import dataclass
from vfsimulator.api.common.schema import is_renameable_storage
from vfsimulator.core.execution.expansion import _resolve_iters, _resolve_unroll

MAX_ABSTRACT_EVENTS = 200_000
REPRESENTATIVE_GROUPS = 6


class UnsupportedStream(ValueError):
    """A preparation-time shape refusal; the caller may use eager preparation."""


@dataclass(frozen=True)
class LoopClasses:
    count: int
    unroll: int

    @property
    def groups(self):
        return self.count // self.unroll

    def coordinate(self, iteration):
        group, lane = divmod(iteration, self.unroll)
        if self.groups <= REPRESENTATIVE_GROUPS:
            representative = group
        elif group < 2:
            representative = group
        elif group >= self.groups - 2:
            representative = REPRESENTATIVE_GROUPS - (self.groups - group)
        else:
            representative = 2 if group == 2 else 3
        return representative * self.unroll + lane


class LifetimePlan:
    """One flags lookup per emitted event, keyed by static pc and loop class."""

    def __init__(self, layout, values):
        self.loops = {}
        nodes = list(layout.nodes)
        for begin, end in layout.begin_to_end.items():
            node = dict(nodes[begin])
            count = _resolve_iters(node['iters'], layout.params)
            unroll = _resolve_unroll(node['unroll'], layout.params)
            if layout._first_membar_in_loop_body(begin) is not None:
                unroll = 1
            if count % unroll:
                raise UnsupportedStream('count-not-divisible-by-unroll')
            if count // unroll > REPRESENTATIVE_GROUPS and not self._supported_back_edges(
                layout.nodes, begin, end, values
            ):
                raise UnsupportedStream(f'carried-interior-abstraction:{node["name"]}:alias-back-edge')
            self.loops[node['name']] = LoopClasses(count, unroll)
            node['iters'] = min(count // unroll, REPRESENTATIVE_GROUPS) * unroll
            node['unroll'] = unroll
            nodes[begin] = node
        abstract = layout.fork(nodes=nodes)
        events = []
        for event in abstract.iter_events():
            events.append(event)
            if len(events) > MAX_ABSTRACT_EVENTS:
                raise UnsupportedStream('abstract-event-cap')
        abstract._annotate_structured_value_lifetimes(events)
        self.flags = {
            self.key(event, abstract=True): (
                tuple(event.get('src_value_instance_release', ())),
                tuple(event.get('dst_value_instance_keep', ())),
            ) for event in events
        }
        self.abstract_event_count = len(events)

    @staticmethod
    def _supported_back_edges(nodes, begin, end, values):
        carried = nodes[begin].get('carried_values', ())
        if not carried:
            return True
        changing = {item['entry_value_id'] for item in carried if item['entry_value_id'] is not None}
        direct_definitions = set()
        depth = 0
        for node in nodes[begin + 1:end]:
            if node['type'] == 'inst':
                changing.update(node['dst'])
                if depth == 0:
                    direct_definitions.update(node['dst'])
            elif node['type'] == 'loop_begin':
                changing.update(item['exit_value_id'] for item in node.get('carried_values', ()))
                depth += 1
            elif node['type'] == 'loop_end':
                depth -= 1
        # Direct outputs create fresh identities each iteration. A back edge
        # outside these definitions, entries and nested exits is invariant.
        changing.difference_update(direct_definitions)
        for item in carried:
            entry, back = item['entry_value_id'], item['back_edge_value_id']
            if entry is None or not is_renameable_storage(values[entry].storage) or back == entry:
                continue
            if back in changing:
                return False
        return True

    def key(self, event, *, abstract=False):
        return (event['pc'], tuple(
            (frame['loop_id'], frame['iteration'] if abstract else
             self.loops[frame['loop_id']].coordinate(frame['iteration']))
            for frame in event.get('iteration_path', ())
        ))

    def event_flags(self, event):
        try:
            return self.flags[self.key(event)]
        except KeyError as error:
            raise RuntimeError(f"scoring stream lifetime coverage missing at pc={event['pc']}") from error
