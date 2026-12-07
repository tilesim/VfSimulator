"""Static release/keep flags from representative loop iteration classes.

A Canonical loop can bind a source in its own or the preceding iteration.
Two entry, two interior and two exit groups cover both cases. Short loops
are represented exactly; long loops never expand their full trip count here.
"""
from dataclasses import dataclass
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

    def __init__(self, layout):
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
