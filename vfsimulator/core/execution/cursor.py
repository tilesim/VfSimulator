"""On-demand lowering over one prepared static layout."""
from vfsimulator.core.execution.instruction import DynamicInstruction


class CanonicalCursor:
    def __init__(self, layout, lifetimes, event_count):
        self.layout = layout
        self.events = iter(layout.iter_events())
        self.lifetimes = lifetimes
        self.event_count = event_count
        self.hidden_loops = {node['name'] for node in layout.nodes if node.get('block_repeat')}
        self.fetched = 0

    def __iter__(self):
        return self

    def __next__(self):
        event = next(self.events, None)
        if event is None:
            if self.fetched != self.event_count:
                raise RuntimeError('scoring stream ended before its static event total')
            raise StopIteration
        release, keep = self.lifetimes.event_flags(event)
        event['src_value_instance_release'] = release
        event['dst_value_instance_keep'] = keep
        self.fetched += 1
        return DynamicInstruction.from_expanded(event, self.hidden_loops)
