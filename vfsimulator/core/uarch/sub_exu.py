"""Receive timing for one resource inside a physical EXU."""
from dataclasses import dataclass, field


@dataclass(slots=True)
class SubEXU:
    ready_cycle: int = -10**9

    conditional: list[tuple[int, dict[str, int]]] = field(default_factory=list)

    def start(self, cycle: int, interval: int, overrides=None) -> None:
        deadline = cycle + interval
        # A shorter calibrated interval replaces this producer's reservation
        # only. Older producers may still constrain that same consumer.
        if overrides and any(gap < interval for gap in overrides.values()):
            self.conditional = [(end, exceptions) for end, exceptions in self.conditional
                                if end > cycle]
            self.conditional.append((deadline, overrides))
        else:
            self.ready_cycle = max(self.ready_cycle, deadline)

    def ready_for(self, target: str) -> int:
        ready = self.ready_cycle
        for deadline, exceptions in self.conditional:
            if target not in exceptions:
                ready = max(ready, deadline)
        return ready
