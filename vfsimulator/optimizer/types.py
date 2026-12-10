from dataclasses import dataclass

from vfsimulator.api.tilesim.program import VfSimProgram


@dataclass(frozen=True)
class SearchOptions:
    unroll: bool = False
    allow_reorder: bool = False

    def __post_init__(self):
        if type(self.unroll) is not bool or type(self.allow_reorder) is not bool:
            raise TypeError("search options must be booleans")


@dataclass(frozen=True)
class LoopPlan:
    path: tuple[int, ...]
    factor: int
    # (original body index, copy index) in delivered program order.
    order: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class OptimizationPlan:
    loops: tuple[LoopPlan, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    best_program: VfSimProgram
    baseline_cycles: int
    best_cycles: int
    plan: OptimizationPlan
    prediction: dict
