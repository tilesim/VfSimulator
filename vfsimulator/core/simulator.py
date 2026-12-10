"""CanonicalVfInfo is the sole simulator input; adapters live in api/."""
from dataclasses import dataclass, field
from pathlib import Path
from vfsimulator.api.common.schema import CanonicalVfInfo
from vfsimulator.core.execution.prepare import prepare_program
from vfsimulator.core.execution.engine import Engine
from vfsimulator.core.params.database import ParamDB
from vfsimulator.core.params.loader import load_parameters
from vfsimulator.core.params.types import LoadedParameters
from vfsimulator.core.params.uarch import resolve_uarch
from vfsimulator.core.execution.scoring_stream import (
    prepare_scoring_stream, run_scoring_stream, scoring_stream_enabled,
    UnsupportedStream,
)

@dataclass
class CoreVfCostModel:
    base_dir: str | Path = Path(__file__).resolve().parents[1]
    out_dir: str | Path | None = 'results/cost_model'
    fallback_dtype: str = 'fp32'
    theoretical_limit_vloop_only: bool = False
    theoretical_limit_direct_issue: bool = False
    _parameters: LoadedParameters = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        self.base_dir = Path(self.base_dir).resolve()
        self._parameters = load_parameters(self.base_dir)

    def predict_vf_cycles(self, vf_info: CanonicalVfInfo) -> int:
        return self.run_vf_info(vf_info)['vf_end_cycle']

    def run_vf_info(self, vf_info: CanonicalVfInfo) -> dict:
        """Run Canonical input already validated by the API boundary."""
        if not isinstance(vf_info, CanonicalVfInfo):
            raise TypeError('Core accepts only CanonicalVfInfo; use InputAPI to load files or JSON')
        db = ParamDB(base_dir=str(self.base_dir), parameters=self._parameters)
        uarch = resolve_uarch(db.base_uarch, vf_info.uarch,
                              theoretical_vloop_only=self.theoretical_limit_vloop_only,
                              direct_issue=self.theoretical_limit_direct_issue)
        output = Path(self.out_dir) if self.out_dir is not None else None
        if output is not None and (not output.is_absolute()):
            output = Path(self.base_dir) / output
        decline = None
        if scoring_stream_enabled() and output is None:
            try:
                plan = prepare_scoring_stream(vf_info, db, uarch)
            except UnsupportedStream as error:
                decline = str(error)
            else:
                engine = Engine(plan.program, uarch, db, fallback_dtype=self.fallback_dtype)
                engine.trace.enabled = False
                result = run_scoring_stream(plan, engine)
                result['instruction_fallback_warnings'] = db.get_warnings()
                result['linear_inst_count'] = plan.program.linear_inst_count
                result['compiler_optimization_stats'] = plan.program.compiler_optimization_stats
                return result
        program = prepare_program(vf_info, db, uarch)
        engine = Engine(program, uarch, db, fallback_dtype=self.fallback_dtype)
        engine.trace.enabled = output is not None
        result = engine.run(output).to_dict()
        result['instruction_fallback_warnings'] = db.get_warnings()
        result['linear_inst_count'] = program.linear_inst_count
        result['compiler_optimization_stats'] = program.compiler_optimization_stats
        result['scoring_mode'] = 'eager' if decline is None else f'eager-fallback:{decline}'
        result['scoring_event_count'] = -1
        return result
