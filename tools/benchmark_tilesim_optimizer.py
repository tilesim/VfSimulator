"""Compare optimizer modes on the repository's top-level CCE fixtures."""
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from vfsimulator import (CoreVfCostModel, VfSimInst, VfSimLoop, VfSimMembar,
                         VfSimProgram, VfSimValue, predict_from_program)
from vfsimulator.api.cce.adapter import parse_cce_canonical_vf_info
from vfsimulator.api.cce.ir import AdapterInstruction, AdapterLoop, AdapterMembar
from vfsimulator.api.cce.parser import _parse_cce_adapter_program
from vfsimulator.optimizer import SearchOptions, optimize_from_program
from vfsimulator import program_to_canonical
from vfsimulator.optimizer.unroll import expand, factors


def convert(path):
    source = _parse_cce_adapter_program(path)
    def node(n):
        if isinstance(n, AdapterInstruction):
            return VfSimInst(n.name, n.src, n.dst, n.form, n.attributes, n.memory_accesses)
        if isinstance(n, AdapterLoop) and n.induction_start == 0 and n.induction_step == 1:
            return VfSimLoop(n.count, [node(c) for c in n.body], n.induction_variable, n.unroll)
        if isinstance(n, AdapterMembar):
            return VfSimMembar(n.type)
        raise ValueError(f"unsupported adapter node: {type(n).__name__}")
    values = {k: VfSimValue(k, v.storage, v.dtype, v.shape,
                            'ub.' + k if v.storage == 'UB' else None)
              for k, v in source.values.items()}
    return VfSimProgram([node(n) for n in source.context], source.default_dtype,
                        params=source.params, uarch=source.uarch, values=values)


def run(path):
    row = {"case": path.stem}
    try:
        p = convert(path)
        direct = CoreVfCostModel(out_dir=None, fallback_dtype=p.dtype)
        row["cce"] = direct.run_vf_info(parse_cce_canonical_vf_info(path))["vf_end_cycle"]
        row["baseline"] = predict_from_program(p, out_dir=None)["cycles"]
        if row["baseline"] != row["cce"]:
            raise ValueError("CCE and TileSim baseline cycles differ")
        vf = program_to_canonical(p)
        exact = []
        for j, loop in enumerate(p.body):
            if not isinstance(loop, VfSimLoop):
                continue
            canon = vf.context[j]
            for factor in factors(loop, canon.body):
                clone, values, ids = expand(loop, canon, vf, p.values, factor)
                body = list(p.body)
                body[j] = replace(clone, body=[clone.body[i] for i in
                                  sorted(range(len(ids)), key=ids.__getitem__)])
                exact.append((factor, replace(p, body=body, values=values)))
        for label, options in (("unroll", SearchOptions(True, False)),
                               ("reorder", SearchOptions(False, True)),
                               ("joint", SearchOptions(True, True))):
            observed, interleaved = [], {}
            def scored(candidate, **kwargs):
                result = predict_from_program(candidate, **kwargs)
                observed.append(result["cycles"])
                for f, expected in exact:
                    if candidate == expected:
                        interleaved[f] = result["cycles"]
                return result
            with patch("vfsimulator.optimizer.search.predict_from_program", side_effect=scored):
                r = optimize_from_program(p, options=options)
            if r.best_cycles != predict_from_program(r.best_program, out_dir=None)["cycles"]:
                raise ValueError("winner did not replay")
            row[label] = r.best_cycles
            row[label + "_pre_gate"] = min(observed)
            row[label + "_aabbcc"] = interleaved
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


if __name__ == "__main__":
    rows = [run(p) for p in sorted(Path("VFtest/cce").glob("*.cce"))]
    output = Path("regression_suite/reports/tilesim_optimizer_top_level_cce.json")
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row)
