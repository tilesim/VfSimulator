#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import copy
import datetime as dt
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def _dump_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _apply_case_transform(trace_obj: Dict[str, Any], case: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(trace_obj)

    param_overrides = case.get("params", {}) or {}
    if param_overrides:
        out.setdefault("params", {})
        for k, v in param_overrides.items():
            out["params"][k] = v

    if case.get("transform"):
        raise ValueError(
            "Canonical regression cases must use a dedicated fixture instead "
            "of a runtime semantic transform"
        )
    return out


def _run_cmd(cmd: List[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{text}")
    return text


def _parse_vf_end(stdout_text: str) -> int:
    m = re.search(r"VF end cycle \(with drain\)\s*=\s*(\d+)", stdout_text)
    if not m:
        raise RuntimeError("Cannot parse 'VF end cycle (with drain)' from main.py output")
    return int(m.group(1))


def _run_main_on_trace(
    trace_obj: Dict[str, Any],
    run_dir: Path,
    ooo_model: str,
    run_theoretical: bool,
    extra_main_args: List[str] | None = None,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "canonical_input.json"
    payload = copy.deepcopy(trace_obj)
    payload.setdefault("uarch", {})["canonical_dynamic_instruction_limit"] = 0
    _dump_json(trace_path, payload)

    cmd = [
        sys.executable,
        str(ROOT / "main.py"),
        "--trace",
        str(trace_path),
        "--out_dir",
        str(run_dir / "model"),
    ]
    # `ooo_model` is kept in old manifests for history, but current main.py
    # has a single queue_level4 mainline and no longer exposes --ooo-model.
    if extra_main_args:
        cmd.extend(extra_main_args)
    stdout = _run_cmd(cmd, ROOT)
    metrics = {
        "vf_end": _parse_vf_end(stdout),
    }

    if run_theoretical:
        cmd_theo = cmd + ["--theoretical-limit-vloop-only"]
        stdout_theo = _run_cmd(cmd_theo, ROOT)
        metrics["vf_end_theoretical"] = _parse_vf_end(stdout_theo)

    return metrics


def _run_optimizer_case(case: Dict[str, Any], run_dir: Path, ooo_model: str) -> Dict[str, Any]:
    trace_path = ROOT / case["trace"]
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace not found: {trace_path}")

    trip_count = int(case["trip_count"])
    if not case.get("optimizer"):
        raise ValueError("Optimizer regression requires an explicit external optimizer path")
    optimizer_py = ROOT / case["optimizer"]
    if not optimizer_py.exists():
        raise FileNotFoundError(f"Optimizer not found: {optimizer_py}")

    baseline_dir = run_dir / "baseline"
    baseline_trace = _apply_case_transform(_load_json(trace_path), case)
    baseline_trace.setdefault("params", {})
    baseline_trace["params"]["I"] = trip_count
    baseline_metrics = _run_main_on_trace(
        trace_obj=baseline_trace,
        run_dir=baseline_dir,
        ooo_model=ooo_model,
        run_theoretical=bool(case.get("run_theoretical", False)),
    )

    opt_out = run_dir / "optimized.json"
    opt_meta = run_dir / "optimized_meta.json"

    opt_args = [
        sys.executable,
        str(optimizer_py),
        str(trace_path),
        "--trip-count",
        str(trip_count),
        "--output",
        str(opt_out),
        "--meta-out",
        str(opt_meta),
        "--ooo-model",
        ooo_model,
    ]

    optimizer_args = case.get("optimizer_args", {}) or {}
    for k, v in optimizer_args.items():
        flag = f"--{k.replace('_', '-')}"
        opt_args += [flag, str(v)]

    _run_cmd(opt_args, ROOT)
    opt_trace = _load_json(opt_out)
    opt_metrics = _run_main_on_trace(
        trace_obj=opt_trace,
        run_dir=run_dir / "optimized",
        ooo_model=ooo_model,
        run_theoretical=False,
    )

    out: Dict[str, Any] = {}
    out["baseline_vf_end"] = int(baseline_metrics["vf_end"])
    out["optimized_vf_end"] = int(opt_metrics["vf_end"])
    out["improvement"] = int(out["baseline_vf_end"] - out["optimized_vf_end"])
    out["improvement_pct"] = (
        (100.0 * out["improvement"] / out["baseline_vf_end"]) if out["baseline_vf_end"] else 0.0
    )

    if opt_meta.exists():
        meta = _load_json(opt_meta)
        if "cycles" in meta:
            out["optimizer_meta_cycles"] = int(meta["cycles"])
        if "best_cuts" in meta:
            out["optimizer_best_cuts"] = meta["best_cuts"]

    return out


def _case_primary_metric(case: Dict[str, Any]) -> str:
    pm = case.get("primary_metric")
    if pm:
        return pm
    return "optimized_vf_end" if case.get("kind") == "optimize" else "vf_end"


def _resolve_case_tolerance(case: Dict[str, Any], defaults: Dict[str, Any]) -> Tuple[int, float]:
    abs_tol = int(case.get("abs_tol", defaults.get("abs_tol", 0)))
    rel_tol = float(case.get("rel_tol", defaults.get("rel_tol", 0.0)))
    return abs_tol, rel_tol


def _load_suite(path: Path, input_type: str = "all") -> Dict[str, Any]:
    suite = _load_json(path)
    groups = [_load_json(path.parent / name) for name in suite.get("include", [])] or [suite]
    selected = []
    seen = set()
    for group in groups:
        category = group.get("input_type", "canonical")
        if category not in ("cce", "json", "canonical"):
            raise ValueError(f"Unknown input type: {category}")
        for case in group["cases"]:
            cid = case["id"]
            if cid in seen:
                raise ValueError(f"Duplicate regression case: {cid}")
            seen.add(cid)
            if input_type in ("all", category):
                selected.append({**case, "input_type": category})
    if not selected:
        raise ValueError(f"No cases for input type {input_type}")
    return {**suite, "cases": selected}


def _predict_case(case, run_dir, theoretical, extra_args, logs):
    from api.input_api import InputAPI
    from api.json.adapter import CanonicalJsonVfInfoAdapter
    from api.json.serialization import canonical_vf_info_to_dict
    from core.simulator import CoreVfCostModel

    path = ROOT / case["trace"]
    category = case.get("input_type", "canonical")
    if category == "cce":
        vf = InputAPI.load_cce(path, kernel_name=case.get("kernel"))
    elif category == "json":
        vf = InputAPI.load_json(path)
    else:
        vf = InputAPI.from_canonical(CanonicalJsonVfInfoAdapter.from_payload(
            _apply_case_transform(_load_json(path), case)))
    if category != "canonical" and (case.get("params") or case.get("transform")):
        raise ValueError(f"Only canonical fixtures accept parameter overrides: {case['id']}")
    if extra_args or logs:
        return _run_main_on_trace(canonical_vf_info_to_dict(vf), run_dir, "queue_level4",
                                  theoretical, extra_args)
    vf = replace(vf, uarch={**(vf.uarch or {}), "canonical_dynamic_instruction_limit": 0})
    metrics = {"vf_end": CoreVfCostModel(ROOT, None).predict_vf_cycles(vf)}
    if theoretical:
        model = CoreVfCostModel(ROOT, None, theoretical_limit_vloop_only=True)
        metrics["vf_end_theoretical"] = model.predict_vf_cycles(vf)
    return metrics


def _run_suite(suite: Dict[str, Any], out_root: Path, tier: str, logs: bool = False) -> Dict[str, Any]:
    defaults = suite.get("defaults", {}) or {}
    ooo_model = defaults.get("ooo_model", "queue_level4")
    run_theoretical_default = bool(defaults.get("run_theoretical", False))
    extra_main_args_default = list(defaults.get("extra_main_args", []) or [])

    cases = suite.get("cases", []) or []
    selected: List[Dict[str, Any]] = []
    for c in cases:
        case_tier = c.get("tier", "full")
        if tier == "smoke" and case_tier != "smoke":
            continue
        selected.append(c)

    if not selected:
        raise ValueError(f"No cases selected for tier {tier}")
    results: Dict[str, Any] = {"cases": {}}
    for case in selected:
        cid = case["id"]
        cdir = out_root / cid

        kind = case.get("kind", "simulate")
        if kind == "simulate":
            metrics = _predict_case(case, cdir,
                                    bool(case.get("run_theoretical", run_theoretical_default)),
                                    list(case.get("extra_main_args", extra_main_args_default) or []), logs)
            metrics["input_type"] = case.get("input_type", "canonical")
        elif kind == "optimize":
            cdir.mkdir(parents=True, exist_ok=True)
            metrics = _run_optimizer_case(case, cdir, case.get("ooo_model", ooo_model))
        else:
            raise ValueError(f"Unsupported case kind: {kind}")

        # Optional CCE ground-truth for accuracy tracking.
        cce_vf_end = case.get("cce_vf_end")
        primary_metric = _case_primary_metric(case)
        if cce_vf_end is not None and primary_metric in metrics:
            cur_val = float(metrics[primary_metric])
            cce_val = float(cce_vf_end)
            metrics["cce_vf_end"] = int(cce_vf_end)
            metrics["error_to_cce_abs"] = abs(cur_val - cce_val)
            metrics["error_to_cce_rel"] = abs(cur_val - cce_val) / max(1.0, abs(cce_val))

        results["cases"][cid] = metrics

    return results


def _compare_with_baseline(
    suite: Dict[str, Any],
    current: Dict[str, Any],
    baseline: Dict[str, Any],
) -> Dict[str, Any]:
    defaults = suite.get("defaults", {}) or {}
    cce_abs_worse_tol = float(defaults.get("cce_error_abs_worse_tol", 0.0))
    cce_rel_worse_tol = float(defaults.get("cce_error_rel_worse_tol", 0.0))
    summary: Dict[str, Any] = {"passed": True, "rows": []}
    base_cases = (baseline.get("cases") or {})
    cur_cases = (current.get("cases") or {})
    case_map = {c["id"]: c for c in (suite.get("cases") or [])}

    for cid, cur_metrics in cur_cases.items():
        case = case_map.get(cid, {})
        primary = _case_primary_metric(case)
        abs_tol, rel_tol = _resolve_case_tolerance(case, defaults)
        cur_val = cur_metrics.get(primary)
        base_val = (base_cases.get(cid) or {}).get(primary)

        row: Dict[str, Any] = {
            "id": cid,
            "metric": primary,
            "current": cur_val,
            "baseline": base_val,
            "abs_tol": abs_tol,
            "rel_tol": rel_tol,
            "status": "PASS",
        }

        if cur_val is None or base_val is None:
            row["status"] = "MISSING"
            summary["passed"] = False
        else:
            abs_diff = abs(int(cur_val) - int(base_val))
            rel_diff = (abs_diff / max(1, abs(int(base_val)))) if base_val is not None else 1.0
            row["abs_diff"] = abs_diff
            row["rel_diff"] = rel_diff
            if abs_diff > abs_tol and rel_diff > rel_tol:
                row["status"] = "FAIL"
                summary["passed"] = False

        summary["rows"].append(row)

        # Accuracy guard vs CCE ground-truth:
        # do not allow current error-to-CCE to become significantly worse than baseline error-to-CCE.
        cur_cce_abs = cur_metrics.get("error_to_cce_abs")
        cur_cce_rel = cur_metrics.get("error_to_cce_rel")
        base_case_metrics = (base_cases.get(cid) or {})
        base_cce_abs = base_case_metrics.get("error_to_cce_abs")
        base_cce_rel = base_case_metrics.get("error_to_cce_rel")
        if (
            cur_cce_abs is not None
            and cur_cce_rel is not None
            and base_cce_abs is not None
            and base_cce_rel is not None
        ):
            abs_worse = float(cur_cce_abs) - float(base_cce_abs)
            rel_worse = float(cur_cce_rel) - float(base_cce_rel)
            cce_row: Dict[str, Any] = {
                "id": cid,
                "metric": "error_to_cce",
                "current_abs": cur_cce_abs,
                "baseline_abs": base_cce_abs,
                "current_rel": cur_cce_rel,
                "baseline_rel": base_cce_rel,
                "abs_worse": abs_worse,
                "rel_worse": rel_worse,
                "abs_tol": cce_abs_worse_tol,
                "rel_tol": cce_rel_worse_tol,
                "status": "PASS",
            }
            if abs_worse > cce_abs_worse_tol and rel_worse > cce_rel_worse_tol:
                cce_row["status"] = "FAIL"
                summary["passed"] = False
            summary["rows"].append(cce_row)

    return summary


def _print_summary(summary: Dict[str, Any]) -> None:
    rows = summary.get("rows", [])
    print("")
    print("=== Regression Summary ===")
    for r in rows:
        status = r["status"]
        cid = r["id"]
        metric = r["metric"]
        if metric == "error_to_cce":
            print(
                f"[{status}] {cid:<40} error_to_cce: "
                f"cur_abs={r.get('current_abs')}, base_abs={r.get('baseline_abs')}, "
                f"cur_rel={r.get('current_rel'):.4f}, base_rel={r.get('baseline_rel'):.4f}, "
                f"abs_worse={r.get('abs_worse'):.4f}, rel_worse={r.get('rel_worse'):.4f}"
            )
            continue

        cur = r.get("current")
        base = r.get("baseline")
        if "abs_diff" in r:
            print(
                f"[{status}] {cid:<40} {metric}: cur={cur}, base={base}, "
                f"abs_diff={r['abs_diff']}, rel_diff={r['rel_diff']:.4f}"
            )
        else:
            print(f"[{status}] {cid:<40} {metric}: cur={cur}, base={base}")
    print(f"Result: {'PASS' if summary.get('passed') else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VF cost model regression suite")
    parser.add_argument(
        "--suite",
        type=str,
        default="regression_suite/cases/all_inputs.json",
        help="Path to regression suite JSON",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default="regression_suite/cases/baseline_all_inputs.json",
        help="Path to the Canonical and global membar baseline JSON",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/regression_suite/latest",
        help="Output directory for this regression run",
    )
    parser.add_argument(
        "--tier",
        type=str,
        choices=["smoke", "full"],
        default="smoke",
        help="Run smoke subset or full suite",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Overwrite baseline JSON with current run metrics",
    )
    parser.add_argument(
        "--ooo-model",
        type=str,
        default=None,
        help="Override suite default ooo_model for all simulate cases",
    )
    parser.add_argument(
        "--extra-main-args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra arguments forwarded verbatim to main.py for all simulate cases",
    )
    parser.add_argument("--input-type", choices=["all", "cce", "json", "canonical"], default="all")
    parser.add_argument("--logs", action="store_true", help="Export per-case diagnostic traces via main.py")
    args = parser.parse_args()
    if args.update_baseline and (args.tier != "full" or args.input_type != "all"):
        parser.error("--update-baseline requires --tier full --input-type all")

    suite_path = ROOT / args.suite
    baseline_path = ROOT / args.baseline
    if (args.update_baseline and baseline_path.resolve() == ROOT / "regression_suite/cases/baseline_all_inputs.json"
            and suite_path.resolve() != ROOT / "regression_suite/cases/all_inputs.json"):
        parser.error("Custom suites require their own --baseline when updating")
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = _load_suite(suite_path, args.input_type)
    suite.setdefault("defaults", {})
    if args.ooo_model:
        suite["defaults"]["ooo_model"] = str(args.ooo_model)
    if args.extra_main_args:
        suite["defaults"]["extra_main_args"] = list(args.extra_main_args)
    current = _run_suite(suite, out_dir, tier=args.tier, logs=args.logs)
    for category in ("cce", "json", "canonical"):
        rows = [r for r in current["cases"].values() if r.get("input_type") == category]
        if rows:
            errors = [r["error_to_cce_rel"] for r in rows if "error_to_cce_rel" in r]
            accuracy = f"{100*(1-sum(errors)/len(errors)):.3f}%" if errors else "n/a"
            print(f"[{category}] cases={len(rows)} CAModel={len(errors)} accuracy={accuracy}")
    current["meta"] = {
        "suite": suite.get("name", "unnamed_suite"),
        "tier": args.tier,
        "input_type": args.input_type,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }

    current_path = out_dir / "current_metrics.json"
    _dump_json(current_path, current)
    print(f"[info] wrote current metrics: {current_path}")

    if args.update_baseline:
        baseline_payload = {
            "meta": current["meta"],
            "cases": current.get("cases", {}),
        }
        _dump_json(baseline_path, baseline_payload)
        print(f"[info] baseline updated: {baseline_path}")
        print("[info] done.")
        return

    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Baseline not found: {baseline_path}. Run with --update-baseline first."
        )

    baseline = _load_json(baseline_path)
    print(f"[info] comparing against baseline: {baseline_path}")
    summary = _compare_with_baseline(suite, current, baseline)
    summary["baseline"] = {
        "path": str(baseline_path),
        "meta": baseline.get("meta", {}),
    }
    summary_path = out_dir / "compare_summary.json"
    _dump_json(summary_path, summary)
    print(f"[info] wrote summary: {summary_path}")
    _print_summary(summary)

    if not summary.get("passed", False):
        sys.exit(1)


if __name__ == "__main__":
    main()
