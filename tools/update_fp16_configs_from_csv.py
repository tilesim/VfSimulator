#!/usr/bin/env python3
"""Write fp16 config sections into configs/*.json from measured CSVs with fallback marks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


OPS = [
    "VADDS",
    "VMULS",
    "VADD",
    "VEXP",
    "VCMAX",
    "VCMIN",
    "VCADD",
    "VDIV",
    "VABS",
    "VSUB",
    "VMUL",
    "VMAXS",
    "VMINS",
    "VMAX",
    "VMIN",
]


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--isa-csv", required=True)
    ap.add_argument("--fwd-csv", required=True)
    ap.add_argument("--ii-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    isa_json_path = root / "configs" / "isa.json"
    fwd_json_path = root / "configs" / "forwarding.json"
    ii_json_path = root / "configs" / "InitiationInterval.json"

    isa_db = json.loads(isa_json_path.read_text(encoding="utf-8"))
    fwd_db = json.loads(fwd_json_path.read_text(encoding="utf-8"))
    ii_db = json.loads(ii_json_path.read_text(encoding="utf-8"))

    isa_rows = load_csv(Path(args.isa_csv))
    fwd_rows = load_csv(Path(args.fwd_csv))
    ii_rows = load_csv(Path(args.ii_csv))

    isa_map = {r["isa_op"].upper(): r for r in isa_rows if r.get("isa_op")}
    fwd_map = {(r["producer"].upper(), r["consumer"].upper()): int(r["measured"]) for r in fwd_rows if r.get("producer") and r.get("consumer")}
    ii_map = {(r["prev"].upper(), r["cur"].upper()): int(r["measured"]) for r in ii_rows if r.get("prev") and r.get("cur")}

    fallback_rows: list[dict[str, str]] = []

    # Preserve existing v2 form metadata and sparse timing rules on missing samples.
    for op in OPS:
        form = isa_db["instructions"][op]["forms"]["fp16"]
        if op in isa_map:
            row = isa_map[op]
            form["latency"] = int(row["latency"])
            if row.get("dispatch_exu"):
                form["dispatch_exu"] = row["dispatch_exu"]
        else:
            fallback_rows.append({"section": "isa", "key": op, "source": "existing", "reason": "missing_dump"})

    for section, table, measured in (
        ("forwarding", fwd_db["forwarding"], fwd_map),
        ("ii", ii_db["InitiationInterval"], ii_map),
    ):
        for prev in OPS:
            for cur in OPS:
                if (prev, cur) in measured:
                    table.setdefault(f"{prev}.fp16", {})[f"{cur}.fp16"] = measured[prev, cur]
                else:
                    fallback_rows.append({"section": section, "key": f"{prev}->{cur}",
                                          "source": "existing", "reason": "missing_dump"})

    isa_json_path.write_text(json.dumps(isa_db, indent=2) + "\n", encoding="utf-8")
    fwd_json_path.write_text(json.dumps(fwd_db, indent=2) + "\n", encoding="utf-8")
    ii_json_path.write_text(json.dumps(ii_db, indent=2) + "\n", encoding="utf-8")

    fb_path = out_dir / "fp16_fallbacks.csv"
    with fb_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["section", "key", "source", "reason"])
        w.writeheader()
        w.writerows(fallback_rows)

    summary = {
        "isa_measured": len(isa_map),
        "isa_expected": len(OPS),
        "forwarding_measured": len(fwd_map),
        "forwarding_expected": len(OPS) * len(OPS),
        "ii_measured": len(ii_map),
        "ii_expected": len(OPS) * len(OPS),
        "fallback_count": len(fallback_rows),
        "fallback_csv": str(fb_path),
    }
    (out_dir / "fp16_coverage_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

