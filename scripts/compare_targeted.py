#!/usr/bin/env python3
"""Compare a baseline and targeted-model evaluation on the same split.

The input files are ``predictions.jsonl`` produced by ``rarecrash.evaluate``.
The report always includes all records and the pre-declared multi-vehicle
slice (``vehicles == 3+``); the test split is never opened by this script.
"""

import argparse
import json
from pathlib import Path


def load(path):
    rows = [json.loads(line) for line in Path(path).open(encoding="utf-8")]
    return [r for r in rows if r.get("system") == "model"]


def stats(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    fields = ("surface", "lighting", "vehicles", "primary_cause")
    return {
        "n": n,
        "all_fields_adherence": sum(r["all_fields_correct"] for r in rows) / n,
        "field_adherence": {f: sum(r["fields_correct"][f] for r in rows) / n for f in fields},
        "mean_rouge_l_f1": sum(r["rouge_l"] for r in rows) / n,
        "mean_output_tokens": sum(len((r.get("output") or "").split()) for r in rows) / n,
        "output_coverage": sum(r.get("has_output", False) for r in rows) / n,
    }


def fmt(x):
    return f"{100*x:.1f}%" if isinstance(x, float) else str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--targeted", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    systems = {"baseline": load(args.baseline), "targeted_lora": load(args.targeted)}
    report = {name: {"all": stats(rows), "multi_vehicle": stats(
        [r for r in rows if r["conditions"]["vehicles"] == "3+"])}
              for name, rows in systems.items()}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Baseline vs targeted LoRA", "",
             "Metrics are computed on the same held-out split. The targeted slice is "
             "the pre-declared `vehicles == 3+` subset.", ""]
    for subset in ("all", "multi_vehicle"):
        lines += [f"## {subset.replace('_', ' ').title()}", "",
                  "| system | n | all fields | surface | lighting | vehicles | cause | ROUGE-L |", 
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, result in report.items():
            s = result[subset]
            f = s.get("field_adherence", {})
            lines.append("| %s | %d | %s | %s | %s | %s | %s | %.3f |" % (
                name, s.get("n", 0), fmt(s.get("all_fields_adherence", 0)),
                fmt(f.get("surface", 0)), fmt(f.get("lighting", 0)),
                fmt(f.get("vehicles", 0)), fmt(f.get("primary_cause", 0)),
                s.get("mean_rouge_l_f1", 0)))
        lines.append("")
    Path(str(args.out).replace(".json", ".md")).write_text("\n".join(lines) + "\n",
                                                               encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
