#!/usr/bin/env python3
"""Score objective metrics for the 80-item final human-review sample.

The review sheets stay unchanged because their judgment columns are human
annotations. This script writes a separate long-format table with automatic
metrics for the unblinded model and retrieval outputs.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from rarecrash.events import parse_events, SIGNATURE_FIELDS
from rarecrash.pipeline import parse_conditions


REFERENCE_FIELDS = tuple(SIGNATURE_FIELDS)
REQUIRED_FIELDS = (
    "weather", "road_layout", "traffic_control", "work_zone",
    "secondary_cause", "stated_vehicle_count",
)


def norm(value):
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value.strip().casefold())
    if isinstance(value, tuple):
        return tuple(norm(x) for x in value)
    return value


def complete_text(text):
    stripped = text.rstrip()
    return bool(stripped and stripped[-1] in ".!?" and text.count("(") == text.count(")"))


def vehicle_sentence_coverage(events):
    stated = events["stated_vehicle_count"]
    if stated is None:
        return 0.0
    if stated >= 5:
        return 1.0 if not events["vehicles"] else 0.0
    return min(len(events["vehicles"]) / stated, 1.0) if stated else 0.0


def score_output(output, reference, conditions):
    if not output:
        empty_matches = {f: False for f in REFERENCE_FIELDS}
        return {
            "condition_adherence": False,
            "internal_consistency": False,
            "required_field_coverage": 0.0,
            "vehicle_sentence_coverage": 0.0,
            "complete_required_record": False,
            "field_exact_accuracy": 0.0,
            "field_micro_f1": 0.0,
            "vehicle_count_consistent": False,
            "event_fields_parseable": False,
            "text_complete": False,
            "malformed_nan": False,
            "missing_required_fields": ";".join(REQUIRED_FIELDS),
            "internal_failure_reasons": "missing_output",
            "field_matches": empty_matches,
            "parsed_output": {k: None for k in REFERENCE_FIELDS},
            "parsed_reference": {k: None for k in REFERENCE_FIELDS},
        }
    events = parse_events(output)
    ref_events = parse_events(reference)
    parsed_conditions = parse_conditions(output)
    condition_adherence = all(parsed_conditions.get(k) == conditions[k]
                              for k in conditions)
    present = {f: events.get(f) is not None for f in REQUIRED_FIELDS}
    required_coverage = sum(present.values()) / len(REQUIRED_FIELDS)
    vehicle_coverage = vehicle_sentence_coverage(events)
    no_placeholder = not bool(re.search(r"\bnan\b", output, re.I))
    internal_consistency = all((
        events["parsed"],
        events["vehicle_count_consistent"] is True,
        complete_text(output),
        no_placeholder,
    ))

    field_matches = {}
    tp = fp = fn = 0
    for field in REFERENCE_FIELDS:
        pred = norm(events.get(field))
        gold = norm(ref_events.get(field))
        match = pred is not None and pred == gold
        field_matches[field] = match
        if match:
            tp += 1
        else:
            if pred is not None:
                fp += 1
            if gold is not None:
                fn += 1
    field_accuracy = sum(field_matches.values()) / len(REFERENCE_FIELDS)
    field_f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
    internal_failures = []
    if not events["parsed"]:
        internal_failures.append("event_parse")
    if events["vehicle_count_consistent"] is not True:
        internal_failures.append("vehicle_count")
    if not complete_text(output):
        internal_failures.append("truncation_or_unbalanced_parentheses")
    if not no_placeholder:
        internal_failures.append("nan_placeholder")
    return {
        "condition_adherence": condition_adherence,
        "internal_consistency": internal_consistency,
        "required_field_coverage": required_coverage,
        "vehicle_sentence_coverage": vehicle_coverage,
        "complete_required_record": required_coverage == 1.0 and vehicle_coverage == 1.0,
        "field_exact_accuracy": field_accuracy,
        "field_micro_f1": field_f1,
        "vehicle_count_consistent": events["vehicle_count_consistent"],
        "event_fields_parseable": events["parsed"],
        "text_complete": complete_text(output),
        "malformed_nan": not no_placeholder,
        "missing_required_fields": ";".join(f for f, ok in present.items() if not ok),
        "internal_failure_reasons": ";".join(internal_failures),
        "field_matches": field_matches,
        "parsed_output": {k: events.get(k) for k in REFERENCE_FIELDS},
        "parsed_reference": {k: ref_events.get(k) for k in REFERENCE_FIELDS},
    }


def mean(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return sum(vals) / len(vals) if vals else None


def summarize(rows):
    out = {"n": len(rows)}
    for key in (
        "condition_adherence", "internal_consistency", "complete_required_record",
        "vehicle_count_consistent", "event_fields_parseable", "text_complete",
    ):
        out[key] = sum(bool(r[key]) for r in rows) / len(rows) if rows else None
    for key in (
        "required_field_coverage", "vehicle_sentence_coverage",
        "field_exact_accuracy", "field_micro_f1",
    ):
        out[key] = mean(rows, key)
    out["malformed_nan_rate"] = mean(rows, "malformed_nan")
    out["field_accuracy"] = {
        f: (sum(float(r["field_matches"][f]) for r in rows) / len(rows)) if rows else None
        for f in REFERENCE_FIELDS
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-dir", default="runs/review-final")
    ap.add_argument("--predictions", default="runs/gpu/eval/uniform-s4705-sample-s1/predictions.jsonl")
    ap.add_argument("--out-dir", default="runs/review-final")
    ap.add_argument("--key", default="/tmp/rarecrash-review-key/key.csv")
    args = ap.parse_args()
    root, out_dir = Path(args.review_dir), Path(args.out_dir)

    key = {r["item"]: r for r in csv.DictReader(open(args.key, newline="", encoding="utf-8"))}
    predictions = {}
    with open(args.predictions, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            predictions[(row["id"], row["system"])] = row

    rows = []
    for sheet_name in ("sheet_ziqi.csv", "sheet_neil.csv"):
        with (root / sheet_name).open(newline="", encoding="utf-8") as f:
            sheet_rows = list(csv.DictReader(f))
        for sheet_row in sheet_rows:
            item = sheet_row["item"]
            item_key = key[item]
            conditions = {k: sheet_row[k] for k in ("surface", "lighting", "vehicles", "primary_cause")}
            for side in ("A", "B"):
                system = item_key[side]
                prediction = predictions[(item_key["id"], system)]
                assert prediction["output"] == sheet_row[f"output_{side}"], (item, side)
                metrics = score_output(sheet_row[f"output_{side}"], prediction["reference"], conditions)
                rows.append({"item": int(item), "id": item_key["id"], "system": system,
                             "side": side, "sheet": sheet_name, **metrics})

    rows.sort(key=lambda r: (r["item"], r["system"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    flat_fields = ["item", "id", "system", "side", "sheet", "condition_adherence",
                   "internal_consistency", "required_field_coverage", "vehicle_sentence_coverage",
                   "complete_required_record", "field_exact_accuracy", "field_micro_f1",
                   "vehicle_count_consistent", "event_fields_parseable", "text_complete", "malformed_nan",
                   "missing_required_fields", "internal_failure_reasons"]
    flat_fields += [f"field_match_{f}" for f in REFERENCE_FIELDS]
    with (out_dir / "automatic_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=flat_fields)
        writer.writeheader()
        writer.writerows({**{k: r[k] for k in flat_fields if k in r},
                          **{f"field_match_{f}": r["field_matches"][f] for f in REFERENCE_FIELDS}}
                         for r in rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["system"]].append(row)
    summary = {system: summarize(group) for system, group in sorted(grouped.items())}
    result = {
        "items": 80,
        "outputs": len(rows),
        "reference": "reference narrative field agreement; not absolute truth",
        "required_fields": REQUIRED_FIELDS,
        "reference_fields": REFERENCE_FIELDS,
        "systems": summary,
    }
    (out_dir / "automatic_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
