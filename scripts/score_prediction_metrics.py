#!/usr/bin/env python3
"""Apply the review objective metrics to a saved evaluation predictions file."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from score_review_metrics import score_output, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", required=True)
    args = ap.parse_args()
    rows = []
    with open(args.predictions, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            metrics = score_output(row["output"], row["reference"], row["conditions"])
            rows.append({"id": row["id"], "system": row["system"], "rare": row["rare"],
                         "surface": row["conditions"]["surface"],
                         "lighting": row["conditions"]["lighting"],
                         "vehicles": row["conditions"]["vehicles"],
                         "primary_cause": row["conditions"]["primary_cause"], **metrics})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "system", "rare", "surface", "lighting", "vehicles", "primary_cause",
              "condition_adherence", "internal_consistency", "required_field_coverage",
              "vehicle_sentence_coverage", "complete_required_record", "field_exact_accuracy",
              "field_micro_f1", "vehicle_count_consistent", "event_fields_parseable",
              "text_complete", "malformed_nan", "missing_required_fields",
              "internal_failure_reasons"]
    fields += [f"field_match_{f}" for f in ("weather", "road_layout", "traffic_control",
                                              "work_zone", "secondary_cause", "heading_relation",
                                              "maneuvers")]
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r.get(k, "") for k in fields if k in r},
                        **{f"field_match_{k}": r["field_matches"][k]
                           for k in ("weather", "road_layout", "traffic_control", "work_zone",
                                     "secondary_cause", "heading_relation", "maneuvers")}})

    groups = defaultdict(list)
    for r in rows:
        # Report both the complete split and the rare-condition subset.  Keep
        # non-rare rows separately as a diagnostic, rather than labelling them
        # "all" (which previously made the summary n look like 992 instead of
        # the 1,199 records in the test split).
        groups[(r["system"], "all")].append(r)
        if r["rare"]:
            groups[(r["system"], "rare")].append(r)
        else:
            groups[(r["system"], "nonrare")].append(r)
    summary = {f"{system}/{subset}": summarize(group)
               for (system, subset), group in sorted(groups.items())}
    result = {"split": args.split, "prediction_file": args.predictions,
              "records": len({r["id"] for r in rows}), "outputs": len(rows),
              "systems": summary}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
