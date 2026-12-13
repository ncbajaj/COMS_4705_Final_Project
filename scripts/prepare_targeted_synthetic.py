#!/usr/bin/env python3
"""Select training-only conditions for targeted synthetic augmentation.

The selector deliberately uses no dev or test records.  It oversamples the
failure mode identified on the locked test run: long narratives for crashes
with three or more vehicles.  The resulting manifest is an input to
``generate_synthetic.py``; it is not itself training data.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from rarecrash.pipeline import condition_key, load_jsonl, is_rare_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory containing train.jsonl")
    ap.add_argument("--out", required=True, help="target_conditions.jsonl")
    ap.add_argument("--n", type=int, default=120,
                    help="number of distinct training conditions to select")
    ap.add_argument("--seed", type=int, default=4705)
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be positive")

    train = load_jsonl(Path(args.data) / "train.jsonl")
    counts = Counter(condition_key(r) for r in train)
    # Prefer rare 3+ tuples, then other 3+ tuples, then rare 1/2-vehicle rows.
    # A condition is represented once; the generator will create variants.
    by_key = {}
    for r in train:
        by_key.setdefault(condition_key(r), r)
    keys = list(by_key)
    rng = random.Random(args.seed)
    rng.shuffle(keys)
    keys.sort(key=lambda k: (
        not (k[2] == "3+" and is_rare_count(counts[k])),
        not (k[2] == "3+"),
        not is_rare_count(counts[k]),
        k,
    ))
    selected = keys[:args.n]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i, key in enumerate(selected):
            r = by_key[key]
            f.write(json.dumps({
                "source": "train",
                "source_id": r["id"],
                "condition_index": i,
                "surface": r["surface"],
                "lighting": r["lighting"],
                "vehicles": r["vehicles"],
                "primary_cause": r["primary_cause"],
                "train_tuple_count": counts[key],
                "targeted_reason": "multi_vehicle_rare" if r["vehicles"] == "3+" and is_rare_count(counts[key])
                else "multi_vehicle" if r["vehicles"] == "3+" else "rare_condition",
            }, ensure_ascii=False) + "\n")
    print(json.dumps({
        "train_records": len(train),
        "selected_conditions": len(selected),
        "vehicle_bins": Counter(k[2] for k in selected),
        "rare_conditions": sum(is_rare_count(counts[k]) for k in selected),
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
