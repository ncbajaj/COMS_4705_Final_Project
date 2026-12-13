#!/usr/bin/env python3
"""Create real-only and real+synthetic train/dev directories.

Only the original train and dev files are read.  The locked test split is not
opened, copied, or modified by this script.
"""

import argparse
import json
from pathlib import Path


FIELDS = ("surface", "lighting", "vehicles", "primary_cause")


def load(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="processed data directory")
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = Path(args.data)
    train, dev = load(base / "train.jsonl"), load(base / "dev.jsonl")
    synthetic = load(args.synthetic)
    for row in synthetic:
        if row.get("source") != "synthetic" or not row.get("accepted", True):
            raise ValueError("synthetic file contains a non-accepted record")
        row["id"] = f"synthetic-{row['source_id']}-{row['variant']}"
        row["original_split"] = "synthetic"
        row["split"] = "train"
        row["vehicle_count_original"] = 3 if row["vehicles"] == "3+" else int(row["vehicles"])
        row["collision_type_label"] = None
        row.pop("accepted", None); row.pop("validation", None)
    for row in synthetic:
        missing = [f for f in FIELDS + ("target",) if f not in row]
        if missing:
            raise ValueError(f"missing fields in synthetic record {row.get('id')}: {missing}")
    out = Path(args.out)
    for name, rows in (("real-only", train), ("real-plus-synthetic", train + synthetic)):
        dest = out / name
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "train.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        (dest / "dev.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dev), encoding="utf-8")
        (dest / "MANIFEST.json").write_text(json.dumps({
            "train_records": len(rows), "dev_records": len(dev),
            "synthetic_records": len(synthetic) if name == "real-plus-synthetic" else 0,
            "source_train": str(base / "train.jsonl"),
            "source_dev": str(base / "dev.jsonl"),
            "test_used": False,
        }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"real_train": len(train), "synthetic": len(synthetic),
                      "dev": len(dev), "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
