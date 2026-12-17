#!/usr/bin/env python3
"""Compare baseline A, random-subset LoRA B and targeted LoRA C.

Each system is given as label=path/to/predictions.jsonl (from rarecrash.evaluate,
greedy decoding, same split). For all records and for the vehicles == 3+ slice it
reports adherence, ROUGE-L, vehicle-count consistency, and the contradiction and
malformed rates from rarecrash.contradiction, plus a paired bootstrap interval
for each system's ROUGE-L difference from the first system on the 3+ slice.
"""

import argparse
import json
from pathlib import Path
import random

from rarecrash.contradiction import check, mine_rules, rates
from rarecrash.pipeline import load_jsonl


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))
            if r.get("system") == "model"}


def summarize(rows, rules):
    flags = [check(r["output"] or "", r["conditions"], rules)[0] for r in rows]
    rate = rates(flags)
    n = len(rows)
    return {"n": n,
            "adherence": sum(r["all_fields_correct"] for r in rows) / n,
            "rouge_l": sum(r["rouge_l"] for r in rows) / n,
            "consistency": 1 - rate["count_mismatch"],
            "contradiction": rate["contradiction"],
            "malformed": rate["malformed"]}


def paired_ci(a, b, ids, resamples=2000, seed=4705):
    rng = random.Random(seed)
    diffs = [b[i]["rouge_l"] - a[i]["rouge_l"] for i in ids]
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs)
                   for _ in range(resamples))
    return sum(diffs) / len(diffs), means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="output .md path; a .json is written next to it")
    ap.add_argument("systems", nargs="+", help="label=predictions.jsonl; the first is the reference")
    args = ap.parse_args()

    rules, _ = mine_rules([r["target"] for r in load_jsonl(Path(args.data) / "train.jsonl")])
    systems = [(s.split("=", 1)[0], load(s.split("=", 1)[1])) for s in args.systems]
    ids = sorted(systems[0][1])
    for label, preds in systems:
        if sorted(preds) != ids:
            raise ValueError(f"{label} has different records from {systems[0][0]}")
    multi = [i for i in ids if systems[0][1][i]["conditions"]["vehicles"] == "3+"]

    report = {}
    lines = ["# LoRA controls: A (baseline) vs B (random subset) vs C (3+ vehicles)", ""]
    for subset, subset_ids in (("all", ids), ("3+ vehicles", multi)):
        lines += [f"## {subset}", "",
                  "| system | n | adherence | ROUGE-L | consistency | contradiction | malformed |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for label, preds in systems:
            s = summarize([preds[i] for i in subset_ids], rules)
            report.setdefault(label, {})[subset] = s
            lines.append(f"| {label} | {s['n']} | {s['adherence']:.3f} | {s['rouge_l']:.4f} | "
                         f"{s['consistency']:.3f} | {100*s['contradiction']:.1f}% | "
                         f"{100*s['malformed']:.1f}% |")
        lines.append("")
    ref_label, ref = systems[0]
    lines += ["## ROUGE-L difference from " + ref_label + " on 3+ vehicles "
              "(paired bootstrap, 95%)", ""]
    for label, preds in systems[1:]:
        mean, lo, hi = paired_ci(ref, preds, multi)
        report[label]["rouge_diff_3plus"] = {"mean": mean, "ci95": [lo, hi]}
        lines.append(f"- {label}: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
