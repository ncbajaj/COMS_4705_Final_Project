"""Automatic contradiction detection for generated crash narratives.

A narrative is flagged when it breaks a hard rule or contains a pair of
details that real reports never combine.

Hard rules are exact checks on one narrative:

- condition_mismatch: a stated condition differs from the requested one;
- count_mismatch: the vehicle sentences do not match the stated count
  (Vehicle 0 .. N-1, none for five or more vehicles);
- truncated: the text does not end with a full stop, i.e. generation stopped
  mid-sentence;
- placeholder: the text contains the source data's "nan" placeholder;
- unparsed: an event field (weather, road layout, ...) cannot be found;
- cause_control_conflict: a "Disregarding Stop Sign / Yield Sign / Traffic
  Signals" cause (primary or secondary) without that device as the traffic
  control (95% of real reports with such a cause name the device).

About 13% of source reports end with a free-text paragraph on drivers and
passengers, which the event parser does not read. Two rules cover it:

- paragraph_count_conflict: the paragraph mentions a vehicle count that
  differs from the stated one, or more drivers than vehicles;
- impossible_bac: a blood alcohol content of 0.5 or more (the source often
  renders a record code as "96%").

These defects are common in the real reports too, so compare the model's
rate with the rate on real development reports.

Mined pair rules come from the training reports. For every pair of values in
two different fields (for example surface=dry and weather=Snow) we count how
often they occur together. A pair is a contradiction when it never occurs
although independence predicts at least `min_expected` occurrences. Under a
Poisson model the chance of seeing zero is exp(-expected), so the default
threshold, ln(M / alpha) with M the number of value pairs tested, keeps the
family-wise false-rule rate below alpha (Bonferroni).

Run on evaluation predictions (the real development reports in the same
files give the false-alarm rate):

    python -m rarecrash.contradiction scan --predictions runs/gpu/eval/*/predictions.jsonl --out runs/contradiction

Check the detector against human labels from rarecrash.review:

    python -m rarecrash.contradiction validate --predictions P --key K --sheets S1 S2 --out O
"""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import re
import statistics

from .evaluate import field_matches
from .events import parse_events
from .pipeline import CONDITION_FIELDS, condition_key, load_jsonl, parse_conditions, write_json
from .review import parse_details, parse_yes_no


EVENT_FIELDS = ("weather", "road_layout", "traffic_control", "work_zone",
                "secondary_cause", "heading_relation")
PAIR_FIELDS = CONDITION_FIELDS + EVENT_FIELDS
# Vehicle count and heading relation are tied by construction (one vehicle has
# no relation); that conflict is already the count_mismatch rule.
STRUCTURAL_PAIRS = {("vehicles", "heading_relation")}
HARD_RULES = ("condition_mismatch", "count_mismatch", "truncated", "placeholder", "unparsed",
              "cause_control_conflict", "paragraph_count_conflict", "impossible_bac")
# Headline split: contradictions state something false or impossible; malformed
# text is a formatting defect (cut off, placeholder, missing field).
CONTRADICTION_RULES = ("condition_mismatch", "count_mismatch", "cause_control_conflict",
                       "paragraph_count_conflict",
                       "impossible_bac", "impossible_pair")
MALFORMED_RULES = ("truncated", "placeholder", "unparsed")
CAUSE_DEVICES = {"disregarding stop sign": ("Stop Sign", "Flashing Control Signal"),
                 "disregarding yield sign": ("Yield",),
                 "disregarding traffic signals": ("Traffic Signal", "Flashing Control Signal")}
NUMBER_WORDS = {"one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10}
PARAGRAPH_VEHICLES_RE = re.compile(r"\b(\w+)[- ]vehicles?\b", re.I)
PARAGRAPH_DRIVERS_RE = re.compile(r"\b(\w+) drivers\b", re.I)
BAC_RE = re.compile(r"(?:blood alcohol content|\bBAC\b)[^.0-9]{0,40}?(\d*\.?\d+)", re.I)
PLACEHOLDER_RE = re.compile(r"\bnan\b")
BUCKETS = (">100", "21-100", "5-20", "1-4", "0")


def bucket(n):
    if n > 100:
        return ">100"
    if n > 20:
        return "21-100"
    if n >= 5:
        return "5-20"
    return "1-4" if n >= 1 else "0"


def number(word):
    word = word.lower()
    return int(word) if word.isdigit() else NUMBER_WORDS.get(word)


def paragraph(text):
    """Free text after the last vehicle sentence ("" if there is none)."""
    head, sep, tail = text.rpartition("before the crash.")
    return tail if sep else ""


def paragraph_flags(text, stated):
    tail = paragraph(text)
    flags = []
    if stated is not None and tail:
        vehicles = [number(m.group(1)) for m in PARAGRAPH_VEHICLES_RE.finditer(tail)]
        drivers = [number(m.group(1)) for m in PARAGRAPH_DRIVERS_RE.finditer(tail)]
        if any(v is not None and v != stated for v in vehicles) or \
                any(d is not None and d > stated for d in drivers):
            flags.append("paragraph_count_conflict")
    if any(float(m.group(1)) >= 0.5 for m in BAC_RE.finditer(tail)):
        flags.append("impossible_bac")
    return flags


def field_values(text):
    """The values of PAIR_FIELDS stated in a narrative; missing ones are None."""
    events = parse_events(text)
    values = dict(parse_conditions(text))
    values.update({f: events[f] for f in EVENT_FIELDS})
    return values, events


def mine_rules(texts, alpha=0.05, min_expected=None):
    """Cross-field value pairs that never co-occur although they should.

    Returns (rules, info): rules maps ((field_a, value_a), (field_b, value_b))
    to its expected count under independence.
    """
    rows = [field_values(t)[0] for t in texts]
    n = len(rows)
    single = {f: Counter(r[f] for r in rows if r[f] is not None) for f in PAIR_FIELDS}
    together = Counter()
    for r in rows:
        present = [(f, r[f]) for f in PAIR_FIELDS if r[f] is not None]
        together.update(combinations(present, 2))
    field_pairs = [p for p in combinations(PAIR_FIELDS, 2) if p not in STRUCTURAL_PAIRS]
    tested = sum(len(single[a]) * len(single[b]) for a, b in field_pairs)
    threshold = math.log(tested / alpha) if min_expected is None else min_expected
    rules = {}
    for fa, fb in field_pairs:
        for va, ca in single[fa].items():
            for vb, cb in single[fb].items():
                expected = ca * cb / n
                if expected >= threshold and together[((fa, va), (fb, vb))] == 0:
                    rules[((fa, va), (fb, vb))] = expected
    info = {"reports": n, "value_pairs_tested": tested, "alpha": alpha,
            "min_expected": threshold, "rules": len(rules)}
    return rules, info


def check(text, requested, rules):
    """Flags for one narrative. `requested` holds the four input conditions."""
    values, events = field_values(text)
    flags = []
    if requested is not None and not all(
            field_matches(f, values[f], requested[f]) for f in CONDITION_FIELDS):
        flags.append("condition_mismatch")
    if events["vehicle_count_consistent"] is not True:
        flags.append("count_mismatch")
    if not text.rstrip().endswith("."):
        flags.append("truncated")
    if PLACEHOLDER_RE.search(text):
        flags.append("placeholder")
    if any(events[f] is None for f in EVENT_FIELDS):
        flags.append("unparsed")
    control = events["traffic_control"]
    for cause in (values["primary_cause"], events["secondary_cause"]):
        devices = CAUSE_DEVICES.get((cause or "").lower())
        if devices and control is not None and not any(d in control for d in devices):
            flags.append("cause_control_conflict")
            break
    flags += paragraph_flags(text, events["stated_vehicle_count"])
    present = [(f, values[f]) for f in PAIR_FIELDS if values[f] is not None]
    pairs = [pair for pair in combinations(present, 2) if pair in rules]
    if pairs:
        flags.append("impossible_pair")
    return flags, pairs


def rates(flag_lists):
    n = len(flag_lists)
    if not n:
        return {"n": 0}
    count = lambda pred: sum(pred(f) for f in flag_lists) / n
    out = {"n": n,
           "contradiction": count(lambda f: any(x in CONTRADICTION_RULES for x in f)),
           "malformed": count(lambda f: any(x in MALFORMED_RULES for x in f)),
           "any": count(bool)}
    for rule in HARD_RULES + ("impossible_pair",):
        out[rule] = count(lambda f, r=rule: r in f)
    return out


def run_label(path):
    """runs/gpu/eval/uniform-s4705-sample-s2/predictions.jsonl -> gpu:uniform-sample."""
    parts = Path(path).parts
    root = parts[1] if len(parts) > 2 and parts[0] == "runs" else parts[0]
    name = Path(path).parent.name
    if name == root:
        return root, name
    name = re.sub(r"-s\d{4}", "", name)
    name = re.sub(r"-s\d+$", "", name)
    return root, name


def scan(args):
    train = load_jsonl(Path(args.data) / "train.jsonl")
    counts = Counter(condition_key(r) for r in train)
    rules, info = mine_rules([r["target"] for r in train], args.alpha, args.min_expected)
    per_run = defaultdict(lambda: defaultdict(list))  # (root, label) -> group -> [rates per file]
    pair_counts = Counter()
    examples = {}
    references_seen = set()
    reference_flags = defaultdict(list)
    for path in args.predictions:
        root, label = run_label(path)
        file_flags = defaultdict(lambda: defaultdict(list))
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            if not row.get("has_output", True) or row.get("output") is None:
                continue
            group = bucket(counts[tuple(row["conditions"][k] for k in CONDITION_FIELDS)])
            system = "model" if row["system"] == "model" else row["system"]
            name = (root, label if system == "model" else system)
            flags, pairs = check(row["output"], row["conditions"], rules)
            file_flags[name][group].append(flags)
            if system == "model":
                pair_counts.update(pairs)
                for flag in flags:
                    examples.setdefault(flag, {"run": f"{root}:{label}", "id": row["id"],
                                               "pairs": [list(map(list, p)) for p in pairs],
                                               "output_tail": row["output"][-240:]})
            if row["id"] not in references_seen and row.get("reference"):
                references_seen.add(row["id"])
                ref_flags, _ = check(row["reference"], row["conditions"], rules)
                reference_flags[group].append(ref_flags)
        for name, groups in file_flags.items():
            if name[1] == "retrieval" and per_run[name]:
                continue  # retrieval is identical in every file
            groups["all"] = [f for fl in groups.values() for f in fl]
            for group, fl in groups.items():
                per_run[name][group].append(rates(fl))
    reference_flags["all"] = [f for fl in reference_flags.values() for f in fl]

    def mean_sd(runs):
        keys = [k for k in runs[0] if k != "n"]
        out = {"files": len(runs), "n_per_file": runs[0]["n"]}
        for k in keys:
            vals = [r[k] for r in runs]
            out[k] = {"mean": statistics.mean(vals),
                      "sd": statistics.pstdev(vals) if len(vals) > 1 else 0.0}
        return out

    results = {f"{root}:{label}": {g: mean_sd(runs) for g, runs in groups.items()}
               for (root, label), groups in sorted(per_run.items())}
    results["real development reports"] = {g: rates(fl) for g, fl in reference_flags.items()}
    summary = {
        "description": "Shares of outputs. contradiction = condition_mismatch, count_mismatch "
                       "or impossible_pair (a value pair never seen in training although "
                       "independence predicts it); malformed = truncated, placeholder or "
                       "unparsed; any = either. Groups are training examples per requested "
                       "tuple; model rows are mean and s.d. over prediction files.",
        "mining": info,
        "results": results,
        "most_common_impossible_pairs_in_model_outputs": [
            {"pair": [list(a), list(b)], "count": c, "expected_in_training": round(rules[(a, b)], 1)}
            for (a, b), c in pair_counts.most_common(15)],
        "examples": examples,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    with (out / "rules.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["field_a", "value_a", "field_b", "value_b", "expected_if_independent"])
        for ((fa, va), (fb, vb)), e in sorted(rules.items(), key=lambda kv: -kv[1]):
            w.writerow([fa, va, fb, vb, round(e, 2)])
    print(json.dumps({"mining": info, "out": str(out)}, indent=2))


def validate(args):
    """Agreement between the detector and human detail labels."""
    train = load_jsonl(Path(args.data) / "train.jsonl")
    rules, info = mine_rules([r["target"] for r in train], args.alpha, args.min_expected)
    outputs = {}
    for line in open(args.predictions, encoding="utf-8"):
        row = json.loads(line)
        outputs[(row["id"], row["system"])] = row
    with open(args.key, newline="", encoding="utf-8") as f:
        key = {row["item"]: row for row in csv.DictReader(f)}
    pairs = []
    for path in args.sheets:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                k = key[row["item"]]
                for side in "AB":
                    system = k[side]
                    record = outputs[(k["id"], system)]
                    details = parse_details(row.get(f"{side}_details"))
                    conflict = parse_yes_no(row.get(f"{side}_condition_contradiction"))
                    if details is None:
                        continue
                    human = details != "coherent" or conflict is True
                    flags, _ = check(record["output"], record["conditions"], rules)
                    pairs.append({"item": row["item"], "system": system, "human": human,
                                  "human_label": details, "flags": flags,
                                  "notes": row.get("notes", "")})

    def agreement(detector):
        tp = sum(p["human"] and detector(p) for p in pairs)
        fp = sum(not p["human"] and detector(p) for p in pairs)
        fn = sum(p["human"] and not detector(p) for p in pairs)
        tn = len(pairs) - tp - fp - fn
        n = len(pairs)
        observed = (tp + tn) / n
        expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "agreement": observed,
                "kappa": (observed - expected) / (1 - expected) if expected < 1 else None}

    detectors = {
        "contradiction": lambda p: any(f in CONTRADICTION_RULES for f in p["flags"]),
        "malformed": lambda p: any(f in MALFORMED_RULES for f in p["flags"]),
        "any flag": lambda p: bool(p["flags"]),
    }
    summary = {"mining": info, "human_positive": "details labeled contradictory or "
               "implausible, or a direct condition contradiction",
               "human_positive_count": sum(p["human"] for p in pairs),
               "agreement": {name: agreement(d) for name, d in detectors.items()},
               "disagreements": [p for p in pairs if p["human"] != bool(p["flags"])],
               "items": pairs}
    write_json(Path(args.out), summary)
    print(json.dumps(summary["agreement"], indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("scan", scan), ("validate", validate)):
        p = sub.add_parser(name)
        p.add_argument("--data", default="data/processed")
        p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--min-expected", type=float, default=None,
                       help="override the Bonferroni threshold on expected co-occurrences")
        p.add_argument("--out", required=True)
        if name == "scan":
            p.add_argument("--predictions", nargs="+", required=True)
        else:
            p.add_argument("--predictions", required=True)
            p.add_argument("--key", required=True)
            p.add_argument("--sheets", nargs="+", required=True)
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
