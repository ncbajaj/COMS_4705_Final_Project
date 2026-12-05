"""Probe what a trained model expects at decision points, without sampling.

Two probes, each run on real development reports and reported separately for
rare (5-20 training examples) and common (more than 20) condition tuples:

stop probe
    The report is fed to the model up to the end of the "Vehicle 0 ..."
    sentence, and we read the probability that the next token ends the
    report. For one-vehicle reports the answer is to stop; for two-vehicle
    reports it is to continue with Vehicle 1. A counterfactual swaps the
    vehicle count in both the prompt and the report's own "The crash involved
    N vehicles" sentence, so the model never sees conflicting counts.

weather probe
    The report is fed up to "... lighting conditions and", and every weather
    value seen in training is scored as the continuation "<weather> weather".
    The normalized scores are the model's P(weather | input). We compare them
    with the real P(weather | road surface) in training (total variation
    distance), then swap the road surface in both the prompt and the report
    text and measure how far the model's distribution moves, as a share of
    how far the real distribution moves for the same swap.

For a model trained with the scenario sentence (--scenario-sentence), the
report text includes that sentence, as in training.

Only training and development data are read.

    python -m rarecrash.probe --data data/processed --model runs/pilot-select/model --out runs/probe-pilot
"""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import re

from .events import parse_events
from .pipeline import condition_key, is_rare_count, load_jsonl, write_json
from .scenario import target_text
from .train import choose_device, prompt


SURFACE_TEXT = {"dry": "Dry", "wet": "Wet", "snow/slush": "Snow or slush", "ice": "Ice"}
LIGHTING_TEXT = {"daylight": "Daylight", "dark_lighted": "Darkness, Lighted Road",
                 "dark": "Darkness", "dusk": "Dusk", "dawn": "Dawn"}
FIRST_VEHICLE_RE = re.compile(r"^(.*?Vehicle 0, .*? before the crash\.)", re.S)
COUNT_RE = re.compile(r"The crash involved \d+ vehicles")


def rarity(n):
    if is_rare_count(n):
        return "rare"
    return "common" if n > 20 else "very rare (<5)"


def total_variation(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def normalize(scores):
    """Log-scores to probabilities over the candidate set."""
    top = max(scores.values())
    exp = {k: math.exp(v - top) for k, v in scores.items()}
    total = sum(exp.values())
    return {k: v / total for k, v in exp.items()}


def weather_given_surface(train):
    """Real P(weather | surface) in training, from the parsed narratives."""
    counts = defaultdict(Counter)
    for record in train:
        weather = parse_events(record["target"])["weather"]
        if weather is not None:
            counts[record["surface"]][weather] += 1
    return {s: {w: n / sum(c.values()) for w, n in c.items()} for s, c in counts.items()}


def weather_prefix(record):
    return (f"The road surface was {SURFACE_TEXT[record['surface']]} with "
            f"{LIGHTING_TEXT[record['lighting']]} lighting conditions and")


def stop_prefix(record, vehicles=None, scenario=False):
    """Report text through the Vehicle 0 sentence, with the stated count
    rewritten to `vehicles` ("1", "2", or "3+", written as 3) if given."""
    match = FIRST_VEHICLE_RE.match(target_text(record, scenario))
    if not match:
        return None
    text = match.group(1)
    if vehicles is not None:
        number = {"1": 1, "2": 2, "3+": 3}[vehicles]
        text = COUNT_RE.sub(f"The crash involved {number} vehicles", text, count=1)
    return text


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-group", type=int, default=200,
                        help="dev reports per rarity group and probe (seeded sample); 0 = all")
    parser.add_argument("--seed", type=int, default=4705)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--scenario-sentence", action="store_true",
                        help="the model was trained with the scenario sentence in its targets")
    args = parser.parse_args()
    sc = args.scenario_sentence

    os.environ.setdefault("USE_TF", "0")
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = choose_device(torch, args.device)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, revision=args.revision).to(device).eval()
    base = Path(args.data)
    train = load_jsonl(base / "train.jsonl")
    dev = sorted(load_jsonl(base / "dev.jsonl"), key=lambda r: r["id"])
    counts = Counter(condition_key(r) for r in train)
    rng = random.Random(args.seed)

    def sample(records):
        groups = defaultdict(list)
        for r in records:
            groups[rarity(counts[condition_key(r)])].append(r)
        out = []
        for name in ("common", "rare"):
            rows = groups[name][:]
            rng.shuffle(rows)
            out += rows[:args.per_group] if args.per_group else rows
        return out

    def encode(record):
        return tok(prompt(record), return_tensors="pt", truncation=True, max_length=96).to(device)

    @torch.no_grad()
    def p_stop(record, prefix):
        ids = tok(prefix, add_special_tokens=False).input_ids
        labels = torch.tensor([ids + [tok.eos_token_id]], device=device)
        logits = model(**encode(record), labels=labels).logits[0, len(ids)]
        return torch.softmax(logits.float(), -1)[tok.eos_token_id].item()

    @torch.no_grad()
    def weather_scores(record, candidates):
        prefix = weather_prefix(record)
        prefix_ids = tok(prefix, add_special_tokens=False).input_ids
        seqs = [tok(f"{prefix} {w} weather", add_special_tokens=False).input_ids for w in candidates]
        if any(s[:len(prefix_ids)] != prefix_ids for s in seqs):
            raise ValueError(f"tokenization of {prefix!r} changes when a weather value follows")
        width = max(map(len, seqs))
        labels = torch.full((len(seqs), width), -100, device=device)
        for i, s in enumerate(seqs):
            labels[i, :len(s)] = torch.tensor(s, device=device)
        enc = encode(record)
        batch = {k: v.expand(len(seqs), -1) for k, v in enc.items()}
        logp = torch.log_softmax(model(**batch, labels=labels).logits.float(), -1)
        scores = {}
        for i, (w, s) in enumerate(zip(candidates, seqs)):
            positions = range(len(prefix_ids), len(s))
            scores[w] = sum(logp[i, j, s[j]].item() for j in positions)
        return normalize(scores)

    rows = []
    # Stop probe.
    stop = defaultdict(list)
    # One-vehicle reports count only when they end right after Vehicle 0; about
    # a tenth continue with a passenger sentence, so stopping is not the answer.
    stop_records = [r for r in dev if r["vehicles"] == "2" or
                    (r["vehicles"] == "1" and stop_prefix(r, scenario=sc) == target_text(r, sc))]
    for record in sample(stop_records):
        prefix = stop_prefix(record, scenario=sc)
        if prefix is None:
            continue
        group = rarity(counts[condition_key(record)])
        truth = "stop" if record["vehicles"] == "1" else "continue"
        p_true = p_stop(record, prefix)
        swap_to = "2" if record["vehicles"] == "1" else "1"
        swapped = dict(record, vehicles=swap_to)
        p_swap = p_stop(swapped, stop_prefix(record, swap_to, scenario=sc))
        stop[(group, record["vehicles"])].append((p_true, p_swap))
        rows.append({"probe": "stop", "id": record["id"], "group": group,
                     "vehicles": record["vehicles"], "answer": truth,
                     "p_stop": p_true, "swapped_to": swap_to, "p_stop_swapped": p_swap})

    # Weather probe.
    real = weather_given_surface(train)
    candidates = sorted({w for dist in real.values() for w in dist})
    weather = defaultdict(lambda: {"fit": [], "model_shift": [], "real_shift": []})
    for record in sample(dev):
        group = rarity(counts[condition_key(record)])
        dist = weather_scores(record, candidates)
        fit = total_variation(dist, real[record["surface"]])
        weather[group]["fit"].append(fit)
        shifts = {}
        for other in SURFACE_TEXT:
            if other == record["surface"]:
                continue
            other_dist = weather_scores(dict(record, surface=other), candidates)
            model_shift = total_variation(dist, other_dist)
            real_shift = total_variation(real[record["surface"]], real[other])
            weather[group]["model_shift"].append(model_shift)
            weather[group]["real_shift"].append(real_shift)
            shifts[other] = {"model": model_shift, "real": real_shift}
        rows.append({"probe": "weather", "id": record["id"], "group": group,
                     "surface": record["surface"], "model_p_weather": dist,
                     "real_p_weather": real[record["surface"]], "tv_to_real": fit,
                     "surface_swaps": shifts})

    summary = {"model": str(args.model), "device": device, "per_group": args.per_group,
               "seed": args.seed, "scenario_sentence": sc, "stop_probe": {}, "weather_probe": {}}
    for (group, vehicles), pairs in sorted(stop.items()):
        correct = (lambda p: p > 0.5) if vehicles == "1" else (lambda p: p <= 0.5)
        summary["stop_probe"][f"{group}, {vehicles}-vehicle reports"] = {
            "n": len(pairs),
            "answer": "stop" if vehicles == "1" else "continue",
            "mean_p_stop": mean(p for p, _ in pairs),
            "share_answered_correctly": mean(float(correct(p)) for p, _ in pairs),
            "mean_p_stop_after_swapping_count": mean(q for _, q in pairs),
        }
    for group, values in sorted(weather.items()):
        model_shift, real_shift = mean(values["model_shift"]), mean(values["real_shift"])
        summary["weather_probe"][group] = {
            "n": len(values["fit"]),
            "mean_tv_to_real_distribution": mean(values["fit"]),
            "mean_model_shift_when_surface_swapped": model_shift,
            "mean_real_shift_for_same_swaps": real_shift,
            "share_of_real_shift_reproduced": model_shift / real_shift if real_shift else None,
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "probes.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
