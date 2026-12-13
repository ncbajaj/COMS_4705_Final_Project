#!/usr/bin/env python3
"""Generate and validate targeted narratives with an OpenAI-compatible API.

The API output is treated as untrusted: every candidate is checked against the
input conditions and the same event parser used by project evaluation. Invalid
outputs are written to the audit file but never to the accepted JSONL.
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from rarecrash.pipeline import parse_conditions
from rarecrash.events import parse_events


SYSTEM = (
    "You write one concise, factual crash narrative from structured conditions. "
    "Use this exact order: road surface and lighting/weather sentence; road layout, "
    "traffic control, and work-zone sentence; vehicle-count and primary-cause sentence; "
    "then one complete sentence per vehicle when the count is 1, 2, or 3+. "
    "Do not use the token nan. Do not add a heading, bullets, or commentary. "
    "The narrative must end with a complete sentence."
)


def prompt(row):
    return (
        "Generate one new narrative with exactly these input conditions:\n"
        f"road surface: {row['surface']}\n"
        f"lighting: {row['lighting']}\n"
        f"vehicles: {row['vehicles']}\n"
        f"primary cause: {row['primary_cause']}\n"
        "You may vary the unconditioned details, but never contradict these four fields."
    )


def call_openai(api_key, model, user_prompt, temperature):
    body = json.dumps({
        "model": model,
        "temperature": temperature,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user_prompt}],
    }).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        payload = json.load(response)
    return payload["choices"][0]["message"]["content"].strip()


def call_ollama(base_url, model, user_prompt, temperature):
    """Call a local Ollama server; no cloud key or paid account is needed."""
    body = json.dumps({
        "model": model,
        "stream": False,
        "options": {"temperature": temperature},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user_prompt}],
    }).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat", data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        payload = json.load(response)
    return payload["message"]["content"].strip()


def validate(text, row):
    if not text or "nan" in text.lower():
        return False, "empty_or_nan"
    parsed = parse_conditions(text)
    for field in ("surface", "lighting", "vehicles", "primary_cause"):
        if parsed.get(field) != row[field]:
            return False, f"condition_mismatch:{field}"
    events = parse_events(text)
    if not events["parsed"]:
        return False, "missing_event_field"
    if not events["vehicle_count_consistent"]:
        return False, "vehicle_count_mismatch"
    if not text.rstrip().endswith((".", "!", "?")):
        return False, "truncated_sentence"
    return True, "accepted"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--out", required=True, help="accepted synthetic JSONL")
    ap.add_argument("--audit", required=True, help="all API attempts and validation")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--backend", choices=["openai", "ollama"], default="openai")
    ap.add_argument("--ollama-url", default="http://localhost:11434",
                    help="local Ollama server URL")
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--sleep", type=float, default=0.1)
    ap.add_argument("--max-conditions", type=int, default=0)
    args = ap.parse_args()
    if args.variants < 1:
        ap.error("--variants must be positive")
    key = os.environ.get("OPENAI_API_KEY")
    if args.backend == "openai" and not key:
        raise SystemExit("OPENAI_API_KEY is required; no data was generated")
    conditions = [json.loads(line) for line in open(args.conditions, encoding="utf-8")]
    if args.max_conditions:
        conditions = conditions[:args.max_conditions]
    out, audit = Path(args.out), Path(args.audit)
    out.parent.mkdir(parents=True, exist_ok=True); audit.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    with out.open("w", encoding="utf-8") as good, audit.open("w", encoding="utf-8") as log:
        for row in conditions:
            for variant in range(args.variants):
                record = {"source": "synthetic", "generator": args.model,
                          "source_id": row["source_id"], "condition_index": row["condition_index"],
                          "backend": args.backend,
                          "variant": variant, **{k: row[k] for k in ("surface", "lighting", "vehicles", "primary_cause")}}
                try:
                    if args.backend == "ollama":
                        text = call_ollama(args.ollama_url, args.model, prompt(row), args.temperature)
                    else:
                        text = call_openai(key, args.model, prompt(row), args.temperature)
                    ok, reason = validate(text, row)
                except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                    text, ok, reason = "", False, f"api_error:{type(exc).__name__}"
                record.update({"target": text, "accepted": ok, "validation": reason})
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                if ok:
                    good.write(json.dumps(record, ensure_ascii=False) + "\n"); accepted += 1
                time.sleep(args.sleep)
    print(json.dumps({"conditions": len(conditions), "attempts": len(conditions) * args.variants,
                      "accepted": accepted, "out": str(out), "audit": str(audit)}, indent=2))


if __name__ == "__main__":
    main()
