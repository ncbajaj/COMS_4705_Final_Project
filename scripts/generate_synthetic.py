#!/usr/bin/env python3
"""Generate and validate targeted narratives with an OpenAI-compatible API.

The API output is treated as untrusted: every candidate is checked against the
input conditions and the same event parser used by project evaluation. Invalid
outputs are written to the audit file but never to the accepted JSONL.
"""

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from rarecrash.pipeline import parse_conditions
from rarecrash.events import parse_events


SYSTEM = (
    "You write one concise crash narrative from structured conditions. Follow the "
    "required template wording closely: start with 'The road surface was ... with ... "
    "lighting conditions and ... weather at the time of the crash.' Then write "
    "'The crash occurred on an ... with ... in place, and it was confirmed that the "
    "crash did not occur in a work zone.' Then write 'The crash involved N vehicles. "
    "The primary cause of the crash was CAUSE, with secondary contributing cause "
    "(CAUSE).' Include complete Vehicle 0/1/2 sentences for a 3+ input. "
    "For each vehicle use this exact form: 'Vehicle 0, a 2020 model, was moving "
    "East and was traveling straight ahead before the crash.' Change only the "
    "year, heading, and maneuver. Do not use the token nan. Do not add a heading, "
    "bullets, or commentary. "
    "The narrative must end with a complete sentence."
)


def prompt(row):
    surface = {"dry": "Dry", "wet": "Wet", "snow/slush": "Snow or slush", "ice": "Ice"}[row["surface"]]
    lighting = {"daylight": "Daylight", "dark_lighted": "Darkness, Lighted Road",
                "dark": "Darkness", "dusk": "Dusk", "dawn": "Dawn"}[row["lighting"]]
    count = "3 or more (write 3 vehicle sentences)" if row["vehicles"] == "3+" else row["vehicles"]
    return (
        "/no_think\nGenerate one new narrative with exactly these input conditions. Use the "
        "literal surface and lighting values below in the first sentence:\n"
        f"road surface: {surface}\n"
        f"lighting: {lighting}\n"
        f"vehicles: {count}\n"
        f"primary cause: {row['primary_cause']}\n"
        "You may vary only unconditioned details such as weather, road layout, "
        "traffic control, secondary cause, vehicle years, headings, and maneuvers. "
        "Do not paraphrase the four input fields."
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


def call_ollama(base_url, model, user_prompt, temperature, max_tokens):
    """Call a local Ollama server; no cloud key or paid account is needed."""
    body = json.dumps({
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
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


def clean_generated(text):
    # Qwen3 may wrap its answer in a private reasoning block.  Keep only the
    # final answer so reasoning words such as ``nan`` cannot affect validation.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    text = text.strip().strip("`").strip()
    # Small surface-form repair only: some local instruct models omit the
    # parentheses around the secondary cause even when the content is present.
    # Do not invent or alter any event value.
    text = re.sub(r"with secondary contributing cause\s+(?!\()([^.)]+)\)",
                  r"with secondary contributing cause (\1)", text)
    text = re.sub(r"with secondary contributing cause\s+(?!\()([^.)]+)(?=\.\s+Vehicle)",
                  r"with secondary contributing cause (\1)", text)
    # Likewise, add the fixed template word when a local model writes
    # "and light rain at the time" instead of "and light rain weather at the time".
    text = re.sub(r"(lighting conditions and\s+)(.*?)(?=\s+at the time of the crash)",
                  lambda m: m.group(1) + m.group(2).strip() +
                  (" weather" if not m.group(2).strip().lower().endswith("weather") else ""),
                  text, count=1, flags=re.I)
    return text


def validate(text, row):
    text = clean_generated(text)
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
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="maximum local-model output tokens")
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
                        text = call_ollama(args.ollama_url, args.model, prompt(row), args.temperature,
                                           args.max_tokens)
                    else:
                        text = call_openai(key, args.model, prompt(row), args.temperature)
                    text = clean_generated(text)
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
