#!/usr/bin/env python3
"""Targeted LoRA fine-tuning from a saved baseline checkpoint.

The training split is filtered to one pre-declared error pattern (by default
``vehicles == 3+``).  The development split is never used for updates; it is
used only to select the best adapter checkpoint.  At the end we save both the
adapter and a merged model so the ordinary evaluation command can score it.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import time

from rarecrash.pipeline import load_jsonl, write_json
from rarecrash.scenario import target_text
from rarecrash.train import choose_device, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base-model", required=True,
                    help="saved full baseline checkpoint, not the original HF ID")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vehicles", default="3+",
                    help="target vehicle bucket; default is the multi-vehicle error pattern")
    ap.add_argument("--pool", choices=["targeted", "random"], default="targeted",
                    help="targeted: train on the vehicle bucket only (method C); random: "
                         "train on a uniform random sample of the same size from all "
                         "training records (control B). Checkpoint selection uses the "
                         "bucket's dev records either way.")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--max-input-tokens", type=int, default=96)
    ap.add_argument("--max-target-tokens", type=int, default=192)
    ap.add_argument("--seed", type=int, default=4705)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = ap.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.grad_accum < 1:
        ap.error("steps, batch-size and grad-accum must be positive")
    if args.grad_accum > args.batch_size:
        ap.error("grad-accum cannot exceed batch-size")

    os.environ.setdefault("USE_TF", "0")
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = choose_device(torch, args.device)
    if device == "cuda":
        torch.cuda.empty_cache()
    autocast = contextlib.nullcontext
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base = Path(args.data)
    train_all = load_jsonl(base / "train.jsonl")
    dev_all = load_jsonl(base / "dev.jsonl")
    train = [r for r in train_all if r["vehicles"] == args.vehicles]
    if args.pool == "random":
        train = random.Random(args.seed).sample(train_all, len(train))
    dev_target = [r for r in dev_all if r["vehicles"] == args.vehicles]
    if not train or not dev_target:
        raise ValueError(f"no records for vehicles={args.vehicles!r}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model).to(device)
    config = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=["q", "v"], task_type=TaskType.SEQ_2_SEQ_LM,
        bias="none",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)

    def tensors(rows):
        inputs = tokenizer([prompt(r) for r in rows], padding=True, truncation=True,
                           max_length=args.max_input_tokens, return_tensors="pt")
        labels = tokenizer(text_target=[target_text(r) for r in rows], padding=True,
                           truncation=True, max_length=args.max_target_tokens,
                           return_tensors="pt")["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {k: v.to(device) for k, v in inputs.items()}, labels.to(device)

    def eval_loss(rows):
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(rows), args.eval_batch_size):
                inputs, labels = tensors(rows[i:i + args.eval_batch_size])
                loss = model(**inputs, labels=labels).loss
                losses.append(float(loss.detach().cpu()))
        model.train()
        return sum(losses) / len(losses)

    def adapter_state():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                if "lora_" in k}

    best_loss, best_step, best_state = None, None, None
    history = []
    started = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        rows = rng.choices(train, k=args.batch_size)
        optimizer.zero_grad(set_to_none=True)
        # Split a batch to fit the 15 GB T4 while preserving the update scale.
        micro = (len(rows) + args.grad_accum - 1) // args.grad_accum
        total_tokens = 0
        parts = []
        for i in range(0, len(rows), micro):
            x, y = tensors(rows[i:i + micro])
            parts.append((x, y))
            total_tokens += int((y != -100).sum())
        last = 0.0
        for x, y in parts:
            logits = model(**x, labels=y).logits
            loss = F.cross_entropy(logits.float().transpose(1, 2), y,
                                   ignore_index=-100, reduction="sum") / total_tokens
            loss.backward()
            last += float(loss.detach().cpu())
            del logits, loss
        optimizer.step()
        if step == 1 or step % max(1, args.steps // 5) == 0:
            print(f"step={step}/{args.steps} train_loss={last:.4f}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            score = eval_loss(dev_target)
            improved = best_loss is None or score < best_loss
            if improved:
                best_loss, best_step, best_state = score, step, adapter_state()
                model.save_pretrained(out / "adapter")
                tokenizer.save_pretrained(out / "adapter")
            history.append({"step": step, "train_loss": last,
                            "multi_vehicle_dev_loss": score, "best": improved,
                            "elapsed_seconds": round(time.time() - started, 1)})
            write_json(out / "progress.json", {"best_step": best_step, "history": history})
            print(f"eval step={step} multi_vehicle_dev_loss={score:.4f}"
                  f"{' *best*' if improved else ''}", flush=True)

    if best_state is None:
        raise RuntimeError("no LoRA checkpoint was selected")
    model.load_state_dict(best_state, strict=False)
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    result = {
        "status": ("targeted LoRA training run" if args.pool == "targeted"
                   else "random-subset LoRA control run"),
        "pool": args.pool,
        "pool_vehicle_counts": {v: sum(r["vehicles"] == v for r in train)
                                for v in sorted({r["vehicles"] for r in train})},
        "base_model": str(args.base_model), "target_vehicle_bucket": args.vehicles,
        "training_records_total": len(train_all), "training_records_targeted": len(train),
        "dev_records_total": len(dev_all), "dev_records_targeted": len(dev_target),
        "steps": args.steps, "best_step": best_step, "best_target_dev_loss": best_loss,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "lr": args.lr,
        "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
        "seed": args.seed, "device": device, "torch": torch.__version__,
        "transformers": transformers.__version__, "elapsed_seconds": round(time.time() - started, 1),
        "history": history,
        "test_used": False,
    }
    write_json(out / "run.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
