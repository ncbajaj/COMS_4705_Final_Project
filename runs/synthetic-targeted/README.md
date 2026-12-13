# Targeted synthetic augmentation

This directory contains the training-only manifest for the next experiment.
The selector chose 120 distinct condition tuples, all in the `3+` vehicle bin
because the locked test baseline showed the largest internal-consistency drop
there. Thirty-one of the selected tuples are rare under the project's
5–20-example training-frequency definition. No dev or test records were used.

`target_conditions.jsonl` is only a generation manifest. The accepted synthetic
records will be written to `synthetic_accepted.jsonl` after running
`scripts/generate_synthetic.py`. Every candidate is
checked for condition adherence, required event fields, vehicle-count
consistency, `nan`, and truncation before it is accepted.

Planned first batch: two variants per condition (240 attempts), using
`gpt-4o-mini`, with the original training data retained as a separate real-only
control. Synthetic records must not be generated from or evaluated on the
locked test split.

Recommended local command (no API key or paid service):

```bash
ollama pull qwen2.5:7b
PYTHONPATH=. python3 scripts/generate_synthetic.py \
  --backend ollama --model qwen2.5:7b \
  --conditions runs/synthetic-targeted/target_conditions.jsonl \
  --out runs/synthetic-targeted/synthetic_accepted.jsonl \
  --audit runs/synthetic-targeted/synthetic_audit.jsonl \
  --variants 2
```

Cloud alternative (requires API credits):

```bash
OPENAI_API_KEY=... PYTHONPATH=. python3 scripts/generate_synthetic.py \
  --conditions runs/synthetic-targeted/target_conditions.jsonl \
  --out runs/synthetic-targeted/synthetic_accepted.jsonl \
  --audit runs/synthetic-targeted/synthetic_audit.jsonl \
  --model gpt-4o-mini --variants 2
```
