# Fine-tuning comparison

The two prepared directories use the same 1,219-record dev set and differ only
in training data:

- `real-only`: 9,625 original training records.
- `real-plus-synthetic`: those 9,625 records plus 78 validated local-model
  narratives.

The test split was not read or copied. Select checkpoints using dev loss (and
the rare-dev subset), then run the locked test split only after the model and
decoding settings are fixed.

Example GPU commands from the repository root:

```bash
python3 -m rarecrash.train \
  --data runs/finetune-data/real-only \
  --out runs/finetune/real-only \
  --model google/flan-t5-base --mode uniform --limit 0 \
  --steps 3000 --batch-size 16 --eval-every 250 \
  --dev-limit 0 --save-model --resume

python3 -m rarecrash.train \
  --data runs/finetune-data/real-plus-synthetic \
  --out runs/finetune/real-plus-synthetic \
  --model google/flan-t5-base --mode uniform --limit 0 \
  --steps 3000 --batch-size 16 --eval-every 250 \
  --dev-limit 0 --save-model --resume
```

Use the same seed, learning rate, decoding policy, and checkpoint-selection
rule for both runs. The synthetic model is an intervention, not a replacement
for the real-only control.
