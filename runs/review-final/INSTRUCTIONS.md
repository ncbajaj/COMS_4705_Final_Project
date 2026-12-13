# Final-model blinded review: 80 items, one reviewer

These sheets cover 80 distinct development records with rare condition tuples
(5–20 training examples per tuple), at most one record per tuple. Items 1–40
are in `sheet_ziqi.csv`; items 41–80 are in `sheet_neil.csv`. The latter name
is retained for continuity, but **Neil did not complete that sheet**. Ziqi is
handling both batches. They are not two independent human reviews, so do not
report inter-rater agreement or Cohen's kappa from these files.

Each pair compares one output from the fully trained FLAN-T5-base **uniform**
run (training seed 4705, nucleus-sampling seed 1) with one fixed retrieval
output. A/B order was randomized with seed 4705. This checks the final trained
model against retrieval; it does not compare uniform and frequency-aware
training. Read `instructions.txt` for the labeling rubric.

The ratings in both sheets began as AI-proposed judgments. Ziqi personally
checked and accepted all 80, including the 40 in `sheet_neil.csv`. Describe
the process in the final report as AI-assisted annotation with human
verification; do not present either file as Neil's independent human
annotation. The scored aggregate is in `results.json`, with a short reading
of the results in `RESULTS.md`. The unblinding key is kept out of GitHub.

The additional objective metrics for all 80 examples are in
`automatic_metrics.csv` and `automatic_metrics.json`, with definitions and
aggregate results in `AUTOMATIC_METRICS.md`. They are computed from the saved
outputs and do not replace the subjective human judgments.

To reproduce the scoring, restore the archived prediction file, regenerate
the deterministic key in a temporary directory, combine the two sheets into
one Ziqi sheet, and score it as **one reviewer**:

```bash
tar -xzf runs/model_outputs.tar.gz \
  runs/gpu/eval/uniform-s4705-sample-s1/predictions.jsonl
python3 -m rarecrash.review make \
  --predictions runs/gpu/eval/uniform-s4705-sample-s1/predictions.jsonl \
  --out /tmp/rarecrash-review-key --count 80 --seed 4705 \
  --reviewers ziqi
python3 - <<'PY'
import csv
from pathlib import Path

paths = [Path('runs/review-final/sheet_ziqi.csv'),
         Path('runs/review-final/sheet_neil.csv')]
parts = []
for path in paths:
    with path.open(newline='', encoding='utf-8') as f:
        parts.append(list(csv.DictReader(f)))
assert [int(row['item']) for row in parts[0]] == list(range(1, 41))
assert [int(row['item']) for row in parts[1]] == list(range(41, 81))
rows = parts[0] + parts[1]
out = Path('/tmp/rarecrash-review-key/sheet_ziqi.csv')
with out.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
PY
python3 -m rarecrash.review score \
  --key /tmp/rarecrash-review-key/key.csv \
  --sheets /tmp/rarecrash-review-key/sheet_ziqi.csv \
  --out runs/review-final/results.json
```

Do not use the test set to change these review decisions or select models.
