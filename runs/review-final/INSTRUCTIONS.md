# Final-model blinded review: Ziqi complete, Neil pending

This set contains 40 development records with rare condition tuples (5–20
training examples per tuple), with at most one record per tuple. Each pair is
one output from the fully trained FLAN-T5-base **uniform** run (training seed
4705, nucleus-sampling seed 1) and one fixed retrieval output. A/B order was
randomized with seed 4705. This is a human check of the final trained model
against retrieval; it does not compare uniform and frequency-aware training.

- Ziqi reviews `sheet_ziqi.csv`; Neil reviews `sheet_neil.csv`.
- Read `instructions.txt` for the exact labeling rubric.
- Ziqi has checked and accepted all 40 ratings in `sheet_ziqi.csv`.
- Neil's `sheet_neil.csv` remains blank. Neil should complete it independently
  **without opening Ziqi's sheet** or the answer key first.
- No two-reviewer result or inter-rater agreement is claimed yet.

Ziqi's ratings began as proposed judgments and were personally reviewed and
accepted by Ziqi before being added here. This process should be described in
the final report as AI-assisted annotation with human verification, rather
than as an unaided independent human annotation.

After both human reviews are complete, restore the archived prediction file,
regenerate the deterministic key in a temporary directory, then score:

```bash
tar -xzf runs/model_outputs.tar.gz \
  runs/gpu/eval/uniform-s4705-sample-s1/predictions.jsonl
python3 -m rarecrash.review make \
  --predictions runs/gpu/eval/uniform-s4705-sample-s1/predictions.jsonl \
  --out /tmp/rarecrash-review-key --count 40 --seed 4705 \
  --reviewers ziqi neil
python3 -m rarecrash.review score \
  --key /tmp/rarecrash-review-key/key.csv \
  --sheets runs/review-final/sheet_ziqi.csv \
           runs/review-final/sheet_neil.csv \
  --out runs/review-final/results.json
```

Do not use the test set to change these review decisions or select models.
