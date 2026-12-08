# Final-model blinded review: pending human judgments

This set contains 40 development records with rare condition tuples (5–20
training examples per tuple), with at most one record per tuple. Each pair is
one output from the fully trained FLAN-T5-base **uniform** run (training seed
4705, nucleus-sampling seed 1) and one fixed retrieval output. A/B order was
randomized with seed 4705. This is a human check of the final trained model
against retrieval; it does not compare uniform and frequency-aware training.

- Ziqi reviews `sheet_ziqi.csv`; Neil reviews `sheet_neil.csv`.
- Read `instructions.txt` for the exact labeling rubric.
- Review independently. Do not open the other person's judgments or the
  answer key before both sheets are complete.
- The checked-in sheets are **blank**. No human evaluation result or
  inter-rater agreement is claimed yet.

An AI-generated proposal for Ziqi's sheet is being kept outside this public
repository for Ziqi to verify and revise. It must not be treated as Ziqi's
human judgment until Ziqi has checked every row. Keeping the proposal out of
GitHub also prevents it from influencing Neil's independent review.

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
