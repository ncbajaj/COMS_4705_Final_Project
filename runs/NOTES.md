# Results

- `gpu/`: FLAN-T5-base, uniform and frequency-aware sampling, seeds 4705-4707.
  `comparison.md` is the development-set comparison; `comparison_test.md` and
  `eval-test/` are the one-time test evaluation.
- `gpu-small/`: FLAN-T5-small with the same settings (development set only).
- `pilot-*`, `dev-eval-pilot/`, `diversity-pilot/`, `probe-pilot/`, `review-pilot/`:
  milestone pilot runs.
- Logs of the GPU runs are `../run.log`, `../run-small.log`, `../run-test.log`.

Not in git: trained model weights (`*/model/`, about 1 GB per base model) and
resume checkpoints. The generated outputs (`predictions.jsonl`, `samples.jsonl`)
are packed in `model_outputs.tar.gz`; restore them in place from the repository
root with

    tar -xzf runs/model_outputs.tar.gz
