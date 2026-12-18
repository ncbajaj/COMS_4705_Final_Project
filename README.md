# Generating Rare Crash Narratives from Conditions

COMS 4705 final project, Ziqi Ben and Neil Chopra Bajaj. FLAN-T5 is fine-tuned to write Illinois crash narratives (SafeTraffic v0.1.0) from four conditions: road surface, lighting, vehicle count and primary cause. The evaluation focuses on combinations of conditions that are rare in training.

## Layout

- `rarecrash/`: the data pipeline, training, evaluation, parsers, diversity, probes and contradiction rate.
- `scripts/`: experiment runners and analysis scripts.
  - `gpu_run.sh` runs the full FLAN-T5-base experiment.
  - `train_lora.py` and `run_lora_controls.sh` run the LoRA experiment and its random-subset control.
- `tests/`: unit tests, run with `python -m pytest`.
- `runs/`: results behind the report.
  - `gpu/` and `gpu-small/`: base and small runs (dev, plus `gpu/eval-test/` for the one test evaluation).
  - `lora-controls/`: the LoRA A/B/C comparison.
  - `review-final/`: the human review.
  - Model weights and prediction files are not included.

## Reproducing

From the repository root, on a machine with a GPU:

    bash scripts/gpu_run.sh                # downloads data, trains, evaluates on dev
    RUN_TEST=1 bash scripts/gpu_run.sh     # once, at the end: test evaluation
    bash scripts/run_lora_controls.sh      # LoRA control experiment (needs peft)

`gpu_run.sh` creates a `.venv` from `requirements-train.txt`, downloads the dataset from Zenodo into `data/`, and skips stages that have already finished.
