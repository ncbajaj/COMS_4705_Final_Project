# LoRA controls: A (baseline) vs B (random subset) vs C (3+ vehicles)

## all

| system | n | adherence | ROUGE-L | consistency | contradiction | malformed |
|---|---:|---:|---:|---:|---:|---:|
| A-baseline | 1219 | 1.000 | 0.8943 | 0.998 | 0.2% | 0.2% |
| B-random | 1219 | 1.000 | 0.8941 | 0.998 | 0.2% | 0.2% |
| C-targeted | 1219 | 1.000 | 0.8919 | 0.999 | 0.1% | 0.1% |

## 3+ vehicles

| system | n | adherence | ROUGE-L | consistency | contradiction | malformed |
|---|---:|---:|---:|---:|---:|---:|
| A-baseline | 129 | 1.000 | 0.8368 | 0.977 | 2.3% | 2.3% |
| B-random | 129 | 1.000 | 0.8373 | 0.977 | 2.3% | 2.3% |
| C-targeted | 129 | 1.000 | 0.8381 | 0.992 | 0.8% | 0.8% |

## ROUGE-L difference from A-baseline on 3+ vehicles (paired bootstrap, 95%)

- B-random: +0.0005 [-0.0009, +0.0019]
- C-targeted: +0.0013 [-0.0016, +0.0043]
