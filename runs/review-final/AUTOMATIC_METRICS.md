# Automatic metrics for the 80 reviewed examples

This file reports deterministic checks for the same 80 rare development
examples used in the human review. It does not replace the human judgments for
plausibility, fluency, or overall preference. The row-level values are in
`automatic_metrics.csv`, and the aggregate values are in
`automatic_metrics.json`.

## Definitions

- **Internal consistency rate:** the output has parseable event fields, its
  stated vehicle count agrees with its vehicle sentences, its text ends
  cleanly with balanced parentheses, and it does not contain the malformed
  placeholder `nan`.
- **Required-field coverage:** the share of six required fields that appear:
  weather, road layout, traffic control, work-zone status, secondary cause,
  and stated vehicle count.
- **Vehicle-sentence coverage:** for fewer than five vehicles, the share of
  expected vehicle sentences that appear; for five or more vehicles, the source
  convention expects no individual vehicle sentences.
- **Field-level accuracy / micro-F1:** exact agreement between parsed output
  fields and the parsed reference narrative for weather, road layout, traffic
  control, work-zone status, secondary cause, heading relation, and maneuvers.
  The reference is the dataset narrative, so this is reference agreement, not
  absolute factual truth.

## Aggregate results

| Metric | Uniform model | Retrieval |
| --- | ---: | ---: |
| Internal consistency | 72/80 (90.0%) | 77/80 (96.25%) |
| Required-field coverage | 100.0% | 100.0% |
| Complete required record | 79/80 (98.75%) | 80/80 (100.0%) |
| Vehicle-sentence coverage | 99.69% | 100.0% |
| Field exact accuracy | 65.18% | 61.79% |
| Field micro-F1 | 65.18% | 61.79% |
| Direct condition adherence | 100.0% | 100.0% |
| Malformed `nan` rate | 1.25% | 3.75% |

### Per-field reference agreement

| Field | Uniform model | Retrieval |
| --- | ---: | ---: |
| Weather | 73.75% | 73.75% |
| Road layout | 30.00% | 28.75% |
| Traffic control | 55.00% | 50.00% |
| Work-zone status | 98.75% | 97.50% |
| Secondary cause | 27.50% | 18.75% |
| Heading relation | 75.00% | 68.75% |
| Maneuvers | 96.25% | 95.00% |

The model has higher reference agreement on the seven parsed event fields, but
retrieval has a higher internal-consistency rate because the model sometimes
produces truncated or malformed text. Required-field coverage is 100% for both
systems in this sample, so it is useful as a completeness check but does not
separate the systems here.

These metrics were computed automatically from the saved A/B outputs after the
80-item review was complete. The A/B key is not included in the repository.
