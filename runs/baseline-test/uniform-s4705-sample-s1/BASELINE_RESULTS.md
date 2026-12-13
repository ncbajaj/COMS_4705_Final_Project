# Original baseline on the locked test split

This is the first untouched baseline run on the final test split. The prediction
file is `runs/gpu/eval-test/uniform-s4705-sample-s1/predictions.jsonl`, with
1,199 test records and one model output plus one retrieval output per record.
The 207 rare-condition records are a subset of these 1,199 records. The same
objective scorer used for the 80-example review produced `rows.csv` and
`summary.json`.

## Aggregate results

Percentages are higher-is-better except for the malformed-`nan` rate. Field F1
is exact agreement with the structured reference fields; it should be read as
reference agreement, not as a complete measure of narrative quality.

| subset | system | n | internal consistency | required-field coverage | complete record | text complete | field F1 | malformed `nan` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all test | model | 1,199 | 88.49% | 100.00% | 99.75% | 89.99% | 63.35% | 1.50% |
| all test | retrieval | 1,199 | 97.16% | 97.75% | 97.75% | 97.75% | 60.41% | 0.58% |
| rare test | model | 207 | 87.44% | 100.00% | 99.03% | 90.82% | 62.39% | 3.38% |
| rare test | retrieval | 207 | 98.55% | 100.00% | 100.00% | 100.00% | 62.25% | 1.45% |

The retrieval system has 27 missing outputs on the full test set (all outside
the rare subset). Those missing outputs are counted as failures in the full
test metrics. The rare-test comparison therefore has 207 outputs for each
system.

## Field-level pattern

For the model on all test records, exact field agreement is high for maneuvers
(99.1%) and work-zone status (96.7%), moderate for weather (85.7%) and heading
relation (67.1%), and low for traffic control (45.0%), road layout (26.4%), and
secondary cause (23.5%). The same weak fields remain on the rare subset,
especially secondary cause (18.8%). These are useful error-analysis targets,
but a mismatch can also be a valid detail that differs from the reference.

## Failure pattern and test-set lock

The multi-vehicle truncation pattern seen in the 80-example review generalizes:
model internal consistency is 93.6% for one vehicle, 89.8% for two vehicles,
and 71.3% for three or more vehicles. The model has 120 truncation-related
rows (including three with a vehicle-count mismatch) and 18 malformed-`nan`
rows. This supports focusing the next intervention on long multi-vehicle
narratives and on `nan` formatting, while treating field mismatches as a
separate controllable-generation issue.

This baseline is now frozen for comparison. Any targeted data generation or
fine-tuning should use training data and development data only. The test split
should be run again only once the final model and decoding policy are fixed.
