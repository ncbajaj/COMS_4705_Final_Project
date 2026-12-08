# Final-model review results

One reviewer (Ziqi) checked 80 rare-condition development examples: 40 in
`sheet_ziqi.csv` and 40 in `sheet_neil.csv`. Both sheets began as AI-proposed
ratings that Ziqi checked and accepted. The second filename was kept for
continuity; Neil did not review those examples. There is no inter-rater
agreement statistic.

| Measure | FLAN-T5-base uniform model | Retrieval baseline |
| --- | ---: | ---: |
| Direct contradiction of a requested condition | 0/80 | 0/80 |
| Coherent extra details | 74/80 (92.5%) | 68/80 (85.0%) |
| Contradictory extra details | 4/80 (5.0%) | 4/80 (5.0%) |
| Implausible extra details | 2/80 (2.5%) | 8/80 (10.0%) |
| Preferred narrative | 35/80 | 23/80 |

The remaining 22 pairs were ties. Among the 58 non-ties, the model was
preferred in 35 (60.3%). A two-sided exact sign test on those non-ties gives
`p = 0.148`; this sample does not establish a clear preference advantage.
The zero condition-conflict counts suggest that detail quality and pairwise
preference are more informative on this sample than direct condition matching.

These are development-set judgments for the final **uniform** model against
retrieval. They do not compare uniform with frequency-aware training, and
they are not test-set results. The aggregate machine-readable scores are in
`results.json`; the A/B key used to calculate them is not committed.
