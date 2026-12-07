### All test records

| system | runs | adherence | ROUGE-L | within-tuple distinct | distinct-2 | copied |
|---|---|---|---|---|---|---|
| retrieval | 1 | 0.977 | 0.848 | 0.293 | 0.008 | 0.977 |
| uniform-greedy | 3 | 1.000 ± 0.000 | 0.889 ± 0.003 | 0.295 ± 0.000 | 0.002 ± 0.000 | 0.056 ± 0.027 |
| uniform-sample | 9 | 1.000 ± 0.000 | 0.882 ± 0.005 | 0.999 ± 0.001 | 0.007 ± 0.002 | 0.012 ± 0.002 |
| frequency-aware-greedy | 3 | 1.000 ± 0.000 | 0.888 ± 0.002 | 0.295 ± 0.000 | 0.002 ± 0.000 | 0.036 ± 0.019 |
| frequency-aware-sample | 9 | 1.000 ± 0.000 | 0.882 ± 0.005 | 0.999 ± 0.001 | 0.006 ± 0.002 | 0.015 ± 0.003 |
| control-untuned | 1 | 0.000 | 0.245 | 0.295 | 0.021 | 0.000 |

### Rare-tuple test records (5-20 training examples)

| system | runs | adherence | ROUGE-L | within-tuple distinct | distinct-2 | copied |
|---|---|---|---|---|---|---|
| retrieval | 1 | 1.000 | 0.865 | 0.392 | 0.033 | 1.000 |
| uniform-greedy | 3 | 1.000 ± 0.000 | 0.885 ± 0.003 | 0.392 ± 0.000 | 0.012 ± 0.001 | 0.010 ± 0.008 |
| uniform-sample | 9 | 1.000 ± 0.000 | 0.879 ± 0.005 | 1.000 ± 0.000 | 0.024 ± 0.004 | 0.002 ± 0.004 |
| frequency-aware-greedy | 3 | 1.000 ± 0.000 | 0.884 ± 0.000 | 0.392 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.003 |
| frequency-aware-sample | 9 | 1.000 ± 0.000 | 0.879 ± 0.005 | 0.999 ± 0.002 | 0.024 ± 0.004 | 0.006 ± 0.004 |
| control-untuned | 1 | 0.000 | 0.250 | 0.392 | 0.074 | 0.000 |

### Rare-tuple test records: mean and 95% bootstrap CI (1000 resamples of test records)

| system | records | adherence | ROUGE-L |
|---|---|---|---|
| retrieval | 207 | 1.000 [1.000, 1.000] | 0.865 [0.851, 0.879] |
| uniform-greedy | 207 | 1.000 [1.000, 1.000] | 0.885 [0.875, 0.896] |
| uniform-sample | 207 | 1.000 [1.000, 1.000] | 0.879 [0.869, 0.888] |
| frequency-aware-greedy | 207 | 1.000 [1.000, 1.000] | 0.884 [0.874, 0.895] |
| frequency-aware-sample | 207 | 1.000 [1.000, 1.000] | 0.879 [0.869, 0.889] |
| control-untuned | 207 | 0.000 [0.000, 0.000] | 0.250 [0.243, 0.257] |

Mean ± standard deviation across runs with the same label (sampling seeds). Test data only.
