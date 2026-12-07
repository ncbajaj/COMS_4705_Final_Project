### All development records

| system | runs | adherence | ROUGE-L | within-tuple distinct | distinct-2 | copied |
|---|---|---|---|---|---|---|
| retrieval | 1 | 0.978 | 0.851 | 0.287 | 0.008 | 0.978 |
| uniform-greedy | 3 | 0.997 ± 0.005 | 0.893 ± 0.003 | 0.287 ± 0.000 | 0.002 ± 0.000 | 0.043 ± 0.033 |
| uniform-sample | 9 | 0.997 ± 0.004 | 0.890 ± 0.002 | 0.999 ± 0.001 | 0.005 ± 0.001 | 0.012 ± 0.002 |
| frequency-aware-greedy | 3 | 1.000 ± 0.000 | 0.891 ± 0.005 | 0.288 ± 0.001 | 0.002 ± 0.000 | 0.039 ± 0.023 |
| frequency-aware-sample | 9 | 1.000 ± 0.000 | 0.888 ± 0.002 | 0.999 ± 0.001 | 0.006 ± 0.001 | 0.012 ± 0.003 |
| control-untuned | 1 | 0.000 | 0.100 | 0.287 | 0.005 | 0.000 |

### Rare-tuple development records (5-20 training examples)

| system | runs | adherence | ROUGE-L | within-tuple distinct | distinct-2 | copied |
|---|---|---|---|---|---|---|
| retrieval | 1 | 1.000 | 0.858 | 0.411 | 0.037 | 1.000 |
| uniform-greedy | 3 | 0.993 ± 0.012 | 0.889 ± 0.001 | 0.411 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.010 |
| uniform-sample | 9 | 0.992 ± 0.013 | 0.884 ± 0.002 | 1.000 ± 0.000 | 0.022 ± 0.003 | 0.003 ± 0.004 |
| frequency-aware-greedy | 3 | 1.000 ± 0.000 | 0.888 ± 0.005 | 0.411 ± 0.000 | 0.013 ± 0.000 | 0.007 ± 0.008 |
| frequency-aware-sample | 9 | 1.000 ± 0.000 | 0.881 ± 0.003 | 1.000 ± 0.000 | 0.023 ± 0.003 | 0.001 ± 0.003 |
| control-untuned | 1 | 0.000 | 0.095 | 0.411 | 0.013 | 0.000 |

### Rare-tuple development records: mean and 95% bootstrap CI (1000 resamples of development records)

| system | records | adherence | ROUGE-L |
|---|---|---|---|
| retrieval | 196 | 1.000 [1.000, 1.000] | 0.858 [0.843, 0.872] |
| uniform-greedy | 196 | 0.993 [0.986, 0.998] | 0.889 [0.877, 0.899] |
| uniform-sample | 196 | 0.992 [0.985, 0.997] | 0.884 [0.873, 0.894] |
| frequency-aware-greedy | 196 | 1.000 [1.000, 1.000] | 0.888 [0.876, 0.898] |
| frequency-aware-sample | 196 | 1.000 [1.000, 1.000] | 0.881 [0.870, 0.891] |
| control-untuned | 196 | 0.000 [0.000, 0.000] | 0.095 [0.089, 0.101] |

Mean ± standard deviation across runs with the same label (sampling seeds). Development data only.
### Event-level diversity on rare condition tuples (5 outputs per tuple)

| metric | reference (real) | retrieval | uniform | frequency-aware |
|---|---|---|---|---|
| distinct event signatures / tuple | 4.833 | 1.000 | 4.667 ± 0.023 | 4.652 ± 0.020 |
| distinct signatures / tuple, valid samples only | 4.833 | 1.000 | 4.594 ± 0.077 | 4.558 ± 0.034 |
| valid samples | 1.000 | 1.000 | 0.985 ± 0.011 | 0.980 ± 0.011 |
| tuples with >1 signature | 1.000 | 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| adherence | 1.000 | 1.000 | 0.996 ± 0.007 | 1.000 ± 0.000 |
| vehicle-count consistent | 1.000 | 1.000 | 0.990 ± 0.007 | 0.980 ± 0.011 |
| event fields parsed | 1.000 | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copied | 1.000 | 1.000 | 0.003 ± 0.003 | 0.002 ± 0.001 |
| signature new for these conditions | 0.000 | 0.000 | 0.848 ± 0.001 | 0.835 ± 0.010 |
| signature new anywhere | 0.000 | 0.000 | 0.122 ± 0.017 | 0.124 ± 0.017 |
| varies: weather | 0.538 | 0.000 | 0.333 ± 0.042 | 0.368 ± 0.013 |
| varies: road_layout | 0.955 | 0.000 | 0.970 ± 0.010 | 0.981 ± 0.017 |
| varies: traffic_control | 0.827 | 0.000 | 0.729 ± 0.062 | 0.769 ± 0.056 |
| varies: work_zone | 0.077 | 0.000 | 0.056 ± 0.045 | 0.058 ± 0.074 |
| varies: secondary_cause | 0.987 | 0.000 | 0.970 ± 0.013 | 0.970 ± 0.019 |
| varies: heading_relation | 0.538 | 0.000 | 0.421 ± 0.062 | 0.378 ± 0.039 |
| varies: maneuvers | 0.058 | 0.000 | 0.000 ± 0.000 | 0.002 ± 0.004 |

'varies' is the share of tuples in which that event field takes more than one value. Reference rows are real training narratives for the same tuples. Columns with several runs show mean ± standard deviation across runs.

