### All development records

| system | runs | adherence | ROUGE-L | within-tuple distinct | distinct-2 | copied |
|---|---|---|---|---|---|---|
| retrieval | 1 | 0.978 | 0.851 | 0.287 | 0.008 | 0.978 |
| uniform-greedy | 3 | 1.000 ± 0.000 | 0.892 ± 0.003 | 0.287 ± 0.000 | 0.002 ± 0.000 | 0.057 ± 0.027 |
| uniform-sample | 9 | 1.000 ± 0.000 | 0.884 ± 0.005 | 0.999 ± 0.001 | 0.007 ± 0.002 | 0.014 ± 0.006 |
| frequency-aware-greedy | 3 | 1.000 ± 0.000 | 0.890 ± 0.002 | 0.287 ± 0.000 | 0.002 ± 0.000 | 0.034 ± 0.024 |
| frequency-aware-sample | 9 | 1.000 ± 0.000 | 0.885 ± 0.004 | 0.999 ± 0.001 | 0.006 ± 0.002 | 0.013 ± 0.004 |
| control-untuned | 1 | 0.000 | 0.244 | 0.287 | 0.022 | 0.000 |

### Rare-tuple development records (5-20 training examples)

| system | runs | adherence | ROUGE-L | within-tuple distinct | distinct-2 | copied |
|---|---|---|---|---|---|---|
| retrieval | 1 | 1.000 | 0.858 | 0.411 | 0.037 | 1.000 |
| uniform-greedy | 3 | 1.000 ± 0.000 | 0.887 ± 0.003 | 0.411 ± 0.000 | 0.013 ± 0.001 | 0.005 ± 0.005 |
| uniform-sample | 9 | 1.000 ± 0.000 | 0.878 ± 0.005 | 1.000 ± 0.000 | 0.026 ± 0.004 | 0.004 ± 0.007 |
| frequency-aware-greedy | 3 | 1.000 ± 0.000 | 0.885 ± 0.001 | 0.411 ± 0.000 | 0.013 ± 0.001 | 0.007 ± 0.006 |
| frequency-aware-sample | 9 | 1.000 ± 0.000 | 0.879 ± 0.005 | 1.000 ± 0.000 | 0.024 ± 0.004 | 0.003 ± 0.004 |
| control-untuned | 1 | 0.000 | 0.251 | 0.411 | 0.082 | 0.000 |

### Rare-tuple development records: mean and 95% bootstrap CI (1000 resamples of development records)

| system | records | adherence | ROUGE-L |
|---|---|---|---|
| retrieval | 196 | 1.000 [1.000, 1.000] | 0.858 [0.843, 0.872] |
| uniform-greedy | 196 | 1.000 [1.000, 1.000] | 0.887 [0.875, 0.897] |
| uniform-sample | 196 | 1.000 [1.000, 1.000] | 0.878 [0.867, 0.888] |
| frequency-aware-greedy | 196 | 1.000 [1.000, 1.000] | 0.885 [0.873, 0.896] |
| frequency-aware-sample | 196 | 1.000 [1.000, 1.000] | 0.879 [0.867, 0.889] |
| control-untuned | 196 | 0.000 [0.000, 0.000] | 0.251 [0.243, 0.258] |

Mean ± standard deviation across runs with the same label (sampling seeds). Development data only.
### Event-level diversity on rare condition tuples (5 outputs per tuple)

| metric | reference (real) | retrieval | uniform | frequency-aware |
|---|---|---|---|---|
| distinct event signatures / tuple | 4.833 | 1.000 | 4.690 ± 0.032 | 4.718 ± 0.045 |
| distinct signatures / tuple, valid samples only | 4.833 | 1.000 | 4.618 ± 0.027 | 4.643 ± 0.045 |
| valid samples | 1.000 | 1.000 | 0.985 ± 0.008 | 0.984 ± 0.007 |
| tuples with >1 signature | 1.000 | 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| adherence | 1.000 | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| vehicle-count consistent | 1.000 | 1.000 | 0.985 ± 0.008 | 0.984 ± 0.007 |
| event fields parsed | 1.000 | 1.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| copied | 1.000 | 1.000 | 0.003 ± 0.001 | 0.003 ± 0.003 |
| signature new for these conditions | 0.000 | 0.000 | 0.850 ± 0.022 | 0.847 ± 0.010 |
| signature new anywhere | 0.000 | 0.000 | 0.126 ± 0.029 | 0.122 ± 0.013 |
| varies: weather | 0.538 | 0.000 | 0.376 ± 0.043 | 0.395 ± 0.032 |
| varies: road_layout | 0.955 | 0.000 | 0.953 ± 0.016 | 0.972 ± 0.013 |
| varies: traffic_control | 0.827 | 0.000 | 0.735 ± 0.015 | 0.799 ± 0.033 |
| varies: work_zone | 0.077 | 0.000 | 0.041 ± 0.016 | 0.045 ± 0.042 |
| varies: secondary_cause | 0.987 | 0.000 | 0.979 ± 0.021 | 0.979 ± 0.010 |
| varies: heading_relation | 0.538 | 0.000 | 0.466 ± 0.065 | 0.466 ± 0.064 |
| varies: maneuvers | 0.058 | 0.000 | 0.000 ± 0.000 | 0.013 ± 0.022 |

'varies' is the share of tuples in which that event field takes more than one value. Reference rows are real training narratives for the same tuples. Columns with several runs show mean ± standard deviation across runs.

