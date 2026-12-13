# Local synthetic-generation pilot

The targeted generation batch used the local Ollama model `qwen2.5:3b`, so it
did not require an API key or paid inference. It attempted two variants for
each of 120 training-only condition tuples (240 attempts total).

| outcome | count |
|---|---:|
| accepted after automatic validation | 78 |
| rejected | 162 |
| acceptance rate | 32.5% |

Rejected outputs were never included in the training data. The main rejection
reasons were missing event fields (70), vehicle-count mismatch (34), condition
mismatch for vehicle count (23), lighting (19), or primary cause (14), and
two `nan`/empty outputs. This rejection log is useful evidence that the local
model is not being treated as an unquestioned source of labels.

The accepted file contains 78 records and retains the generator, source
condition, variant, and validation metadata. The original training data remain
separate for the real-only control. These synthetic records should first be
used in a development-set experiment; the locked test set must remain unused
until the final model and decoding policy are selected.
