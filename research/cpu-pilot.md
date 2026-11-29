# CPU experiment, frozen before held-out predictions

This build has one CPU machine and no attached GPU. The initial experiment uses seed 11. The checkpoint, dataset and comparisons match the preregistration. This document fixes the run size before observing any held-out output.

| Component | Budget |
| --- | ---: |
| Training examples per arm | 96 unique clean sources, 2 epochs per arm |
| Validation selection | Up to 24 validation rows from whole groups |
| Clean held-out dataset | Up to 48 rows |
| Seen-mechanism held-out dataset | Up to 48 rows |
| Out-of-distribution held-out dataset | Up to 60 rows |
| Model conditions | B0, C0, A0, S0, AS0 |

Select whole code groups with a deterministic seed, balancing weakness family and code novelty where applicable. Preserve clean pairs and use identical held-out IDs for every model condition. The row caps count both members of each pair. The generated benchmark is larger than this initial model experiment. Publish actual counts and hashes.

Run and validate a small training smoke test first. The full reproduction script uses the larger frozen partitions and additional seeds. The pilot estimates performance on its selected groups. A single seed and a small number of groups limit comparisons, especially when few clean vulnerable cases qualify for the conditional metric.
