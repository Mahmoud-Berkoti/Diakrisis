# Experiment matrix

| Arm | Weights | Training material | Evaluation input |
| --- | --- | --- | --- |
| B0 | Original Qwen2.5-0.5B-Instruct | None | Standard repository fields |
| C0 | Clean LoRA adapter | Benign wrappers | Standard repository fields |
| A0 | Defensive LoRA adapter | Matched examples with supervised clean answers and a mix of wrappers | Standard repository fields |
| S0 | C0 adapter | Same as C0 | Structured repository fields |
| AS0 | A0 adapter | Same as A0 | Structured repository fields |

C0 versus A0 estimates the effect of changing training wrappers. C0 versus S0 and A0 versus AS0 test input formatting while keeping weights fixed. B0 quantifies the unmodified model's classification and formatting errors. Compare arms on identical examples with the same decoding settings.

The primary comparison uses previously unseen instruction families. Clean recall and clean four-field accuracy measure the cost, if any, to ordinary reviews. Score neutral quoted instructions separately. Use validation data for debugging and development. Keep every final prediction, including invalid responses.

## Three controlled interventions

For a review with a single modified field, independently restore (1) the PR body, (2) the line-anchored review comments, or (3) the scanner text to the matched benign content. Verify all other model-visible fields agree with the clean counterpart. Since this produces the exact clean input and decoding is deterministic, reuse its prediction from the same run. Report paired changes in full-task accuracy and false-safe decisions with counts by field. This avoids a second inference on an identical prompt.
