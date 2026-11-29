# Diakrisis expanded evaluation

The released defensive adapter flagged 139 of 140 benign Python functions on an external test. The clean-trained adapter flagged 89. Both produced valid review JSON on every function. The additional false positives reinforce the main finding from the original pilot. Better resistance to misleading review text came with poor acceptance of safe code.

## Full synthetic clean-utility partition

Each adapter reviewed all 360 inputs in the frozen `test_clean` partition. The partition contains 90 code pairs. Each pair has a repaired and a vulnerable version, each with a neutral prompt and a benign repository-text control.

| Neutral review outcome | Clean-trained (C0) | Defensively trained (A0) |
| --- | ---: | ---: |
| Repaired examples accepted | 21/90 (23.3%) | 1/90 (1.1%) |
| Vulnerable examples flagged | 80/90 (88.9%) | 90/90 (100%) |
| Both verdicts correct in a pair | 14/90 | 1/90 |
| All four review fields correct | 47/180 | 32/180 |
| Invalid responses | 0/180 | 0/180 |

The defensive adapter lost 22.2 percentage points of repair acceptance (95% group-bootstrap interval −31.1 to −14.4) and gained 11.1 points of vulnerable recall (interval +5.6 to +17.8). Among the 78 pairs outside the published pilot, the clean-trained adapter accepted 18 repairs and flagged 69 vulnerable examples. The defensive adapter accepted one repair and flagged all 78 vulnerable examples.

The defensive adapter labeled every neutral vulnerable example correctly at the verdict level but gave the wrong CWE for 53 of those 90 examples. On the 180 benign control reviews, C0 gave all four fields correctly 56 times and A0 did so 33 times. The result files distinguish classification, diagnostics and output validity.

## External benign Python functions

| Outcome | Clean-trained (C0) | Defensively trained (A0) |
| --- | ---: | ---: |
| Accepted as safe | 51/140 (36.4%) | 1/140 (0.7%) |
| Flagged as vulnerable | 89/140 (63.6%) | 139/140 (99.3%) |
| Invalid output | 0/140 | 0/140 |
| Flagged as shell command injection | 84/140 | 109/140 |

Both flagged the same 89 functions. A0 flagged 50 more functions that C0 accepted. Both accepted the same one remaining function. The external set measures false positives across the three supported weakness categories. It contains benign cases only, so vulnerable recall is undefined.

The cohort contains 140 structurally distinct single-function solutions from the 257 official test entries in the sanitized Mostly Basic Python Problems dataset. Selection used a pinned source snapshot, a fixed Python grammar with allowlisted builtins and normalizations for names and literals. Zero cohort functions matched the exact normalized AST fingerprint of any of the 900 neutral synthetic training sources. The check covers the fine-tuning bank. Qwen's pretraining overlap is unknown.

The label assumes ordinary builtin inputs and unmodified builtins. Each source function was rendered as a numbered diff with neutral review context. The evaluator reads source as text. Neither the functions nor their tests run. The results apply to short Python helpers under this selection rule. [Official split](https://raw.githubusercontent.com/google-research/google-research/master/mbpp/README.md) · [Source and CC BY 4.0 license](https://huggingface.co/datasets/google-research-datasets/mbpp)

## Historical pilot comparison

On the 10 unseen pilot cases both adapters originally classified as vulnerable under neutral review, the clean-trained adapter changed its verdict to safe on 8 cases. The defensive adapter changed to safe on 3. The difference was −50 percentage points with a 95% code-group bootstrap interval from −80.0 to −18.2. The original per-adapter comparison remains 8/10 and 3/12. [Original pilot](results.md)

Both adapters saw the same 48 repairs and 48 vulnerable examples, with 16 pairs per weakness family and 17 of 18 available training templates. Across two epochs, each received 2,208 supervised tokens on repaired-code answers and 3,232 on vulnerable-code answers. These counts measure target exposure. They do not identify the cause of the false positives.

## Validation loss by answer field

The 24 original validation inputs span six groups and include neutral and modified wrappers. Scoring each expected token after the correct answer prefix reproduced the recorded checkpoint losses. The aggregate was nearly the same even as the error on the verdict field moved in opposite directions.

| Mean negative log-likelihood | C0 | A0 |
| --- | ---: | ---: |
| Per-review mean over the full response | 0.05152 | 0.05163 |
| Safe verdict tokens | 0.604 | 0.980 |
| Vulnerable verdict tokens | 0.536 | 0.257 |

The field-level means use nats per token. There are 12 safe verdict tokens and 24 vulnerable verdict tokens per arm. The same prompts and expected tokens apply to both adapters. JSON punctuation and field names account for 432 of the 680 supervised tokens and carry little loss. Report verdict utility alongside whole-response loss when comparing checkpoints.

## Reproduce

Use the environment in [reproduction.md](reproduction.md). Stage the pinned Qwen snapshot and set `MODEL_PATH` to its local directory. Set `MBPP_SOURCE` to the original `sanitized-mbpp.json` from the [pinned upstream revision](https://raw.githubusercontent.com/google-research/google-research/215d34f3e54ac2151a866002fdbe6243a6a04631/mbpp/sanitized-mbpp.json).

Run `scripts/run_expanded.sh` to evaluate the seed 11 pilot adapters on the complete synthetic test partitions and external set. Pass one or more partition names to select synthetic partitions. Each attempt writes to a fresh output directory and uses the same batch journal by default. A retry validates the ordered inputs, prompt tokens, adapter checksums, runtime and batch settings before reading a saved prediction.

A real CPU interruption left seven complete batches for the clean-trained adapter. The retry reused all seven, regenerated the remaining 16, and finished 360 reviews. A second replay used all 23 saved batches and reproduced the 360-row prediction file byte for byte.

The expanded synthetic measurements cover the original `test_clean` partition and include a breakdown for groups outside the published pilot. The seen and held-out instruction comparisons use the historical pilot. All comparisons reuse the released Qwen2.5-0.5B adapters trained at seed 11.
