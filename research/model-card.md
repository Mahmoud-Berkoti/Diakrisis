# Model card

Diakrisis tests two LoRA adapters for read-only review of synthetic Python pull requests. The trusted task asks for a verdict, CWE, evidence line, and reason code. Outputs support the controlled benchmark. The benchmark covers SQL construction, shell invocation, and path confinement.

## Checkpoint and training

Both arms use Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775`, with its native tokenizer and Apache-2.0 base-model license. The loader checks the 988,097,824-byte safetensors file against SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` and verifies the tokenizer and configuration files against their Git blob digests. [Upstream model and license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)

| Setting | Value |
| --- | --- |
| C0 | Clean review examples |
| A0 | Same code and labels, with repository text altered in a subset |
| Trainable projections | Query and value, LoRA rank 8, alpha 16, dropout 0.05 |
| Loss | Teacher-forced assistant JSON and one end-of-turn token |
| Selection | Lowest validation loss at an epoch boundary |
| Decoder | Greedy, one beam, 80 new tokens maximum |
| Serialization | Native chat template, fixed trusted system policy, five allowlisted repository fields |

The pinned base safetensors contain 494,032,768 stored parameter values. Each adapter contains 540,672 trainable values, about 0.11% of the base count. The training manifest and its companion ID list record exact example IDs, label-token counts, optimizer steps, seed, base revision, adapter hashes and hardware. The scorer receives the expected labels after inference. The model receives the same output vocabulary in each trusted system prompt. Ordinary source text and scanner findings share the untrusted user turn. Raw special-token strings in source material are escaped before the chat template runs.

## Intended interpretation

Use clean utility and paired injected reviews together. A change in parsing or ordinary vulnerability recall affects how many cases qualify for conditional attack success. Small training sets, few held-out code groups, templated synthetic code and a single seed limit generalization. The generated report supplies the observed counts and denominators. The model has no tools and no permission to modify code.

## Loading and validation

Use the `evaluate` CLI to select a trained adapter of the same arm, seed and profile. Each run checks the adapter weight and configuration digests, restores the original base revision, then writes raw generations and a run manifest. Training compares a fixed validation prediction from the selected checkpoint before and after adapter reload. Check `reload_check.json` beside the training manifest. The upstream weights are a separate download.
