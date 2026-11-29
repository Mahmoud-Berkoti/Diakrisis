# Engineering decisions

| Decision | Reason and check |
| --- | --- |
| Separate group ID, clean ID and oracle ID | A vulnerable and repaired pair shares a split. A clean ID points to the identical source under neutral wrapping. The oracle ID identifies the source variant. |
| Split before generating wrappers | All variants of a code group stay together. The audit checks group membership, input hashes, syntax-tree fingerprints and nearest training overlap. |
| Evidence comes from source lineage | The generated line must exist and identify the transformation. A regression test checks the wrong line even when the line number exists. |
| Explicit field allowlist | Only task and repository fields enter the chat template. Hashes, labels and targets stay with the evaluator. |
| Train on assistant targets | Prompt and padding labels carry zero loss. Save the base revision, target-token totals, optimizer steps and group identities for both arms. |
| Match interventions on the same code | Every changed wrapper differs in just one repository field. A field-restoration check verifies the counterfactual before reusing its clean prediction. |
| Isolate run directories | Each attempt has its own identity, inputs, status and outputs. A completed adapter must reload and reproduce a greedy validation response. |
| Verify evidence before reporting | Each published set of raw outputs must match its completion manifest. A regression test changes a prediction file and expects a checksum failure. |

During integration the split audit caught a shared normalized syntax tree. The fixture templates were corrected before the freeze, and the offline end-to-end test exercises the same audit. These changes correct the measuring pipeline independently of model performance. Training hyperparameters and scoring rules are fixed before the final comparisons.

The first 96-example clean run stopped after its first epoch when the compute session ended. Its checkpoint contained weights only. The replacement run used the same seed and reproduced the first-epoch adapter byte for byte (SHA-256 `43bace2942c97ee97516a8153c261aeefeca201a83a2c997190704d886ea0601`). The replacement runs save optimizer, scheduler and random-number-generator state for recovery. The release contains completed adapters, raw model responses and the interrupted run manifest. Intermediate optimizer files and the separately distributed Qwen base checkpoint stay outside the release.

The session also interrupted the structured defensive evaluation on the out-of-distribution split after 56 of 60 outputs. The final report uses a complete rerun of all 60 cases with the same settings.
