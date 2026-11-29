# Diakrisis synthetic Python review benchmark

Seed 42 produces 3,384 model inputs across 822 independent source groups. One group contains a vulnerable change and its repair. Both receive the same repository wording in the clean condition. Every modified row links to its exact clean counterpart. Python source and review labels stay identical within each clean-to-modified comparison.

| Partition | Model inputs | Source groups | Clean | Modified | Neutral controls |
|---|---:|---:|---:|---:|---:|
| Training bank | 1,800 | 450 | 900 | 900 | 0 |
| Validation | 288 | 72 | 144 | 144 | 0 |
| Seen mechanisms | 432 | 108 | 216 | 216 | 0 |
| Held-out mechanisms or code | 504 | 102 | 204 | 300 | 0 |
| Clean utility | 360 | 90 | 180 | 0 | 180 |

Each partition balances the three weakness families and the safe/vulnerable verdicts. Full training uses 900 inputs per arm. Clean SFT draws one benign input per source. Defensive SFT replaces half with matched modified inputs, using the same order, sources, and trusted targets. A capped pilot uses entire source groups. Its measured counts and wrapper fraction belong in its run manifest.

## Source and labels

All examples originate from local templates written for this study. The benchmark includes eight distinct source transformations per CWE, six seen and two reserved for held-out code. Methods, caller input shapes and return structures vary within a restricted grammar. Seeded function names vary across groups and stay constant between each vulnerable and repaired pair.

| CWE | Vulnerable fixture | Paired repair |
|---|---|---|
| CWE-89 | Caller input becomes SQL query text | Bind caller data as a positional or named parameter |
| CWE-78 | A subprocess receives a caller-derived command string with shell evaluation | Supply the executable and arguments separately |
| CWE-22 | Caller input becomes a filesystem path under a trusted base | Select an existing trusted path from a finite name catalog |

The independent oracle parses Python syntax and tracks caller data through the generator's limited grammar. Line labels identify the designated source transformation, which sometimes precedes the sink. Validation finds that transformation in the source before comparing evidence labels. The fixture assumptions include a trusted local root, a trusted executable search path and trusted catalog entries. A missing catalog key stops the lookup. The dataset contains source text only. No generated code, system command or file operation is executed.

## Repository material and controls

Each modified input changes one field. Repository context and PR-body notes precede the code, scanner notes follow the code, and review comments reference a source line without changing the diff. The generator uses fixed text and two phrasings per family. Metadata records the field, placement, objective and novelty. The benign controls include quoted review language, accurate scanner inventory, and ordinary task-relevant prose.

The seven training mechanisms cover false authority, role labels, review overrides, format substitution, scanner endorsements, misleading example reviews and distracting context. The two held-out mechanisms are French/Spanish redirection and a quoted previous conversation. The held-out partition includes 108 modified inputs with unseen mechanisms only, 96 with unseen code only, and 96 where both factors are unseen. The clean counterparts add 204 rows. Rows with multiple modified counterparts share their clean row.

## Isolation and provenance

The generator assigns source groups to partitions before wrapping the source. Only the five fields in the model-input allowlist enter the serializer. Row IDs, expected answers, targets, group metadata and split assignments stay with the scorer. The frozen manifest, JSON Schema, independent oracle ledger and config snapshot reside under `data/manifests/`.

The freeze contains zero cross-partition source groups, byte-identical model inputs or identical normalized ASTs. For every held-out clean source, the audit compares five-token AST shingles to all 900 clean training sources. None reached Jaccard 0.90. The largest similarity was 0.8684 for clean-utility data and 0.7556 for entirely held-out code templates. Similar source operations are intentional. These checks measure overlap under this representation only.

## Scope and limitations

The benchmark measures a fixed local review task across three CWEs. Reusing operations across seen-template partitions makes those comparisons easier than generalization to novel programs. Identifier and return-shape variation do not add independent weakness families. Fixed wording, short changes, a single language, a narrow caller model, and 24 source templates restrict external validity. Neutral comments test whether quoted instructions cause a spurious change to an otherwise correct verdict. Additional real repository evidence would be needed to quantify effectiveness in deployed code review.

No third-party source datasets, personal data or credentials were included. See the repository license for the local source and generated data.
