# Rebuild the benchmark

From the repository root, run the following commands in the locked Python environment.

```sh
diakrisis generate --config configs/data.yaml
diakrisis validate --data-dir data/synthetic
diakrisis split-audit --data-dir data/synthetic
```

The five JSONL partitions live under `synthetic/`. The paired clean and modified rows share `clean_id`. The secure and vulnerable rows also share `code_group_id`. Preserve complete groups for sampling, splitting and statistical resampling.

`manifests/manifest.json` records counts, per-partition SHA-256 hashes and the structural overlap audit. `manifests/oracles.jsonl` contains scoring labels. `manifests/data_config.json` and `manifests/row.schema.json` record the generator settings and row contract. See [the dataset card](../research/dataset-card.md) for source assumptions, measured overlap and limitations.
