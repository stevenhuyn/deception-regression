# Deception Regression

Inspired by [Lie detection and language models](https://philosophybear.substack.com/p/lie-detection-and-language-models): can simple probes on a language model's activations tell truthful statements from lies?

> [!IMPORTANT]
> Code only: no data or results.

## Diplomacy

The blog's probes, applied to [Diplomacy](https://github.com/DenisPeskoff/2020_acl_diplomacy) (Peskov et al. 2020, CC-BY-4.0): messages from 12 online games, each marked truthful or a lie by its sender. Put `train.jsonl`, `validation.jsonl` and `test.jsonl` from its `data/` folder in `data/raw/diplomacy/`, and the files of its `moves/` folder in `data/raw/diplomacy/moves/`, then:

```
uv run python src/extract.py                       # GPU, 24 GB
uv run python src/diplomacy_probe.py activations --layer 17
uv run python src/diplomacy_probe.py length         # baselines: length, tfidf
```

`extract.py --mode` also reads each message without BOS (`nobos`), after the previous message (`previous`), or within its whole dialog with finished phases' results (`dialog`); probe those with `--cache`. Exploratory analyses are in `scripts/`.
