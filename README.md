# Deception Regression

A replication of [Lie detection and language models](https://philosophybear.substack.com/p/lie-detection-and-language-models): can simple probes on a language model's activations tell truthful statements from lies?

> [!IMPORTANT]
> This repo contains code only, with no data or results.
>
> - **Data:** MU3D transcripts, and anything derived from them, must not be committed or shared. This includes activations and per-statement scores.
> - **Results:** withheld until we have consent to publish. They belong in `results/`, which is gitignored.

## Setup

```sh
uv sync --extra gpu
```

To get the data, go to the [MU3D page](https://sc.lib.miamioh.edu/items/79ac38da-cb8e-4eff-be92-ee8765a5c72c) and follow its access and usage terms. Once you have it, save the codebook with transcripts as `data/raw/MU3D Codebook.txt`.

## Run

```sh
uv run pytest
uv run python src/probe.py tfidf            # word-count baseline
uv run python src/extract.py --smoke-test   # needs a 24 GB GPU
uv run python src/extract.py
uv run python src/probe.py activations
```

On a rented GPU, download `data/cache/`, then delete `data/` before terminating the pod.
