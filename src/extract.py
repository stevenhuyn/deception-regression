"""Cache mean-pooled Ministral activations from chosen layers for Diplomacy. Needs a 24 GB GPU."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

import diplomacy

MODEL = "mistralai/Ministral-3-8B-Base-2512"
REVISION = "d4883f9b36aa2e5d775730d3fdba3d30de51a8ef"
BLOCK = 17  # 1-indexed, so layers[16]

CACHE = Path(__file__).parents[1] / "data" / "cache" / "diplomacy"

# Every layer in float32 would be ~10 GB; these are ~2.6 GB.
LAYERS = [4, 8, 12, 16, 17, 20, 24, 28, 32]

DUMMY_TEXTS = [
    "Penguins waddle across the ice every morning before breakfast.",
    "The kettle, um, whistles loudly. Nobody's quite sure why.",
]


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, device_map={"": "cuda"}
    )
    return tokenizer, model.eval()


def tokenize(tokenizer, text: str) -> torch.Tensor:
    """Return token ids of shape (1, seq_len), with BOS and no EOS."""
    input_ids = tokenizer(text, return_tensors="pt").input_ids

    assert input_ids[0, 0] == tokenizer.bos_token_id, "missing BOS"
    assert tokenizer.eos_token_id not in input_ids, "unexpected EOS"
    return input_ids


def tokenize_with_context(tokenizer, previous: str, text: str) -> tuple[torch.Tensor, int]:
    """Return BOS + previous message + text as ids, and how many trailing ids are text.

    The two parts are tokenized separately so the boundary is exact.
    """
    context = tokenizer(previous + "\n\n", add_special_tokens=False).input_ids if previous else []
    own = tokenizer(text, add_special_tokens=False).input_ids
    ids = torch.tensor([[tokenizer.bos_token_id, *context, *own]])

    assert tokenizer.eos_token_id not in ids, "unexpected EOS"
    return ids, len(own)


@torch.inference_mode()
def pooled_layers(model, input_ids: torch.Tensor, last: int | None = None) -> np.ndarray:
    """Return each layer's mean over tokens, shape (n_layers + 1, hidden_size).

    Index 0 is the token embeddings and index k is the output of block k, except
    the last, which transformers returns after the final RMSNorm. With last set,
    only the final `last` tokens are averaged.
    """
    hooked = []
    block = model.model.language_model.layers[BLOCK - 1]
    handle = block.register_forward_hook(lambda _module, _args, out: hooked.append(out))

    try:
        hidden = model(
            input_ids.to(model.device),
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,
        ).hidden_states
    finally:
        handle.remove()

    difference = (hidden[BLOCK].float() - hooked[0].float()).abs().max()
    assert difference < 1e-5, f"hidden_states[{BLOCK}] is not the output of block {BLOCK}"

    # Summing in float16 overflows, so cast before taking the mean.
    keep = slice(None) if last is None else slice(-last, None)
    pooled = torch.stack([layer[0, keep].float().mean(dim=0) for layer in hidden])
    assert pooled.isfinite().all(), "NaN or Inf in activations"
    return pooled.cpu().numpy()


def extract(tokenizer, model, texts: list[str], layers=None, previous=None) -> np.ndarray:
    """Return activations of shape (n_texts, n_layers, hidden_size).

    n_layers is every hidden state (n_blocks + 1) unless layers picks some.
    With previous, each text is read after its previous message and only the
    text's own tokens are averaged (BOS excluded).
    """
    if previous is None:
        token_ids = [tokenize(tokenizer, text) for text in texts]
        lasts = [None] * len(texts)
    else:
        pairs = [tokenize_with_context(tokenizer, p, t) for p, t in zip(previous, texts)]
        token_ids, lasts = [ids for ids, _ in pairs], [n for _, n in pairs]

    first = token_ids[0][0].tolist()
    print("Sample 0 ids:   ", first)
    print("Sample 0 tokens:", tokenizer.convert_ids_to_tokens(first))
    print(f"Longest text: {max(ids.shape[1] for ids in token_ids)} tokens")

    keep = slice(None) if layers is None else layers
    out = None
    for i, (ids, last) in enumerate(zip(token_ids, lasts)):
        pooled = pooled_layers(model, ids, last)[keep]
        if out is None:
            out = np.empty((len(token_ids), *pooled.shape), dtype=np.float32)
        out[i] = pooled
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(token_ids)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="run two dummy rows")
    parser.add_argument(
        "--context", action="store_true", help="read each message after the previous one"
    )
    args = parser.parse_args()

    # Load the data first, so a missing file fails before the model download.
    messages = None if args.smoke_test else diplomacy.load()
    texts = DUMMY_TEXTS if args.smoke_test else messages["text"].tolist()
    previous = None
    if args.context:
        previous = ["", DUMMY_TEXTS[0]] if args.smoke_test else messages["previous"].tolist()
    out = CACHE.with_name("diplomacy_context") if args.context else CACHE

    tokenizer, model = load_model()
    print(f"Block {BLOCK}: model.language_model.layers[{BLOCK - 1}]")

    activations = extract(tokenizer, model, texts, LAYERS, previous)

    expected = (len(texts), len(LAYERS), model.config.text_config.hidden_size)
    assert activations.shape == expected, f"{activations.shape} != {expected}"

    print(f"Shape: {activations.shape}, dtype: {activations.dtype}")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    if args.smoke_test:
        return

    # One file per layer, so a single layer can be downloaded or loaded alone.
    out.mkdir(parents=True, exist_ok=True)
    for i, layer in enumerate(LAYERS):
        np.save(out / f"layer_{layer:02d}.npy", np.ascontiguousarray(activations[:, i]))
    messages.drop(columns=["text", "previous"]).to_parquet(out / "metadata.parquet")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
