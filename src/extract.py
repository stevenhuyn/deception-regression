"""Cache mean-pooled Ministral activations from every layer. Needs a 24 GB GPU."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from dataset import load

MODEL = "mistralai/Ministral-3-8B-Base-2512"
REVISION = "d4883f9b36aa2e5d775730d3fdba3d30de51a8ef"
BLOCK = 17  # 1-indexed, so layers[16]

CACHE = Path(__file__).parents[1] / "data" / "cache"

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


@torch.inference_mode()
def pooled_layers(model, input_ids: torch.Tensor) -> np.ndarray:
    """Return each layer's mean over tokens, shape (n_layers + 1, hidden_size).

    Index 0 is the token embeddings and index k is the output of block k, except
    the last, which transformers returns after the final RMSNorm.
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
    pooled = torch.stack([layer[0].float().mean(dim=0) for layer in hidden])
    assert pooled.isfinite().all(), "NaN or Inf in activations"
    return pooled.cpu().numpy()


def extract(tokenizer, model, texts: list[str]) -> np.ndarray:
    """Return activations of shape (n_texts, n_layers + 1, hidden_size)."""
    token_ids = [tokenize(tokenizer, text) for text in texts]

    first = token_ids[0][0].tolist()
    print("Sample 0 ids:   ", first)
    print("Sample 0 tokens:", tokenizer.convert_ids_to_tokens(first))

    return np.stack([pooled_layers(model, ids) for ids in token_ids])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="run two dummy rows")
    args = parser.parse_args()

    # Load the data first, so a missing file fails before the model download.
    statements = None if args.smoke_test else load()
    texts = DUMMY_TEXTS if args.smoke_test else statements["text"].tolist()

    tokenizer, model = load_model()
    print(f"Block {BLOCK}: model.language_model.layers[{BLOCK - 1}]")

    activations = extract(tokenizer, model, texts)

    config = model.config.text_config
    expected = (len(texts), config.num_hidden_layers + 1, config.hidden_size)
    assert activations.shape == expected, f"{activations.shape} != {expected}"

    print(f"Shape: {activations.shape}, dtype: {activations.dtype}")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    if args.smoke_test:
        return

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "activations.npz", activations=activations)
    statements.drop(columns="text").to_parquet(CACHE / "metadata.parquet")
    print(f"Saved to {CACHE}")


if __name__ == "__main__":
    main()
