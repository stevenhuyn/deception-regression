import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transformers import Mistral3Config, Mistral3ForConditionalGeneration

import extract


@pytest.fixture(scope="module")
def tiny_model():
    """The real architecture, shrunk and randomly initialised."""
    small = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "head_dim": 8,
    }
    config = Mistral3Config(
        text_config={
            **small,
            "model_type": "ministral3",
            "vocab_size": 100,
            "num_hidden_layers": 18,
            "num_key_value_heads": 2,
        },
        vision_config={**small, "model_type": "pixtral", "num_hidden_layers": 1},
    )
    torch.manual_seed(0)
    return Mistral3ForConditionalGeneration(config).eval()


def test_pooled_layers(tiny_model):
    input_ids = torch.tensor([[1, 5, 9, 20]])

    pooled = extract.pooled_layers(tiny_model, input_ids)
    embeddings = tiny_model.get_input_embeddings()(input_ids)[0]

    assert pooled.shape == (19, 32)
    assert pooled.dtype == np.float32
    np.testing.assert_allclose(pooled[0], embeddings.mean(dim=0).detach(), atol=1e-6)


def test_hook_catches_the_wrong_block(tiny_model):
    real = tiny_model.model.language_model.layers
    shifted = torch.nn.ModuleList([*real[1:], real[0]])
    input_ids = torch.tensor([[1, 5, 9, 20]])

    class Misaligned:
        device = tiny_model.device

        class model:
            class language_model:
                layers = shifted

        def __call__(self, *args, **kwargs):
            return tiny_model(*args, **kwargs)

    with pytest.raises(AssertionError, match="not the output of block 17"):
        extract.pooled_layers(Misaligned(), input_ids)


def test_extract_keeps_only_chosen_layers(tiny_model):
    class Tokenizer:
        bos_token_id, eos_token_id = 1, 2

        def __call__(self, text, return_tensors):
            class Out:
                input_ids = torch.tensor([[1, *(5 + len(w) for w in text.split())]])
            return Out()

        def convert_ids_to_tokens(self, ids):
            return [str(i) for i in ids]

    texts = ["one two", "three four five"]
    every = extract.extract(Tokenizer(), tiny_model, texts)
    some = extract.extract(Tokenizer(), tiny_model, texts, [4, 17])

    assert every.shape == (2, 19, 32)
    np.testing.assert_array_equal(some, every[:, [4, 17]])


def test_context_pools_only_the_message(tiny_model):
    class Tokenizer:
        bos_token_id, eos_token_id = 1, 2

        def __call__(self, text, add_special_tokens=True, return_tensors=None):
            ids = [5 + len(w) for w in text.split()]

            class Out:
                input_ids = ids

            return Out()

    ids, last = extract.tokenize_with_context(Tokenizer(), "hello there", "one two three")
    assert ids[0, 0] == 1 and last == 3

    full = tiny_model(ids, output_hidden_states=True).hidden_states
    pooled = extract.pooled_layers(tiny_model, ids, last)
    np.testing.assert_allclose(pooled[17], full[17][0, -3:].mean(dim=0).detach(), atol=1e-5)


def test_dialog_spans_cover_exactly_each_message(tiny_model):
    from diplomacy import Segment

    class Tokenizer:
        bos_token_id, eos_token_id = 1, 2

        def __call__(self, text, add_special_tokens=True, return_tensors=None):
            ids = [5 + len(w) for w in text.split()] or [3]

            class Out:
                input_ids = ids

            return Out()

    segments = [
        Segment("", "results here"),
        Segment("Germany: ", "one two three", row=4),
        Segment("Italy: ", "four", row=1),
    ]
    ids, spans = extract.tokenize_segments(Tokenizer(), segments)

    # BOS, results (2), "Germany:" (1), text (3), "\n\n" (1), "Italy:" (1), text (1), "\n\n" (1)
    assert ids.shape[1] == 11
    assert spans == [(4, 4, 7), (1, 9, 10)]

    full = tiny_model(ids, output_hidden_states=True).hidden_states
    pooled = extract.pooled_spans(tiny_model, ids, spans, [4, 17])
    np.testing.assert_allclose(pooled[0, 1], full[17][0, 4:7].mean(dim=0).detach(), atol=1e-5)
    np.testing.assert_allclose(pooled[1, 0], full[4][0, 9:10].mean(dim=0).detach(), atol=1e-5)
