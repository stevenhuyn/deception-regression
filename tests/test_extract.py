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
