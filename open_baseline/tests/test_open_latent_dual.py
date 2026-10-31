"""Tests for the Open dual-branch per-proposition latent head."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from open_baseline.models import OpenLatentDualHead


@pytest.fixture
def inputs():
    torch.manual_seed(7)
    return (
        torch.randn(5, 16),
        torch.randn(2, 4, 16),
        torch.randn(2, 6, 16),
        torch.tensor([[False, False, False, False, True, True], [False, False, False, True, True, True]]),
    )


@pytest.mark.parametrize("latent_rank", [1, 4])
def test_output_shapes(latent_rank, inputs):
    queries, image_memory, text_memory, text_mask = inputs
    head = OpenLatentDualHead(16, 3, 5, latent_rank)
    output = head(queries, image_memory, text_memory, text_padding_mask=text_mask, return_attention=True)
    assert output["logits"].shape == (2, 3)
    assert output["features"].shape == (2, 2 * 5 * latent_rank)
    assert output["image_latent"].shape == output["text_latent"].shape == (2, 5, 16)
    assert output["image_attention"].shape == (2, 5, 4)
    assert output["text_attention"].shape == (2, 5, 6)
    assert head.classifier.in_features == 2 * 5 * latent_rank


def test_branches_are_independent(inputs):
    queries, image_memory, text_memory, text_mask = inputs
    head = OpenLatentDualHead(16, 3, 5, 2).eval()
    baseline = head(queries, image_memory, text_memory, text_padding_mask=text_mask)
    changed_text = head(queries, image_memory, text_memory + 1, text_padding_mask=text_mask)
    changed_image = head(queries, image_memory + 1, text_memory, text_padding_mask=text_mask)
    assert torch.allclose(baseline["image_latent"], changed_text["image_latent"])
    assert torch.allclose(baseline["text_latent"], changed_image["text_latent"])


def test_text_padding_is_excluded(inputs):
    queries, image_memory, text_memory, text_mask = inputs
    head = OpenLatentDualHead(16, 3, 5, 2).eval()
    baseline = head(queries, image_memory, text_memory, text_padding_mask=text_mask, return_attention=True)
    changed_memory = text_memory + text_mask.unsqueeze(-1) * 1000
    changed = head(queries, image_memory, changed_memory, text_padding_mask=text_mask, return_attention=True)
    assert torch.allclose(baseline["logits"], changed["logits"], atol=1e-6)
    assert torch.equal(baseline["text_attention"].masked_select(text_mask.unsqueeze(1)), torch.zeros_like(baseline["text_attention"].masked_select(text_mask.unsqueeze(1))))


def test_query_chunking_matches_unchunked(inputs):
    queries, image_memory, text_memory, text_mask = inputs
    full = OpenLatentDualHead(16, 3, 5, 4).eval()
    chunked = OpenLatentDualHead(16, 3, 5, 4, query_chunk_size=2).eval()
    chunked.load_state_dict(full.state_dict())
    expected = full(queries, image_memory, text_memory, text_padding_mask=text_mask, return_attention=True)
    actual = chunked(queries, image_memory, text_memory, text_padding_mask=text_mask, return_attention=True)
    for key in expected:
        assert torch.allclose(expected[key], actual[key], atol=1e-6)


def test_feature_order_and_backward(inputs):
    queries, image_memory, text_memory, text_mask = inputs
    head = OpenLatentDualHead(16, 3, 5, 4)
    output = head(queries, image_memory, text_memory, text_padding_mask=text_mask)
    split = 5 * 4
    assert torch.allclose(output["features"][:, :split], head.image_reduce(output["image_latent"]).flatten(1))
    assert torch.allclose(output["features"][:, split:], head.text_reduce(output["text_latent"]).flatten(1))
    F.cross_entropy(output["logits"], torch.tensor([0, 2])).backward()
    for module in (head.image_attention, head.text_attention, head.image_reduce, head.text_reduce, head.classifier):
        assert any(parameter.grad is not None for parameter in module.parameters())


def test_invalid_proposition_count_and_no_sequential(inputs):
    head = OpenLatentDualHead(16, 3, 5, 1)
    with pytest.raises(ValueError, match="proposition_queries"):
        head(torch.randn(4, 16), torch.randn(2, 3, 16), torch.randn(2, 3, 16))
    assert not any(isinstance(module, nn.Sequential) for module in head.modules())
