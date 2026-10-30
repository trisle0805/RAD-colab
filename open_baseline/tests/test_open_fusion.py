"""Unit tests for the no-bottleneck Open Fusion head."""

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from open_baseline.models import OpenFusionHead


def test_open_fusion_shapes_and_gradients() -> None:
    batch, propositions, memory_length, dimension, diseases = 2, 5, 7, 16, 3
    head = OpenFusionHead(dimension, diseases, num_heads=8)
    queries = torch.randn(propositions, dimension)
    memory = torch.randn(batch, memory_length, dimension, requires_grad=True)

    output = head(queries, memory, return_attention=True)

    assert output["latent_proposition"].shape == (batch, propositions, dimension)
    assert output["pooled"].shape == (batch, dimension)
    assert output["logits"].shape == (batch, diseases)
    assert output["attention"].shape == (batch, propositions, memory_length)
    assert isinstance(head.classifier, nn.Linear)
    assert head.classifier.in_features == dimension
    assert head.classifier.out_features == diseases
    assert isinstance(head.cross_attention.attention, nn.MultiheadAttention)
    assert head.cross_attention.attention.num_heads == 8
    assert not any(isinstance(module, nn.Sequential) for module in head.cross_attention.modules())

    torch.nn.CrossEntropyLoss()(output["logits"], torch.tensor([0, 2])).backward()
    assert head.classifier.weight.grad is not None
    assert head.cross_attention.attention.in_proj_weight.grad is not None


def test_padding_mask_excludes_padded_text_but_not_image_tokens() -> None:
    torch.manual_seed(7)
    head = OpenFusionHead(8, 2, num_heads=8).eval()
    queries = torch.randn(3, 8)
    image_tokens = torch.randn(1, 2, 8)
    valid_text = torch.randn(1, 1, 8)
    padded_text = torch.randn(1, 2, 8)
    memory = torch.cat((image_tokens, valid_text, padded_text), dim=1)
    padding = torch.tensor([[False, False, False, True, True]])

    first = head(queries, memory, memory_padding_mask=padding, return_attention=True)
    changed_padded = memory.clone(); changed_padded[:, 3:] += 1000
    second = head(queries, changed_padded, memory_padding_mask=padding, return_attention=True)

    assert torch.allclose(first["logits"], second["logits"], atol=1e-6)
    assert torch.all(first["attention"][:, :, 3:] == 0)
    assert torch.any(first["attention"][:, :, :2] > 0)


def test_query_chunking_matches_unchunked_attention() -> None:
    torch.manual_seed(23)
    full = OpenFusionHead(16, 4, num_heads=8).eval()
    chunked = OpenFusionHead(16, 4, num_heads=8, query_chunk_size=2).eval()
    chunked.load_state_dict(full.state_dict())
    queries, memory = torch.randn(5, 16), torch.randn(2, 6, 16)
    padding = torch.tensor([[False, False, False, False, True, True], [False, False, False, True, True, True]])

    expected = full(queries, memory, memory_padding_mask=padding, return_attention=True)
    actual = chunked(queries, memory, memory_padding_mask=padding, return_attention=True)

    for key in ("latent_proposition", "pooled", "logits", "attention"):
        assert torch.allclose(expected[key], actual[key], atol=1e-6)