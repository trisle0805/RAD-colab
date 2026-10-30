"""Encoder policy and frozen-query tests for the K34 Open Baseline."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from open_baseline.models import OpenFusionModel


class _ImageEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def res_features(self, images):
        return images.mean(dim=1, keepdim=True).mean(dim=(-2, -1), keepdim=True).expand(-1, 2048, 2, 2) * self.scale


class _BertModel(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(32, dimension)
        self.encoder = _Encoder(dimension)
        self.pooler = nn.Linear(dimension, dimension)

    def forward(self, input_ids, attention_mask):
        values = self.embeddings(input_ids)
        for layer in self.encoder.layer:
            values = layer(values).relu()
        return SimpleNamespace(last_hidden_state=values)


class _Encoder(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList([nn.Linear(dimension, dimension) for _ in range(12)])


class _TextEncoder(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.bert_model = _BertModel(dimension)


def _tokenize(captions):
    return {
        "input_ids": torch.tensor([[1, 2, 3] for _ in captions]),
        "attention_mask": torch.tensor([[1, 1, 0] for _ in captions]),
    }


def test_open_model_freezes_queries_image_and_bert_policy() -> None:
    model = OpenFusionModel(
        image_encoder=_ImageEncoder(), text_encoder=_TextEncoder(8),
        query_descriptions=("canonical proposition one", "canonical proposition two"),
        query_tokenizer=_tokenize, embed_dim=8, num_diseases=3, num_heads=8,
    )
    model.train()
    output = model(torch.randn(2, 3, 4, 4), _tokenize(["one", "two"]))
    loss = nn.CrossEntropyLoss()(output["logits"], torch.tensor([0, 2]))
    loss.backward()

    assert model.proposition_queries.requires_grad is False
    assert model.proposition_queries.grad is None
    assert all(parameter.requires_grad is False for parameter in model.image_encoder.parameters())
    assert model.image_projection.weight.requires_grad
    layers = model.text_encoder.bert_model.encoder.layer
    assert all(not parameter.requires_grad for layer in layers[:10] for parameter in layer.parameters())
    assert all(parameter.requires_grad for layer in layers[10:] for parameter in layer.parameters())
    assert model.image_projection.weight.grad is not None
    assert model.fusion.classifier.weight.grad is not None
    assert all(parameter.grad is None for parameter in model.image_encoder.parameters())
    assert all(parameter.grad is None for layer in layers[:10] for parameter in layer.parameters())
    assert any(parameter.grad is not None for layer in layers[10:] for parameter in layer.parameters())
