"""Knowledge-guided multimodal fusion without a proposition-score bottleneck.

K34 Open Baseline uses frozen clinical proposition embeddings as queries over
concatenated image and text patient representations.  It directly pools latent
proposition contexts for diagnosis rather than creating scalar evidence scores.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from proposition.engine.text_encoder_adaptation import (
    configure_text_encoder_adaptation,
    enforce_text_encoder_modes,
)
from proposition.models.cross_attention import PropositionCrossAttention


class OpenFusionHead(nn.Module):
    """One MHA cross-attention layer, proposition mean pooling, and linear logits."""

    def __init__(self, embed_dim: int, num_diseases: int, num_heads: int = 8, query_chunk_size: int | None = None) -> None:
        super().__init__()
        if embed_dim <= 0 or num_diseases <= 0:
            raise ValueError("embed_dim and num_diseases must be positive")
        if query_chunk_size is not None and query_chunk_size < 1:
            raise ValueError("query_chunk_size must be positive when supplied")
        self.cross_attention = PropositionCrossAttention(embed_dim, num_heads)
        self.classifier = nn.Linear(embed_dim, num_diseases)
        self.query_chunk_size = query_chunk_size

    def forward(
        self,
        proposition_queries: Tensor,
        patient_memory: Tensor,
        *,
        memory_padding_mask: Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, Tensor]:
        chunks = proposition_queries.split(self.query_chunk_size or proposition_queries.shape[0])
        latent_chunks, attention_chunks = [], []
        for chunk in chunks:
            result = self.cross_attention(chunk, patient_memory, memory_key_padding_mask=memory_padding_mask, return_attention=return_attention)
            latent, attention = result if return_attention else (result, None)
            latent_chunks.append(latent)
            if attention is not None:
                attention_chunks.append(attention)
        latent_proposition = torch.cat(latent_chunks, dim=1)
        attention = torch.cat(attention_chunks, dim=1) if attention_chunks else None
        pooled = latent_proposition.mean(dim=1)
        output = {
            "logits": self.classifier(pooled),
            "latent_proposition": latent_proposition,
            "pooled": pooled,
        }
        if attention is not None:
            output["attention"] = attention
        return output


class OpenFusionModel(nn.Module):
    """End-to-end K34 Open Baseline with frozen proposition query cache.

    ``query_descriptions`` must contain canonical descriptions only, in the
    caller's deterministic proposition order. Query construction intentionally
    applies no projection, centering, or learnable query embedding.
    """

    def __init__(
        self,
        *,
        image_encoder: nn.Module,
        text_encoder: nn.Module,
        query_descriptions: Sequence[str],
        query_tokenizer: Callable[[Sequence[str]], Mapping[str, Tensor]],
        embed_dim: int,
        num_diseases: int,
        num_heads: int = 8,
        query_chunk_size: int | None = None,
    ) -> None:
        super().__init__()
        if not query_descriptions or any(not value for value in query_descriptions):
            raise ValueError("query_descriptions must contain non-empty canonical descriptions")
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.query_descriptions = tuple(query_descriptions)
        self.query_tokenizer = query_tokenizer
        self.image_projection = nn.Linear(2048, embed_dim)
        self.fusion = OpenFusionHead(embed_dim, num_diseases, num_heads, query_chunk_size)
        self.register_buffer("proposition_queries", torch.empty(0, embed_dim), persistent=True)

        self._freeze_module(self.image_encoder)
        self._freeze_module(self.text_encoder)
        self.refresh_proposition_queries()
        self._adapted_bert_layers = configure_text_encoder_adaptation(self.text_encoder, "last2")

    @staticmethod
    def _freeze_module(module: nn.Module) -> None:
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _sequence_features(output: Any) -> Tensor:
        if hasattr(output, "last_hidden_state"):
            output = output.last_hidden_state
        if not isinstance(output, Tensor) or output.ndim != 3:
            raise ValueError("encoder must produce sequence features shaped [B, L, D]")
        return output

    def _encode_text(self, tokens: Mapping[str, Tensor]) -> Any:
        bert_model = getattr(self.text_encoder, "bert_model", None)
        if bert_model is None:
            raise ValueError("text_encoder must expose raw BioClinicalBERT as .bert_model")
        return bert_model(**tokens)

    @torch.no_grad()
    def refresh_proposition_queries(self) -> None:
        """Encode CLS proposition queries once before enabling BERT adaptation."""
        tokens = self.query_tokenizer(self.query_descriptions)
        device = next(self.text_encoder.parameters()).device
        encoded = self._sequence_features(self._encode_text({key: value.to(device) for key, value in tokens.items()}))
        if encoded.shape[-1] != self.image_projection.out_features:
            raise ValueError("ClinicalBERT hidden size must equal embed_dim; projections are forbidden")
        self.proposition_queries = encoded[:, 0, :].detach()

    def train(self, mode: bool = True) -> "OpenFusionModel":
        super().train(mode)
        self.image_encoder.eval()
        enforce_text_encoder_modes(self.text_encoder, self._adapted_bert_layers, mode)
        return self

    def _image_tokens(self, images: Tensor) -> Tensor:
        res_features = getattr(self.image_encoder, "res_features", None)
        if res_features is None:
            raise ValueError("image_encoder must expose ModelRes.res_features")
        with torch.no_grad():
            features = res_features(images)
        if features.ndim != 4 or features.shape[1] != 2048:
            raise ValueError("res_features must produce [B, 2048, H, W]")
        return self.image_projection(features.flatten(2).transpose(1, 2))

    def forward(
        self,
        images: Tensor,
        caption_tokens: Mapping[str, Tensor],
        *,
        return_attention: bool = False,
    ) -> dict[str, Tensor]:
        image_tokens = self._image_tokens(images)
        text_tokens = self._sequence_features(self._encode_text(caption_tokens))
        if text_tokens.shape[-1] != image_tokens.shape[-1]:
            raise ValueError("image and text token dimensions must equal embed_dim")
        text_mask = caption_tokens.get("attention_mask")
        if text_mask is None:
            raise ValueError("caption_tokens must include attention_mask for padding safety")
        text_padding = ~text_mask.to(device=text_tokens.device, dtype=torch.bool)
        image_padding = torch.zeros(
            (image_tokens.shape[0], image_tokens.shape[1]), device=text_tokens.device, dtype=torch.bool
        )
        output = self.fusion(
            self.proposition_queries.to(image_tokens.device),
            torch.cat((image_tokens, text_tokens), dim=1),
            memory_padding_mask=torch.cat((image_padding, text_padding), dim=1),
            return_attention=return_attention,
        )
        output["image_tokens"] = image_tokens
        output["text_tokens"] = text_tokens
        return output