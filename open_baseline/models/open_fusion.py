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


class OpenLatentDualHead(nn.Module):
    """Independent image/text attention with flattened proposition latents."""

    def __init__(self, embed_dim: int, num_diseases: int, num_propositions: int, latent_rank: int, num_heads: int = 8, query_chunk_size: int | None = None) -> None:
        super().__init__()
        if any(value <= 0 for value in (embed_dim, num_diseases, num_propositions, latent_rank, num_heads)):
            raise ValueError("embed_dim, num_diseases, num_propositions, latent_rank, and num_heads must be positive")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if query_chunk_size is not None and query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive when supplied")
        self.num_propositions, self.embed_dim, self.query_chunk_size = num_propositions, embed_dim, query_chunk_size
        self.image_attention = PropositionCrossAttention(embed_dim, num_heads)
        self.text_attention = PropositionCrossAttention(embed_dim, num_heads)
        self.image_reduce = nn.Linear(embed_dim, latent_rank)
        self.text_reduce = nn.Linear(embed_dim, latent_rank)
        self.classifier = nn.Linear(2 * num_propositions * latent_rank, num_diseases)

    def forward(self, proposition_queries: Tensor, image_memory: Tensor, text_memory: Tensor, *, text_padding_mask: Tensor | None = None, return_attention: bool = False) -> dict[str, Tensor]:
        self._validate_inputs(proposition_queries, image_memory, text_memory, text_padding_mask)
        image_latents, text_latents, image_weights, text_weights = [], [], [], []
        for queries in proposition_queries.split(self.query_chunk_size or self.num_propositions):
            image_result = self.image_attention(queries, image_memory, return_attention=return_attention)
            text_result = self.text_attention(queries, text_memory, memory_key_padding_mask=text_padding_mask, return_attention=return_attention)
            image_latent, current_image_weights = image_result if return_attention else (image_result, None)
            text_latent, current_text_weights = text_result if return_attention else (text_result, None)
            image_latents.append(image_latent); text_latents.append(text_latent)
            if return_attention:
                image_weights.append(current_image_weights); text_weights.append(current_text_weights)
        image_latent, text_latent = torch.cat(image_latents, dim=1), torch.cat(text_latents, dim=1)
        features = torch.cat((self.image_reduce(image_latent).flatten(1), self.text_reduce(text_latent).flatten(1)), dim=1)
        output = {"logits": self.classifier(features), "features": features, "image_latent": image_latent, "text_latent": text_latent}
        if return_attention:
            output["image_attention"] = torch.cat(image_weights, dim=1)
            output["text_attention"] = torch.cat(text_weights, dim=1)
        return output

    def _validate_inputs(self, proposition_queries: Tensor, image_memory: Tensor, text_memory: Tensor, text_padding_mask: Tensor | None) -> None:
        if proposition_queries.ndim != 2 or proposition_queries.shape != (self.num_propositions, self.embed_dim):
            raise ValueError("proposition_queries must have shape [num_propositions, embed_dim]")
        if image_memory.ndim != 3 or image_memory.shape[-1] != self.embed_dim:
            raise ValueError("image_memory must have shape [B, Ni, embed_dim]")
        if text_memory.ndim != 3 or text_memory.shape[-1] != self.embed_dim:
            raise ValueError("text_memory must have shape [B, Nt, embed_dim]")
        if image_memory.shape[0] != text_memory.shape[0]:
            raise ValueError("image_memory and text_memory must have the same batch size")
        if text_padding_mask is not None and (text_padding_mask.dtype != torch.bool or text_padding_mask.shape != text_memory.shape[:2]):
            raise ValueError("text_padding_mask must be a bool tensor shaped [B, Nt]")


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