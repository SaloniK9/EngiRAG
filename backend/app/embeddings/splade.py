from collections.abc import Callable
from typing import Any

from app.embeddings.base import BaseEmbedder, EmbeddingUnavailableError, SparseVector

_SPLADE_CACHE: dict[str, tuple[Any, Any]] = {}


class SPLADEEmbedder(BaseEmbedder):
    """Learned sparse term-weight embedder (e.g. naver/splade-cocondenser-ensembledistil)."""

    embedding_type = "sparse"
    dimensions = None
    supports_matryoshka = False
    allowed_dimensions = None

    def __init__(
        self,
        model_id: str = "naver/splade-cocondenser-ensembledistil",
        *,
        target_dimensions: int | None = None,
        encode_fn: Callable[[list[str]], list[SparseVector]] | None = None,
    ) -> None:
        if target_dimensions is not None:
            raise ValueError(
                f"Sparse embedding model '{model_id}' does not support target_dimensions."
            )
        self.model_id = model_id
        self._encode_fn = encode_fn

    def _get_tokenizer_and_model(self) -> tuple[Any, Any, Any]:
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as error:
            raise EmbeddingUnavailableError(
                f"Sparse model '{self.model_id}' requires 'torch' and 'transformers'. "
                "Install both packages to enable SPLADE embeddings."
            ) from error

        if self.model_id not in _SPLADE_CACHE:
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                model = AutoModelForMaskedLM.from_pretrained(self.model_id)
                model.eval()
            except Exception as error:
                raise EmbeddingUnavailableError(
                    f"Failed to load SPLADE model '{self.model_id}': {error}"
                ) from error
            _SPLADE_CACHE[self.model_id] = (tokenizer, model)

        tokenizer, model = _SPLADE_CACHE[self.model_id]
        return torch, tokenizer, model

    def embed_texts(self, texts: list[str]) -> list[SparseVector]:
        if not texts:
            return []
        if self._encode_fn is not None:
            try:
                return self._encode_fn(texts)
            except EmbeddingUnavailableError:
                raise
            except Exception as error:
                raise EmbeddingUnavailableError(
                    f"SPLADE encoding failed for '{self.model_id}': {error}"
                ) from error

        torch, tokenizer, model = self._get_tokenizer_and_model()
        try:
            tokens = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**tokens).logits
                relu_log = torch.log1p(torch.relu(logits))
                mask = tokens["attention_mask"].unsqueeze(-1)
                splade_vectors = torch.max(relu_log * mask, dim=1).values
        except Exception as error:
            raise EmbeddingUnavailableError(
                f"SPLADE inference failed for '{self.model_id}': {error}"
            ) from error

        vocab = tokenizer.get_vocab()
        id_to_token = {index: token for token, index in vocab.items()}
        results: list[SparseVector] = []
        for row in splade_vectors:
            nonzero_indices = torch.nonzero(row, as_tuple=False).squeeze(-1).tolist()
            if isinstance(nonzero_indices, int):
                nonzero_indices = [nonzero_indices]
            weights: SparseVector = {}
            for token_idx in nonzero_indices:
                term = id_to_token.get(int(token_idx))
                if term:
                    weights[term] = float(row[int(token_idx)].item())
            results.append(weights)
        return results
