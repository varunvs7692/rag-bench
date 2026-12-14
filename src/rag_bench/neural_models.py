"""Real HuggingFace neural Bi-Encoder (BGE) and Cross-Encoder (MS-MARCO) models."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from rag_bench.models import RetrievedChunk


class HuggingFaceBiEncoder:
    """Dense semantic embedder powered by pretrained HuggingFace transformer weights."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        batch_size: int = 16,
        use_query_prefix: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.use_query_prefix = (
            ("bge" in model_name.lower())
            if use_query_prefix is None
            else use_query_prefix
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    @torch.inference_mode()
    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float64)
        batches: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            outputs = self.model(**encoded)
            # BGE uses normalized CLS representation (index 0)
            cls_emb = outputs.last_hidden_state[:, 0, :]
            normed = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
            batches.append(normed.cpu().numpy().astype(np.float64))
        return np.vstack(batches)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Encode corpus passages into L2-normalized dense embeddings."""
        return self._encode(texts)

    def transform_incremental(self, texts: list[str]) -> np.ndarray:
        """Encode new passages in O(delta) without re-encoding existing vectors."""
        return self._encode(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode query with BGE retrieval instruction prefix."""
        prefixed = f"{self.query_prefix}{query}" if self.use_query_prefix else query
        mat = self._encode([prefixed])
        return np.asarray(mat[0], dtype=np.float64)


class HuggingFaceCrossEncoder:
    """Two-stage neural Cross-Encoder reranker scoring `(query, chunk)` pairs jointly."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

    @torch.inference_mode()
    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Compute raw CrossEncoder relevance logits for `(text_a, text_b)` pairs."""
        scores: list[float] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            encoded = self.tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            logits = self.model(**encoded).logits.squeeze(-1)
            if logits.ndim == 0:
                scores.append(float(logits.item()))
            else:
                scores.extend(float(v) for v in logits.cpu().tolist())
        return scores

    @torch.inference_mode()
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score every `(query, chunk)` pair jointly and return top-k reranked chunks."""
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.score_pairs(pairs)

        reranked = [
            c.model_copy(
                update={
                    "score": round(float(1.0 / (1.0 + np.exp(-sc))), 5),
                    "rerank_score": round(sc, 4),
                }
            )
            for c, sc in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda x: -x.rerank_score)
        return reranked[:top_k]


class NeuralColBERTEncoder:
    """Transformer token-level late-interaction ColBERT MaxSim retriever using BGE hidden states."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        max_length: int = 128,
        batch_size: int = 16,
        bi_encoder: HuggingFaceBiEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        if bi_encoder is not None:
            self.tokenizer = bi_encoder.tokenizer
            self.model = bi_encoder.model
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
        self._doc_token_embs: list[np.ndarray] = []
        self._doc_cache: dict[int, np.ndarray] = {}

    @torch.inference_mode()
    def _encode_tokens(self, texts: list[str]) -> list[np.ndarray]:
        mats: list[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            out = self.model(**enc).last_hidden_state
            normed = torch.nn.functional.normalize(out, p=2, dim=-1)
            mask = enc["attention_mask"]
            for row_idx in range(len(batch)):
                valid_len = int(mask[row_idx].sum().item())
                mat = normed[row_idx, :valid_len, :].cpu().numpy().astype(np.float32)
                mats.append(mat)
        return mats

    def index_chunks(self, texts: list[str]) -> None:
        """Precompute L2-normalized contextual token matrices for every chunk."""
        self._doc_token_embs = self._encode_tokens(texts)
        for idx, mat in enumerate(self._doc_token_embs):
            self._doc_cache[idx] = mat

    def score_candidates(
        self,
        query: str,
        candidate_indices: list[int],
        texts: list[str] | None = None,
    ) -> dict[int, float]:
        """Compute exact ColBERT SumMaxSim(Q, D), lazily caching unseen candidates if needed."""
        missing = [
            idx
            for idx in candidate_indices
            if idx not in self._doc_cache and idx >= len(self._doc_token_embs)
        ]
        if missing and texts is not None:
            encoded = self._encode_tokens([texts[idx] for idx in missing])
            for idx, mat in zip(missing, encoded, strict=True):
                self._doc_cache[idx] = mat

        q_mat = self._encode_tokens(
            [f"Represent this sentence for searching relevant passages: {query}"]
        )[0]
        scores: dict[int, float] = {}
        for idx in candidate_indices:
            d_mat = self._doc_cache[idx] if idx in self._doc_cache else self._doc_token_embs[idx]
            sim_mat = q_mat @ d_mat.T  # (|Q|, |D|)
            scores[idx] = float(sim_mat.max(axis=1).sum())
        return scores


class HuggingFaceNLIJudge:
    """True 3-class NLI faithfulness judge (contradiction / entailment / neutral)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self._label_idx = self._resolve_label_indices()

    def _resolve_label_indices(self) -> dict[str, int]:
        raw = getattr(self.model.config, "id2label", {}) or {}
        mapping: dict[str, int] = {"contradiction": 0, "entailment": 1, "neutral": 2}
        for k, v in raw.items():
            idx = int(k)
            lbl = str(v).lower()
            if "entail" in lbl:
                mapping["entailment"] = idx
            elif "contra" in lbl:
                mapping["contradiction"] = idx
            elif "neut" in lbl:
                mapping["neutral"] = idx
        return mapping

    @torch.inference_mode()
    def score_entailment(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Return `{entailment, contradiction, neutral}` probs for `(premise, hypothesis)`."""
        if not pairs:
            return []
        results: list[dict[str, float]] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            encoded = self.tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            logits = self.model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row in probs:
                results.append(
                    {
                        "entailment": round(float(row[self._label_idx["entailment"]]), 4),
                        "contradiction": round(float(row[self._label_idx["contradiction"]]), 4),
                        "neutral": round(float(row[self._label_idx["neutral"]]), 4),
                    }
                )
        return results


@lru_cache(maxsize=4)
def get_bi_encoder(model_name: str = "BAAI/bge-small-en-v1.5") -> HuggingFaceBiEncoder:
    """Return process-cached Bi-Encoder instance."""
    return HuggingFaceBiEncoder(model_name=model_name)


@lru_cache(maxsize=4)
def get_cross_encoder(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> HuggingFaceCrossEncoder:
    """Return process-cached Cross-Encoder instance."""
    return HuggingFaceCrossEncoder(model_name=model_name)


@lru_cache(maxsize=4)
def get_nli_judge(
    model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
) -> HuggingFaceNLIJudge:
    """Return process-cached 3-class DeBERTa NLI judge instance."""
    return HuggingFaceNLIJudge(model_name=model_name)
