"""Local HuggingFace Neural Generator for zero-API-key grounded RAG synthesis."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_bench.models import Citation, RetrievedChunk


@lru_cache(maxsize=2)
def _load_local_causal_lm(model_name: str) -> tuple[Any, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    model.eval()
    return tok, model


class LocalNeuralGenerator:
    """Generate citation-grounded abstractive RAG answers via cached local SmolLM2-135M."""

    def __init__(self, model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct") -> None:
        self.model_name = model_name

    def generate(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        max_new_tokens: int = 84,
    ) -> tuple[str, list[Citation]]:
        """Synthesize a concise grounded answer citing top retrieved chunk IDs."""
        tokenizer, model = _load_local_causal_lm(self.model_name)
        top_items = retrieved[:2]
        context_block = "\n".join(f"[{r.chunk.chunk_id}] {r.chunk.text[:900]}" for r in top_items)
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer in 1-2 sentences using ONLY exact facts, SQL/commands, and numbers "
                    "from Context. End with [chunk_id]."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {query}",
            },
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"

        enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        ans = str(
            tokenizer.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        ).strip()

        if top_items and "[" not in ans:
            ans = f"{ans.rstrip('.')} [{top_items[0].chunk.chunk_id}]."

        citations = [
            Citation(
                chunk_id=r.chunk.chunk_id,
                doc_id=r.chunk.doc_id,
                heading_path=r.chunk.heading_path,
                score=r.score,
                excerpt=r.chunk.text[:220],
            )
            for r in top_items
        ]
        return ans, citations
