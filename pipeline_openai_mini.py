from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Sequence

from openai import OpenAI


class MyPipeline:
    """
    OpenAI-backed RAG pipeline.
    - Model is hard-locked to gpt-4o-mini
    - Prompt asks for direct final answer only (no reasoning text)
    """

    def __init__(
        self,
        max_context_chars: int = 5000,
        max_output_tokens: int = 120,
        retries: int = 3,
        retry_sleep_s: float = 1.5,
    ):
        self.max_context_chars = max_context_chars
        self.max_output_tokens = max_output_tokens
        self.retries = retries
        self.retry_sleep_s = retry_sleep_s

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment.")
        self.client = OpenAI(api_key=api_key)

    @staticmethod
    def _normalize(text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text.split()

    def _lexical_score(self, question: str, document: str) -> float:
        q_terms = set(self._normalize(question))
        d_terms = set(self._normalize(document))
        if not q_terms or not d_terms:
            return 0.0
        return len(q_terms & d_terms) / len(q_terms)

    def retrieve(
        self,
        question: str,
        candidate_contexts: Sequence[str],
        example: Dict[str, Any],
        top_k: int,
    ) -> List[str]:
        scored = [(self._lexical_score(question, doc), doc) for doc in candidate_contexts]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    def _build_context(self, retrieved_contexts: Sequence[str]) -> str:
        snippets: List[str] = []
        used = 0
        for i, doc in enumerate(retrieved_contexts, start=1):
            remaining = self.max_context_chars - used
            if remaining <= 0:
                break
            chunk = doc[:remaining]
            snippets.append(f"[D{i}] {chunk}")
            used += len(chunk)
        return "\n\n".join(snippets)

    def generate(
        self,
        question: str,
        retrieved_contexts: Sequence[str],
        example: Dict[str, Any],
    ) -> str:
        if not retrieved_contexts:
            return ""

        context = self._build_context(retrieved_contexts)
        messages = [
            {
                "role": "system",
                "content": (
                    "You answer questions using only provided evidence. "
                    "Return only the final answer text. "
                    "Do not include reasoning steps."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Evidence:\n{context}\n\n"
                    "Answer:"
                ),
            },
        ]

        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    temperature=0.0,
                    max_tokens=self.max_output_tokens,
                )
                content = resp.choices[0].message.content or ""
                return content.strip()
            except Exception:
                if attempt >= self.retries:
                    raise
                time.sleep(self.retry_sleep_s * attempt)

