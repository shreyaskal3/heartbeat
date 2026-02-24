from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence


class MyPipeline:
    """
    Replace this with your real RAG architecture.

    Required methods:
      - retrieve(question, candidate_contexts, example, top_k) -> list[str]
      - generate(question, retrieved_contexts, example) -> str
    """

    def __init__(self, max_context_chars: int = 6000):
        self.max_context_chars = max_context_chars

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

    def generate(
        self,
        question: str,
        retrieved_contexts: Sequence[str],
        example: Dict[str, Any],
    ) -> str:
        if not retrieved_contexts:
            return ""

        used = 0
        snippets: List[str] = []
        for i, doc in enumerate(retrieved_contexts, start=1):
            remaining = self.max_context_chars - used
            if remaining <= 0:
                break
            chunk = doc[:remaining]
            snippets.append(f"[D{i}] {chunk}")
            used += len(chunk)

        context_block = "\n".join(snippets)
        return (
            "Answer (extractive placeholder):\n"
            f"Question: {question}\n"
            "Evidence:\n"
            f"{context_block}"
        )
