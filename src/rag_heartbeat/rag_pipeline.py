from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from .config import RagConfig
from .metrics import normalize_text


@dataclass
class RagInputs:
    question: str
    documents: List[str]
    user_profile: str


def rewrite_query(question: str, user_profile: str, enabled: bool) -> str:
    if not enabled or not user_profile.strip():
        return question
    return f"{question}\nUser profile: {user_profile}"


def lexical_score(query: str, doc: str) -> float:
    q_terms = set(normalize_text(query).split())
    d_terms = set(normalize_text(doc).split())
    if not q_terms or not d_terms:
        return 0.0
    return len(q_terms & d_terms) / len(q_terms)


def select_top_docs(query: str, docs: Sequence[str], top_k: int) -> List[str]:
    scored = [(lexical_score(query, doc), doc) for doc in docs]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


def extractive_answer(question: str, docs: Sequence[str], max_context_chars: int) -> str:
    if not docs:
        return ""
    snippets: List[str] = []
    used = 0
    for doc in docs:
        remaining = max_context_chars - used
        if remaining <= 0:
            break
        chunk = doc[:remaining]
        snippets.append(chunk)
        used += len(chunk)
    merged = " ".join(snippets)
    return f"{question}\n{merged[:max_context_chars]}"


class HeartbeatPipeline:
    def __init__(self, cfg: RagConfig):
        self.cfg = cfg

    def run(self, inp: RagInputs) -> Tuple[str, List[str], str]:
        rewritten = rewrite_query(inp.question, inp.user_profile, self.cfg.enable_query_rewrite)
        chosen_docs = select_top_docs(rewritten, inp.documents, self.cfg.top_k_docs)
        answer = extractive_answer(inp.question, chosen_docs, self.cfg.max_context_chars)
        return answer, chosen_docs, rewritten

