from __future__ import annotations

import re
from typing import Dict, Sequence


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: Dict[str, int] = {}
    ref_counts: Dict[str, int] = {}
    for tok in pred_tokens:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1
    for tok in ref_tokens:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1

    overlap = sum(min(c, ref_counts.get(tok, 0)) for tok, c in pred_counts.items())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def context_relevance(question: str, docs: Sequence[str]) -> float:
    q_terms = set(normalize_text(question).split())
    if not q_terms or not docs:
        return 0.0

    best = 0.0
    for doc in docs:
        d_terms = set(normalize_text(doc).split())
        if not d_terms:
            continue
        overlap = len(q_terms & d_terms)
        score = overlap / max(len(q_terms), 1)
        best = max(best, score)
    return best

