#!/usr/bin/env python3
"""
Minimal RAGBench evaluator with pluggable pipeline hooks.

Usage:
  python eval_ragbench.py --component covidqa --split test --limit 100
  python eval_ragbench.py --component hotpotqa --pipeline my_pipeline:MyPipeline
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
from dataclasses import dataclass
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import load_dataset
from tqdm import tqdm


QUESTION_CANDIDATES = [
    "question",
    "query",
    "input",
    "prompt",
]

ANSWER_CANDIDATES = [
    "answers",
    "answer",
    "response",
    "reference",
    "references",
    "ground_truth",
    "ground_truths",
    "target",
    "output",
]

CONTEXT_CANDIDATES = [
    "contexts",
    "context",
    "passages",
    "documents",
    "docs",
    "corpus",
]

GOLD_CONTEXT_CANDIDATES = [
    "gold_contexts",
    "gold_passages",
    "supporting_passages",
    "relevant_passages",
    "ground_truth_contexts",
]


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: Dict[str, int] = {}
    ref_counts: Dict[str, int] = {}
    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1

    overlap = 0
    for token, count in pred_counts.items():
        overlap += min(count, ref_counts.get(token, 0))
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def choose_field(example: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        if key in example:
            return key

    lowered = {k.lower(): k for k in example.keys()}
    for key in candidates:
        if key in lowered:
            return lowered[key]

    for actual in example.keys():
        actual_l = actual.lower()
        if any(c in actual_l for c in candidates):
            return actual
    return None


def as_text_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        for key in ("text", "content", "passage", "answer"):
            if key in value:
                return as_text_list(value[key])
        return [json.dumps(value, ensure_ascii=False)]
    if isinstance(value, (list, tuple)):
        out: List[str] = []
        for item in value:
            out.extend(as_text_list(item))
        return [x for x in out if x]
    return [str(value)]


def best_score(prediction: str, references: Sequence[str]) -> Tuple[float, float]:
    if not references:
        return 0.0, 0.0
    em = max(exact_match(prediction, ref) for ref in references)
    f1 = max(token_f1(prediction, ref) for ref in references)
    return em, f1


def retrieval_hit(retrieved: Sequence[str], gold_contexts: Sequence[str]) -> Optional[float]:
    if not gold_contexts:
        return None
    norm_retrieved = [normalize_text(x) for x in retrieved if x]
    norm_gold = [normalize_text(x) for x in gold_contexts if x]
    if not norm_retrieved:
        return 0.0
    for g in norm_gold:
        for r in norm_retrieved:
            if g and r and (g in r or r in g):
                return 1.0
    return 0.0


class DefaultPipeline:
    """
    Placeholder baseline:
      - retrieval: top-k from provided candidate contexts
      - generation: returns first retrieved context
    Replace with your own class via --pipeline module:ClassName
    """

    def retrieve(
        self,
        question: str,
        candidate_contexts: Sequence[str],
        example: Dict[str, Any],
        top_k: int,
    ) -> List[str]:
        return list(candidate_contexts[:top_k])

    def generate(
        self,
        question: str,
        retrieved_contexts: Sequence[str],
        example: Dict[str, Any],
    ) -> str:
        if not retrieved_contexts:
            return ""
        return retrieved_contexts[0]


def load_pipeline(path: Optional[str]) -> Any:
    if not path:
        return DefaultPipeline()
    module_name, class_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls()


@dataclass
class EvalConfig:
    component: str
    split: str
    limit: Optional[int]
    top_k: int
    output_jsonl: str
    question_field: Optional[str] = None
    answer_field: Optional[str] = None
    context_field: Optional[str] = None
    gold_context_field: Optional[str] = None


def run_eval(config: EvalConfig, pipeline: Any) -> Dict[str, Any]:
    ds = load_dataset("galileo-ai/ragbench", config.component)
    if config.split not in ds:
        available = ", ".join(ds.keys())
        raise ValueError(f"Split '{config.split}' not found. Available: {available}")

    split_ds = ds[config.split]
    if config.limit:
        split_ds = split_ds.select(range(min(config.limit, len(split_ds))))

    if len(split_ds) == 0:
        raise ValueError("No examples to evaluate.")

    first = split_ds[0]
    question_field = config.question_field or choose_field(first, QUESTION_CANDIDATES)
    answer_field = config.answer_field or choose_field(first, ANSWER_CANDIDATES)
    context_field = config.context_field or choose_field(first, CONTEXT_CANDIDATES)
    gold_context_field = config.gold_context_field or choose_field(first, GOLD_CONTEXT_CANDIDATES)

    if not question_field or not answer_field:
        keys = ", ".join(first.keys())
        raise ValueError(
            "Could not infer required fields. "
            f"Need question+answer fields. Available keys: {keys}"
        )

    rows: List[Dict[str, Any]] = []
    em_scores: List[float] = []
    f1_scores: List[float] = []
    hit_scores: List[float] = []

    for idx, ex in enumerate(tqdm(split_ds, desc=f"Evaluating {config.component}/{config.split}")):
        question = str(ex.get(question_field, ""))
        example_id = str(ex.get("id", idx))
        gold_answers = as_text_list(ex.get(answer_field))
        candidate_contexts = as_text_list(ex.get(context_field)) if context_field else []
        gold_contexts = as_text_list(ex.get(gold_context_field)) if gold_context_field else []

        retrieved = pipeline.retrieve(question, candidate_contexts, ex, config.top_k)
        prediction = pipeline.generate(question, retrieved, ex)
        em, f1 = best_score(prediction, gold_answers)
        hit = retrieval_hit(retrieved, gold_contexts)

        em_scores.append(em)
        f1_scores.append(f1)
        if hit is not None:
            hit_scores.append(hit)

        row = {
            "idx": idx,
            "example_id": example_id,
            "question": question,
            "gold_answers": gold_answers,
            "prediction": prediction,
            "retrieved_contexts": list(retrieved),
            "exact_match": em,
            "f1": f1,
        }
        if hit is not None:
            row["retrieval_hit_at_k"] = hit
        rows.append(row)

    with open(config.output_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics: Dict[str, Any] = {
        "component": config.component,
        "split": config.split,
        "n": len(rows),
        "question_field": question_field,
        "answer_field": answer_field,
        "context_field": context_field,
        "gold_context_field": gold_context_field,
        "top_k": config.top_k,
        "exact_match": mean(em_scores) if em_scores else 0.0,
        "f1": mean(f1_scores) if f1_scores else 0.0,
        "predictions_path": config.output_jsonl,
    }
    if hit_scores:
        metrics["retrieval_hit_at_k"] = mean(hit_scores)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a RAG pipeline on RAGBench")
    parser.add_argument("--component", required=True, help="RAGBench component name, e.g. covidqa")
    parser.add_argument("--split", default="test", help="Dataset split: train|validation|test")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of examples")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieved contexts")
    parser.add_argument(
        "--pipeline",
        default=None,
        help="Custom pipeline in module:ClassName format (must implement retrieve/generate)",
    )
    parser.add_argument(
        "--output-jsonl",
        default="ragbench_predictions.jsonl",
        help="Where per-example outputs are written",
    )
    parser.add_argument("--question-field", default=None, help="Override detected question field")
    parser.add_argument("--answer-field", default=None, help="Override detected answer field")
    parser.add_argument("--context-field", default=None, help="Override detected context field")
    parser.add_argument(
        "--gold-context-field",
        default=None,
        help="Override detected gold-context field",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = load_pipeline(args.pipeline)
    metrics = run_eval(
        EvalConfig(
            component=args.component,
            split=args.split,
            limit=args.limit,
            top_k=args.top_k,
            output_jsonl=args.output_jsonl,
            question_field=args.question_field,
            answer_field=args.answer_field,
            context_field=args.context_field,
            gold_context_field=args.gold_context_field,
        ),
        pipeline,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
