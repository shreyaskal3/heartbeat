#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Dict, List


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def token_f1(a: str, b: str) -> float:
    at = normalize_text(a).split()
    bt = normalize_text(b).split()
    if not at and not bt:
        return 1.0
    if not at or not bt:
        return 0.0

    ac: Dict[str, int] = {}
    bc: Dict[str, int] = {}
    for t in at:
        ac[t] = ac.get(t, 0) + 1
    for t in bt:
        bc[t] = bc.get(t, 0) + 1

    overlap = 0
    for t, c in ac.items():
        overlap += min(c, bc.get(t, 0))
    if overlap == 0:
        return 0.0
    p = overlap / len(at)
    r = overlap / len(bt)
    return 2 * p * r / (p + r)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze prediction artifacts for retrieval/generation diagnostics.")
    parser.add_argument("--predictions", required=True, help="Path to ragbench predictions JSONL.")
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional output file for summary JSON (defaults near input).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = Path(args.predictions)
    rows: List[Dict[str, object]] = []
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise ValueError("No prediction rows found.")

    answer_in_context: List[float] = []
    best_chunk_overlap: List[float] = []
    context_chars: List[int] = []
    unique_chunk_ratio: List[float] = []
    answer_len: List[int] = []

    for row in rows:
        gold_answers = row.get("gold_answers", [])
        if isinstance(gold_answers, list):
            gold = str(gold_answers[0]) if gold_answers else ""
        else:
            gold = str(gold_answers)

        pred = str(row.get("prediction", ""))
        retrieved = row.get("retrieved_contexts", [])
        if not isinstance(retrieved, list):
            retrieved = []
        retrieved_text = [str(x) for x in retrieved]

        ngold = normalize_text(gold)
        in_ctx = 0.0
        if ngold:
            for ctx in retrieved_text:
                if ngold and ngold in normalize_text(ctx):
                    in_ctx = 1.0
                    break
        answer_in_context.append(in_ctx)

        if retrieved_text and gold:
            best = max(token_f1(ctx, gold) for ctx in retrieved_text)
        else:
            best = 0.0
        best_chunk_overlap.append(best)
        context_chars.append(sum(len(x) for x in retrieved_text))

        if retrieved_text:
            unique_chunk_ratio.append(len(set(retrieved_text)) / len(retrieved_text))
        else:
            unique_chunk_ratio.append(0.0)
        answer_len.append(len(pred))

    summary = {
        "n": len(rows),
        "answer_in_context_at_k": mean(answer_in_context),
        "best_chunk_overlap_f1": mean(best_chunk_overlap),
        "avg_context_chars": mean(context_chars),
        "avg_unique_chunk_ratio": mean(unique_chunk_ratio),
        "avg_prediction_chars": mean(answer_len),
    }

    output_json = Path(args.output_json) if args.output_json else pred_path.with_suffix(".analysis.json")
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Analysis written to: {output_json}")


if __name__ == "__main__":
    main()

