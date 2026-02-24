#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lean validation tuning for covidqa with gpt-4o-mini.")
    parser.add_argument("--component", default="covidqa")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--question-field", default="question")
    parser.add_argument("--answer-field", default="response")
    parser.add_argument("--context-field", default="documents")
    parser.add_argument("--pipeline", default="pipeline_covidqa_real:MyPipeline")
    parser.add_argument(
        "--experiment-dir",
        default=str(ROOT / "data" / "experiments" / "covidqa_openai_mini"),
        help="Where tuning artifacts are written.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional evaluator row limit.")
    parser.add_argument("--max-runs", type=int, default=12, help="Safety cap for number of configs.")
    return parser.parse_args()


def _default_grid() -> List[Dict[str, str]]:
    return [
        {
            "RAG_CHUNK_WORDS": "120",
            "RAG_CHUNK_OVERLAP": "20",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.2",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "2800",
            "RAG_MAX_OUTPUT_TOKENS": "48",
        },
        {
            "RAG_CHUNK_WORDS": "120",
            "RAG_CHUNK_OVERLAP": "20",
            "RAG_MAX_CHUNKS_PER_DOC": "3",
            "RAG_BM25_K1": "1.5",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "3200",
            "RAG_MAX_OUTPUT_TOKENS": "64",
        },
        {
            "RAG_CHUNK_WORDS": "160",
            "RAG_CHUNK_OVERLAP": "40",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.5",
            "RAG_BM25_B": "0.7",
            "RAG_MAX_CONTEXT_CHARS": "3200",
            "RAG_MAX_OUTPUT_TOKENS": "64",
        },
        {
            "RAG_CHUNK_WORDS": "160",
            "RAG_CHUNK_OVERLAP": "40",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.8",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "3500",
            "RAG_MAX_OUTPUT_TOKENS": "64",
        },
        {
            "RAG_CHUNK_WORDS": "180",
            "RAG_CHUNK_OVERLAP": "40",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.5",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "3500",
            "RAG_MAX_OUTPUT_TOKENS": "64",
        },
        {
            "RAG_CHUNK_WORDS": "180",
            "RAG_CHUNK_OVERLAP": "60",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.5",
            "RAG_BM25_B": "0.8",
            "RAG_MAX_CONTEXT_CHARS": "4000",
            "RAG_MAX_OUTPUT_TOKENS": "80",
        },
        {
            "RAG_CHUNK_WORDS": "220",
            "RAG_CHUNK_OVERLAP": "60",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.2",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "4000",
            "RAG_MAX_OUTPUT_TOKENS": "80",
        },
        {
            "RAG_CHUNK_WORDS": "220",
            "RAG_CHUNK_OVERLAP": "40",
            "RAG_MAX_CHUNKS_PER_DOC": "3",
            "RAG_BM25_K1": "1.5",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "4500",
            "RAG_MAX_OUTPUT_TOKENS": "96",
        },
        {
            "RAG_CHUNK_WORDS": "260",
            "RAG_CHUNK_OVERLAP": "60",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.8",
            "RAG_BM25_B": "0.8",
            "RAG_MAX_CONTEXT_CHARS": "4800",
            "RAG_MAX_OUTPUT_TOKENS": "96",
        },
        {
            "RAG_CHUNK_WORDS": "300",
            "RAG_CHUNK_OVERLAP": "80",
            "RAG_MAX_CHUNKS_PER_DOC": "2",
            "RAG_BM25_K1": "1.5",
            "RAG_BM25_B": "0.75",
            "RAG_MAX_CONTEXT_CHARS": "5200",
            "RAG_MAX_OUTPUT_TOKENS": "110",
        },
    ]


def _extract_metrics(stdout: str) -> Dict[str, Any]:
    start = stdout.rfind("{")
    if start == -1:
        raise RuntimeError("Could not locate JSON metrics in evaluator output.")
    payload = stdout[start:]
    return json.loads(payload)


def _run_eval(
    args: argparse.Namespace,
    run_idx: int,
    env_vars: Dict[str, str],
    run_dir: Path,
) -> Tuple[Dict[str, Any], float]:
    cmd = [
        sys.executable,
        str(ROOT / "eval_ragbench.py"),
        "--component",
        args.component,
        "--split",
        args.split,
        "--top-k",
        str(args.top_k),
        "--pipeline",
        args.pipeline,
        "--question-field",
        args.question_field,
        "--answer-field",
        args.answer_field,
        "--context-field",
        args.context_field,
        "--output-jsonl",
        str(run_dir / f"predictions_run_{run_idx:02d}.jsonl"),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])

    env = os.environ.copy()
    env.update(env_vars)
    env.setdefault("RAG_OPENAI_MODEL", "gpt-4o-mini-2024-07-18")
    env["RAG_RUN_DIR"] = str(run_dir / f"llm_run_{run_idx:02d}")

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT))
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Run {run_idx} failed.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    metrics = _extract_metrics(proc.stdout)
    return metrics, elapsed


def main() -> None:
    args = parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY must be set before tuning.")

    experiment_dir = Path(args.experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("tune-%Y%m%d-%H%M%S")
    run_dir = experiment_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    grid = _default_grid()[: max(1, args.max_runs)]
    results: List[Dict[str, Any]] = []

    for i, cfg in enumerate(grid, start=1):
        print(f"[{i}/{len(grid)}] Running config: {cfg}")
        metrics, elapsed = _run_eval(args, i, cfg, run_dir)
        row = {
            "run_idx": i,
            "exact_match": metrics.get("exact_match", 0.0),
            "f1": metrics.get("f1", 0.0),
            "n": metrics.get("n", 0),
            "elapsed_s": elapsed,
            "config": cfg,
            "metrics": metrics,
        }
        results.append(row)

    results.sort(key=lambda r: (float(r["f1"]), float(r["exact_match"])), reverse=True)
    best = results[0]

    csv_path = run_dir / "validation_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_idx",
                "f1",
                "exact_match",
                "n",
                "elapsed_s",
                "config_json",
                "metrics_json",
            ]
        )
        for row in results:
            writer.writerow(
                [
                    row["run_idx"],
                    row["f1"],
                    row["exact_match"],
                    row["n"],
                    round(float(row["elapsed_s"]), 3),
                    json.dumps(row["config"], ensure_ascii=False, sort_keys=True),
                    json.dumps(row["metrics"], ensure_ascii=False, sort_keys=True),
                ]
            )

    best_path = run_dir / "best_config.json"
    best_path.write_text(
        json.dumps(
            {
                "selected_by": ["f1", "exact_match"],
                "component": args.component,
                "split_used_for_selection": args.split,
                "top_k": args.top_k,
                "pipeline": args.pipeline,
                "question_field": args.question_field,
                "answer_field": args.answer_field,
                "context_field": args.context_field,
                "env": best["config"],
                "metrics": best["metrics"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest_path = run_dir / "tuning_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "component": args.component,
                "split": args.split,
                "pipeline": args.pipeline,
                "num_runs": len(results),
                "csv_path": str(csv_path),
                "best_config_path": str(best_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Run directory: {run_dir}")
    print(f"Best f1: {best['f1']:.6f}, EM: {best['exact_match']:.6f}")
    print(f"Best config path: {best_path}")


if __name__ == "__main__":
    main()

