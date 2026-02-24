#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run final locked test using best validation config.")
    parser.add_argument(
        "--best-config",
        default=None,
        help="Path to best_config.json. If omitted, auto-picks latest tuning run.",
    )
    parser.add_argument(
        "--experiment-dir",
        default=str(ROOT / "data" / "experiments" / "covidqa_openai_mini"),
        help="Experiment root.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _extract_metrics(stdout: str) -> Dict[str, Any]:
    start = stdout.rfind("{")
    if start == -1:
        raise RuntimeError("Could not locate JSON metrics in evaluator output.")
    payload = stdout[start:]
    return json.loads(payload)


def _latest_best_config(exp_dir: Path) -> Path:
    runs = [p for p in exp_dir.glob("tune-*/best_config.json") if p.is_file()]
    if not runs:
        raise FileNotFoundError(f"No best_config.json found under {exp_dir}")
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0]


def main() -> None:
    args = parse_args()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY must be set before final test.")

    exp_dir = Path(args.experiment_dir)
    best_path = Path(args.best_config) if args.best_config else _latest_best_config(exp_dir)
    best = json.loads(best_path.read_text(encoding="utf-8"))

    test_run_dir = exp_dir / datetime.now().strftime("final-%Y%m%d-%H%M%S")
    test_run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = test_run_dir / "predictions_test.jsonl"

    env = os.environ.copy()
    env.update(best.get("env", {}))
    env.setdefault("RAG_OPENAI_MODEL", "gpt-4o-mini-2024-07-18")
    env["RAG_RUN_DIR"] = str(test_run_dir / "llm_trace")

    cmd = [
        sys.executable,
        str(ROOT / "eval_ragbench.py"),
        "--component",
        str(best.get("component", "covidqa")),
        "--split",
        args.split,
        "--top-k",
        str(best.get("top_k", 5)),
        "--pipeline",
        str(best.get("pipeline", "pipeline_covidqa_real:MyPipeline")),
        "--question-field",
        str(best.get("question_field", "question")),
        "--answer-field",
        str(best.get("answer_field", "response")),
        "--context-field",
        str(best.get("context_field", "documents")),
        "--output-jsonl",
        str(predictions_path),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT))
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Final test run failed.\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    metrics = _extract_metrics(proc.stdout)
    result_path = test_run_dir / "final_test_result.json"
    result_path.write_text(
        json.dumps(
            {
                "best_config_source": str(best_path),
                "elapsed_s": elapsed,
                "metrics": metrics,
                "predictions_path": str(predictions_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Final run directory: {test_run_dir}")
    print(json.dumps(metrics, indent=2))
    print(f"Result path: {result_path}")


if __name__ == "__main__":
    main()

