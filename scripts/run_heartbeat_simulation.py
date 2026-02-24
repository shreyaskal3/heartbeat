#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_heartbeat.config import RagConfig, SimulationConfig, ensure_run_dir
from rag_heartbeat.simulate_time import run_simulation
from rag_heartbeat.stores import MemoryStore, SqliteTraceStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run periodic RAG heartbeat simulation on RAGBench.")
    parser.add_argument("--component", default="covidqa")
    parser.add_argument("--split", default="test")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--epoch-size", type=int, default=40)
    parser.add_argument("--num-users", type=int, default=20)
    parser.add_argument("--top-k-docs", type=int, default=4)
    parser.add_argument("--max-context-chars", type=int, default=8000)
    parser.add_argument("--run-id", default=None, help="Optional explicit run id for data/runs/<run-id>.")
    parser.add_argument("--question-field", default=None, help="Optional explicit question field.")
    parser.add_argument("--answer-field", default=None, help="Optional explicit answer/reference field.")
    parser.add_argument("--context-field", default=None, help="Optional explicit context/documents field.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = ensure_run_dir(ROOT / "data" / "runs", run_id=args.run_id)
    trace_store = SqliteTraceStore(str(run_dir / "traces.db"))
    memory_store = MemoryStore(str(run_dir / "memory.db"))

    sim_cfg = SimulationConfig(
        component=args.component,
        split=args.split,
        epochs=args.epochs,
        epoch_size=args.epoch_size,
        num_users=args.num_users,
        question_field=args.question_field,
        answer_field=args.answer_field,
        context_field=args.context_field,
    )
    cfg = RagConfig(top_k_docs=args.top_k_docs, max_context_chars=args.max_context_chars)

    metrics_csv = run_simulation(sim_cfg, cfg, run_dir, trace_store, memory_store)
    print(f"Run directory: {run_dir}")
    print(f"Epoch metrics: {metrics_csv}")


if __name__ == "__main__":
    main()
