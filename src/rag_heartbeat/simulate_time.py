from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

from datasets import load_dataset

from .config import RagConfig, SimulationConfig, save_versioned_config
from .heartbeat import run_heartbeat_tick
from .metrics import context_relevance, exact_match, token_f1
from .rag_pipeline import HeartbeatPipeline, RagInputs
from .stores import MemoryStore, SqliteTraceStore, TraceEvent


QUESTION_CANDIDATES = ["question", "query", "input", "prompt"]
ANSWER_CANDIDATES = ["response", "answer", "answers", "ground_truth", "target", "output"]
CONTEXT_CANDIDATES = ["documents", "contexts", "context", "passages", "docs"]


def choose_field(example: Dict[str, Any], candidates: Sequence[str]) -> Optional[str]:
    for key in candidates:
        if key in example:
            return key
    lowered = {k.lower(): k for k in example}
    for key in candidates:
        if key in lowered:
            return lowered[key]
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


def synthetic_user_id(seed: str, num_users: int) -> str:
    return f"user_{abs(hash(seed)) % max(num_users, 1)}"


def run_simulation(
    sim_cfg: SimulationConfig,
    cfg: RagConfig,
    run_dir: Path,
    trace_store: SqliteTraceStore,
    memory_store: MemoryStore,
) -> Path:
    ds = load_dataset("galileo-ai/ragbench", sim_cfg.component)
    if sim_cfg.split not in ds:
        raise ValueError(f"Split '{sim_cfg.split}' not found in component '{sim_cfg.component}'.")
    split_ds = ds[sim_cfg.split]
    if len(split_ds) == 0:
        raise ValueError("No rows in selected split.")

    first = split_ds[0]
    q_field = sim_cfg.question_field or choose_field(first, QUESTION_CANDIDATES)
    a_field = sim_cfg.answer_field or choose_field(first, ANSWER_CANDIDATES)
    c_field = sim_cfg.context_field or choose_field(first, CONTEXT_CANDIDATES)
    if not q_field or not a_field:
        keys = ", ".join(first.keys())
        raise ValueError(f"Failed to infer question/answer fields. Keys: {keys}")

    metrics_csv = run_dir / "epoch_metrics.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "n",
                "exact_match",
                "f1",
                "context_relevance",
                "top_k_docs",
                "max_context_chars",
                "config_version",
                "config_changes",
            ],
        )
        writer.writeheader()

        pointer = 0
        cfg_version = save_versioned_config(cfg, run_dir, epoch=0)
        for epoch in range(1, sim_cfg.epochs + 1):
            pipeline = HeartbeatPipeline(cfg)
            em_values: List[float] = []
            f1_values: List[float] = []
            rel_values: List[float] = []

            for i in range(sim_cfg.epoch_size):
                idx = (pointer + i) % len(split_ds)
                ex = split_ds[idx]

                qid = str(ex.get("id", f"{epoch}-{i}-{idx}"))
                question = str(ex.get(q_field, ""))
                reference = as_text_list(ex.get(a_field))
                documents = as_text_list(ex.get(c_field)) if c_field else []
                user_id = synthetic_user_id(qid, sim_cfg.num_users)
                profile = "\n".join(memory_store.get_latest(user_id, "profile", limit=1))

                prediction, chosen_docs, rewritten_q = pipeline.run(
                    RagInputs(question=question, documents=documents, user_profile=profile)
                )
                ref = reference[0] if reference else ""
                em = exact_match(prediction, ref)
                f1 = token_f1(prediction, ref)
                rel = context_relevance(question, chosen_docs)
                em_values.append(em)
                f1_values.append(f1)
                rel_values.append(rel)

                trace_store.append(
                    TraceEvent(
                        ts=time.time(),
                        epoch=epoch,
                        user_id=user_id,
                        qid=qid,
                        question=rewritten_q,
                        retrieved_docs=chosen_docs,
                        answer=prediction,
                        reference=ref,
                        metrics={"exact_match": em, "f1": f1, "context_relevance": rel},
                        meta={"component": sim_cfg.component, "split": sim_cfg.split},
                    )
                )

            pointer = (pointer + sim_cfg.epoch_size) % len(split_ds)
            diagnostics = {
                "exact_match": mean(em_values) if em_values else 0.0,
                "f1": mean(f1_values) if f1_values else 0.0,
                "context_relevance": mean(rel_values) if rel_values else 0.0,
            }
            tick_result = run_heartbeat_tick(cfg, trace_store, memory_store, diagnostics, epoch=epoch)
            cfg = tick_result.config
            cfg_version = save_versioned_config(cfg, run_dir, epoch=epoch)

            writer.writerow(
                {
                    "epoch": epoch,
                    "n": sim_cfg.epoch_size,
                    "exact_match": f"{diagnostics['exact_match']:.6f}",
                    "f1": f"{diagnostics['f1']:.6f}",
                    "context_relevance": f"{diagnostics['context_relevance']:.6f}",
                    "top_k_docs": cfg.top_k_docs,
                    "max_context_chars": cfg.max_context_chars,
                    "config_version": cfg_version,
                    "config_changes": ";".join(tick_result.changes) if tick_result.changes else "none",
                }
            )

    manifest = run_dir / "run_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "simulation": asdict(sim_cfg),
                "final_config": asdict(cfg),
                "metrics_csv": str(metrics_csv),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return metrics_csv

