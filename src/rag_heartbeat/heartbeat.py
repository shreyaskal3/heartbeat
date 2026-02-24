from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List

from .config import RagConfig
from .stores import MemoryStore, SqliteTraceStore, TraceEvent


def consolidate(traces: List[TraceEvent], max_chars: int = 4000) -> str:
    lines: List[str] = []
    for ev in reversed(traces):
        lines.append(f"Q: {ev.question}")
        lines.append(f"A: {ev.answer[:160]}")
        lines.append(f"f1={ev.metrics.get('f1', 0.0):.3f}")
    return "\n".join(lines)[:max_chars]


def extract_preferences(traces: List[TraceEvent], max_chars: int = 500) -> str:
    if not traces:
        return ""
    short_pref = 0
    long_pref = 0
    for ev in traces:
        q = ev.question.lower()
        if any(term in q for term in ("brief", "concise", "short")):
            short_pref += 1
        if any(term in q for term in ("detailed", "deep", "explain")):
            long_pref += 1

    if short_pref > long_pref:
        return "Prefers concise answers."[:max_chars]
    if long_pref > short_pref:
        return "Prefers detailed answers."[:max_chars]
    return "No stable style preference detected."[:max_chars]


@dataclass
class TickResult:
    config: RagConfig
    changes: List[str]


def propose_config_update(cfg: RagConfig, diagnostics: Dict[str, float]) -> TickResult:
    next_cfg = cfg
    changes: List[str] = []

    avg_f1 = diagnostics.get("f1", 0.0)
    avg_relevance = diagnostics.get("context_relevance", 0.0)

    if avg_relevance < 0.35 and cfg.top_k_docs < 10:
        next_cfg = replace(next_cfg, top_k_docs=min(cfg.top_k_docs + 1, 10))
        changes.append("increased top_k_docs")
    if avg_f1 < 0.25 and cfg.max_context_chars < 16000:
        next_cfg = replace(next_cfg, max_context_chars=min(cfg.max_context_chars + 1000, 16000))
        changes.append("increased max_context_chars")
    if avg_f1 > 0.6 and cfg.top_k_docs > 2:
        next_cfg = replace(next_cfg, top_k_docs=cfg.top_k_docs - 1)
        changes.append("reduced top_k_docs for efficiency")

    return TickResult(config=next_cfg, changes=changes)


def run_heartbeat_tick(
    cfg: RagConfig,
    trace_store: SqliteTraceStore,
    memory_store: MemoryStore,
    diagnostics: Dict[str, float],
    epoch: int,
) -> TickResult:
    user_ids = trace_store.list_users()
    for user_id in user_ids:
        recent = trace_store.fetch_recent(user_id, cfg.consolidation_window)
        if recent:
            memory_store.put(user_id, "consolidation", consolidate(recent), epoch=epoch)

        pref_src = trace_store.fetch_recent(user_id, cfg.preference_update_window)
        if pref_src:
            memory_store.put(user_id, "profile", extract_preferences(pref_src), epoch=epoch)

    return propose_config_update(cfg, diagnostics)

