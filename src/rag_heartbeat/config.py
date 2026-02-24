from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class RagConfig:
    top_k_docs: int = 4
    max_context_chars: int = 8000
    enable_query_rewrite: bool = True
    consolidation_window: int = 200
    preference_update_window: int = 500
    store_sensitive_memory: bool = False


@dataclass(frozen=True)
class SimulationConfig:
    component: str = "covidqa"
    split: str = "test"
    epochs: int = 5
    epoch_size: int = 50
    num_users: int = 25
    question_field: str | None = None
    answer_field: str | None = None
    context_field: str | None = None


def ensure_run_dir(base_dir: Path, run_id: str | None = None) -> Path:
    rid = run_id or time.strftime("run-%Y%m%d-%H%M%S")
    run_dir = base_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_versioned_config(cfg: RagConfig, run_dir: Path, epoch: int) -> str:
    version = f"cfg-epoch-{epoch:03d}"
    path = run_dir / f"{version}.json"
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return version
