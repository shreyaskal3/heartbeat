# RAGBench Quick Eval

This repo includes a minimal evaluator to test your RAG architecture on RAGBench.

## 1) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U datasets tqdm
```

## 2) Smoke test with default placeholder pipeline

```bash
python eval_ragbench.py --component covidqa --split test --limit 20 --top-k 5
```

Output:
- aggregate metrics JSON to stdout
- per-example predictions in `ragbench_predictions.jsonl`

## 3) Plug in your architecture

Use [pipeline_template.py](/Users/shreyaskale/Afolder/github/heartbeat/pipeline_template.py) as your adapter.

Run with:

```bash
python eval_ragbench.py \
  --component covidqa \
  --split test \
  --top-k 5 \
  --pipeline pipeline_template:MyPipeline
```

OpenAI (cheap) run with `gpt-4o-mini` only:

```bash
export OPENAI_API_KEY="..."
python eval_ragbench.py \
  --component covidqa \
  --split test \
  --top-k 5 \
  --pipeline pipeline_openai_mini:MyPipeline \
  --question-field question \
  --answer-field response \
  --context-field documents
```

Real covidqa pipeline (BM25 chunk rerank + cached `gpt-4o-mini` generation):

```bash
export OPENAI_API_KEY="..."
python eval_ragbench.py \
  --component covidqa \
  --split test \
  --top-k 5 \
  --pipeline pipeline_covidqa_real:MyPipeline \
  --question-field question \
  --answer-field response \
  --context-field documents
```

Defaults in this pipeline:
- model snapshot: `gpt-4o-mini-2024-07-18` (override with `RAG_OPENAI_MODEL`)
- prompt/output traces and cache: `data/experiments/covidqa_openai_mini/runs/<run-id>/`

## Notes

- Field names differ across RAGBench components; evaluator auto-detects common keys.
  - For `covidqa`, detected fields are typically: `question`, `documents`, `response`.
  - You can override any detection with:
    - `--question-field`
    - `--answer-field`
    - `--context-field`
    - `--gold-context-field`
- Metrics included:
  - `exact_match`
  - token-level `f1`
  - `retrieval_hit_at_k` (only if gold contexts are available in that component)

## 4) Run Heartbeat Simulation (Periodic Self-Optimization)

This repo now includes a minimal heartbeat prototype:
- append-only trace logging (`sqlite`)
- per-user memory consolidation
- per-user preference extraction
- periodic config updates (e.g., `top_k_docs`, `max_context_chars`) based on diagnostics
- versioned configs + epoch metrics

Run:

```bash
python scripts/run_heartbeat_simulation.py \
  --component covidqa \
  --split test \
  --epochs 4 \
  --epoch-size 40 \
  --num-users 20 \
  --top-k-docs 4 \
  --max-context-chars 8000
```

Optional (only if auto-detection fails for a component):

```bash
python scripts/run_heartbeat_simulation.py \
  --component <component> \
  --question-field <field_name> \
  --answer-field <field_name> \
  --context-field <field_name>
```

Outputs are written to `data/runs/<run-id>/`:
- `traces.db`
- `memory.db`
- `cfg-epoch-*.json`
- `epoch_metrics.csv`
- `run_manifest.json`

Implementation files:
- [config.py](/Users/shreyaskale/Afolder/github/heartbeat/src/rag_heartbeat/config.py)
- [stores.py](/Users/shreyaskale/Afolder/github/heartbeat/src/rag_heartbeat/stores.py)
- [metrics.py](/Users/shreyaskale/Afolder/github/heartbeat/src/rag_heartbeat/metrics.py)
- [rag_pipeline.py](/Users/shreyaskale/Afolder/github/heartbeat/src/rag_heartbeat/rag_pipeline.py)
- [heartbeat.py](/Users/shreyaskale/Afolder/github/heartbeat/src/rag_heartbeat/heartbeat.py)
- [simulate_time.py](/Users/shreyaskale/Afolder/github/heartbeat/src/rag_heartbeat/simulate_time.py)
- [run_heartbeat_simulation.py](/Users/shreyaskale/Afolder/github/heartbeat/scripts/run_heartbeat_simulation.py)

## 5) Validation Tune -> Locked Test (Fair Protocol)

Tune on validation only:

```bash
export OPENAI_API_KEY="..."
python scripts/tune_covidqa_openai_mini.py
```

This writes:
- `data/experiments/covidqa_openai_mini/tune-.../validation_runs.csv`
- `data/experiments/covidqa_openai_mini/tune-.../best_config.json`

Run one final locked test using selected config:

```bash
export OPENAI_API_KEY="..."
python scripts/run_covidqa_best_test.py
```

Analyze retrieval/generation diagnostics from predictions:

```bash
python scripts/analyze_covidqa_predictions.py \
  --predictions data/experiments/covidqa_openai_mini/final-.../predictions_test.jsonl
```

Added files:
- [pipeline_covidqa_real.py](/Users/shreyaskale/Afolder/github/heartbeat/pipeline_covidqa_real.py)
- [tune_covidqa_openai_mini.py](/Users/shreyaskale/Afolder/github/heartbeat/scripts/tune_covidqa_openai_mini.py)
- [run_covidqa_best_test.py](/Users/shreyaskale/Afolder/github/heartbeat/scripts/run_covidqa_best_test.py)
- [analyze_covidqa_predictions.py](/Users/shreyaskale/Afolder/github/heartbeat/scripts/analyze_covidqa_predictions.py)
