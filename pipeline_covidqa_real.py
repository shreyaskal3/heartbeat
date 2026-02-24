from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openai import OpenAI


WORD_RE = re.compile(r"[A-Za-z0-9]+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text)]


def _now_ts() -> float:
    return time.time()


def _sha256_json(obj: Dict[str, Any]) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _truncate(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    return text[:n]


def _split_words(text: str) -> List[str]:
    return text.split()


def _merge_words(words: List[str]) -> str:
    return " ".join(words).strip()


def _chunk_by_words(text: str, chunk_words: int, overlap_words: int) -> List[str]:
    words = _split_words(text)
    if not words:
        return []
    if chunk_words <= 0:
        return [_merge_words(words)]

    step = max(1, chunk_words - max(0, overlap_words))
    out: List[str] = []
    for start in range(0, len(words), step):
        end = min(len(words), start + chunk_words)
        part = _merge_words(words[start:end])
        if part:
            out.append(part)
        if end == len(words):
            break
    return out


def _maybe_load_json(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return None
    if not (s.startswith("{") or s.startswith("[")):
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _extract_title_passage(raw: str) -> Tuple[str, str]:
    m_title = re.search(r"Title\s*:\s*(.*)", raw)
    m_passage = re.search(r"Passage\s*:\s*(.*)", raw, flags=re.DOTALL)
    title = m_title.group(1).strip() if m_title else ""
    passage = m_passage.group(1).strip() if m_passage else ""
    return title, passage


def _normalize_doc_to_segments(raw_doc: Any) -> List[str]:
    """
    Handles:
    - plain strings
    - JSON strings representing list/dict structures
    - list-of-pairs sentence fragments
    """
    if raw_doc is None:
        return []

    if isinstance(raw_doc, str):
        maybe = _maybe_load_json(raw_doc)
        if maybe is not None:
            return _normalize_doc_to_segments(maybe)

        text = raw_doc.strip()
        if not text:
            return []

        title, passage = _extract_title_passage(text)
        if passage:
            segs: List[str] = []
            if title:
                segs.append(title)
            segs.extend([s.strip() for s in SENT_SPLIT_RE.split(passage) if s.strip()])
            return segs if segs else [text]

        return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()] or [text]

    if isinstance(raw_doc, dict):
        segs: List[str] = []
        for key in ("title", "passage", "text", "content", "sentence"):
            if key in raw_doc:
                segs.extend(_normalize_doc_to_segments(raw_doc[key]))
        if segs:
            return segs
        for value in raw_doc.values():
            segs.extend(_normalize_doc_to_segments(value))
        return segs

    if isinstance(raw_doc, (list, tuple)):
        segs: List[str] = []
        for item in raw_doc:
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], (str, dict, list)):
                segs.extend(_normalize_doc_to_segments(item[1]))
            else:
                segs.extend(_normalize_doc_to_segments(item))
        return segs

    return [str(raw_doc)]


@dataclass
class Chunk:
    doc_i: int
    chunk_i: int
    text: str


class BM25:
    def __init__(self, docs: List[List[str]], k1: float, b: float):
        self.k1 = k1
        self.b = b
        self.docs = docs
        self.n = len(docs)
        self.doc_lens = [len(d) for d in docs]
        self.avgdl = sum(self.doc_lens) / max(1, self.n)
        self.tfs: List[Dict[str, int]] = []
        df: Dict[str, int] = {}
        for d in docs:
            tf: Dict[str, int] = {}
            for t in d:
                tf[t] = tf.get(t, 0) + 1
            self.tfs.append(tf)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        self.idf: Dict[str, float] = {}
        for t, nqi in df.items():
            self.idf[t] = math.log((self.n - nqi + 0.5) / (nqi + 0.5) + 1.0)

    def score(self, query_tokens: List[str], doc_idx: int) -> float:
        tf = self.tfs[doc_idx]
        dl = self.doc_lens[doc_idx]
        denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))
        s = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            f = tf[q]
            s += self.idf.get(q, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_norm)
        return s


class MyPipeline:
    """
    Real covidqa-oriented pipeline:
    - chunk-level BM25 reranking over provided documents
    - OpenAI generation pinned to gpt-4o-mini snapshot by default
    - request/response caching + run artifacts for reproducibility
    """

    def __init__(self):
        self.chunk_words = int(os.getenv("RAG_CHUNK_WORDS", "180"))
        self.chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "40"))
        self.max_chunks_per_doc = int(os.getenv("RAG_MAX_CHUNKS_PER_DOC", "2"))
        self.bm25_k1 = float(os.getenv("RAG_BM25_K1", "1.5"))
        self.bm25_b = float(os.getenv("RAG_BM25_B", "0.75"))
        self.max_context_chars = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "3500"))
        self.max_output_tokens = int(os.getenv("RAG_MAX_OUTPUT_TOKENS", "64"))
        self.model = os.getenv("RAG_OPENAI_MODEL", "gpt-4o-mini-2024-07-18")
        self.temperature = float(os.getenv("RAG_TEMPERATURE", "0"))
        self.retries = int(os.getenv("RAG_RETRIES", "3"))
        self.retry_sleep_s = float(os.getenv("RAG_RETRY_SLEEP_S", "1.0"))

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set in the environment.")
        self.client = OpenAI(api_key=api_key)

        default_run_dir = Path("data/experiments/covidqa_openai_mini/runs") / time.strftime(
            "run-%Y%m%d-%H%M%S"
        )
        self.run_dir = Path(os.getenv("RAG_RUN_DIR", str(default_run_dir)))
        _safe_mkdir(self.run_dir)
        self.trace_path = self.run_dir / "llm_trace.jsonl"
        self.cache_path = self.run_dir / "llm_cache.jsonl"
        self.retrieve_path = self.run_dir / "retrieve_trace.jsonl"
        self.run_info_path = self.run_dir / "run_info.json"

        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.exists():
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                        key = row.get("cache_key")
                        if key:
                            self.cache[key] = row
                    except Exception:
                        continue

        self.run_info_path.write_text(
            json.dumps(
                {
                    "created_at": _now_ts(),
                    "model": self.model,
                    "chunk_words": self.chunk_words,
                    "chunk_overlap": self.chunk_overlap,
                    "max_chunks_per_doc": self.max_chunks_per_doc,
                    "bm25_k1": self.bm25_k1,
                    "bm25_b": self.bm25_b,
                    "max_context_chars": self.max_context_chars,
                    "max_output_tokens": self.max_output_tokens,
                    "temperature": self.temperature,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _chunks_from_doc(self, raw_doc: Any, doc_i: int) -> List[Chunk]:
        segments = _normalize_doc_to_segments(raw_doc)
        chunks: List[Chunk] = []
        chunk_i = 0
        for seg in segments:
            words = _split_words(seg)
            if len(words) <= self.chunk_words:
                text = _merge_words(words)
                if text:
                    chunks.append(Chunk(doc_i=doc_i, chunk_i=chunk_i, text=text))
                    chunk_i += 1
                continue

            for part in _chunk_by_words(seg, self.chunk_words, self.chunk_overlap):
                chunks.append(Chunk(doc_i=doc_i, chunk_i=chunk_i, text=part))
                chunk_i += 1
        return chunks

    def retrieve(
        self,
        question: str,
        candidate_contexts: Sequence[str],
        example: Dict[str, Any],
        top_k: int,
    ) -> List[str]:
        q_tokens = _tokenize(question)
        chunks: List[Chunk] = []
        for doc_i, raw_doc in enumerate(candidate_contexts):
            chunks.extend(self._chunks_from_doc(raw_doc, doc_i=doc_i))

        if not chunks:
            chunks = [
                Chunk(doc_i=i, chunk_i=0, text=str(d).strip())
                for i, d in enumerate(candidate_contexts)
                if str(d).strip()
            ]

        tokenized_chunks = [_tokenize(c.text) for c in chunks]
        bm25 = BM25(tokenized_chunks, k1=self.bm25_k1, b=self.bm25_b)
        scored: List[Tuple[float, Chunk]] = []
        for i, chunk in enumerate(chunks):
            scored.append((bm25.score(q_tokens, i), chunk))
        scored.sort(key=lambda x: x[0], reverse=True)

        selected: List[str] = []
        per_doc_count: Dict[int, int] = {}
        selected_meta: List[Dict[str, Any]] = []
        for score, chunk in scored:
            if per_doc_count.get(chunk.doc_i, 0) >= self.max_chunks_per_doc:
                continue
            selected.append(chunk.text)
            per_doc_count[chunk.doc_i] = per_doc_count.get(chunk.doc_i, 0) + 1
            selected_meta.append(
                {
                    "doc_i": chunk.doc_i,
                    "chunk_i": chunk.chunk_i,
                    "score": score,
                    "preview": _truncate(chunk.text, 160),
                }
            )
            if len(selected) >= top_k:
                break

        _append_jsonl(
            self.retrieve_path,
            {
                "ts": _now_ts(),
                "example_id": example.get("id", ""),
                "question": question,
                "top_k": top_k,
                "selected": selected_meta,
            },
        )
        return selected

    def _build_context(self, retrieved_contexts: Sequence[str]) -> str:
        snippets: List[str] = []
        used = 0
        for i, doc in enumerate(retrieved_contexts, start=1):
            remaining = self.max_context_chars - used
            if remaining <= 0:
                break
            chunk = _truncate(doc, remaining)
            snippets.append(f"[C{i}] {chunk}")
            used += len(chunk)
        return "\n\n".join(snippets)

    def _call_responses_api(self, system_prompt: str, user_prompt: str) -> Tuple[str, Dict[str, Any]]:
        resp = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_prompt,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
        )
        output_text = (getattr(resp, "output_text", None) or "").strip()
        usage_obj = getattr(resp, "usage", None)
        usage: Dict[str, Any] = {}
        if usage_obj is not None:
            usage = {
                "input_tokens": getattr(usage_obj, "input_tokens", None),
                "output_tokens": getattr(usage_obj, "output_tokens", None),
                "total_tokens": getattr(usage_obj, "total_tokens", None),
            }
        return output_text, usage

    def _call_chat_completions(self, system_prompt: str, user_prompt: str) -> Tuple[str, Dict[str, Any]]:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = (resp.choices[0].message.content or "").strip()
        usage_obj = getattr(resp, "usage", None)
        usage: Dict[str, Any] = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                "total_tokens": getattr(usage_obj, "total_tokens", None),
            }
        return text, usage

    def _normalize_answer(self, text: str) -> str:
        out = text.strip()
        out = re.sub(r"^\s*answer\s*:\s*", "", out, flags=re.IGNORECASE)
        return out.strip()

    def generate(
        self,
        question: str,
        retrieved_contexts: Sequence[str],
        example: Dict[str, Any],
    ) -> str:
        if not retrieved_contexts:
            return ""

        context = self._build_context(retrieved_contexts)
        system_prompt = (
            "Answer the question using only the provided evidence. "
            "Return only the final answer text. "
            "No reasoning, no bullet points, no explanations."
        )
        user_prompt = f"Question:\n{question}\n\nEvidence:\n{context}\n\nFinal answer:"

        request_obj = {
            "model": self.model,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        cache_key = _sha256_json(request_obj)
        prompt_hash = hashlib.sha256(user_prompt.encode("utf-8")).hexdigest()

        if cache_key in self.cache:
            cached = self.cache[cache_key]
            answer = self._normalize_answer(str(cached.get("output_text", "")))
            _append_jsonl(
                self.trace_path,
                {
                    "ts": _now_ts(),
                    "example_id": example.get("id", ""),
                    "question": question,
                    "model": self.model,
                    "cached": True,
                    "cache_key": cache_key,
                    "prompt_hash": prompt_hash,
                    "answer": answer,
                    "usage": cached.get("usage", {}),
                },
            )
            return answer

        last_error: Optional[str] = None
        for attempt in range(1, self.retries + 1):
            try:
                try:
                    output_text, usage = self._call_responses_api(system_prompt, user_prompt)
                    api_used = "responses"
                except Exception:
                    output_text, usage = self._call_chat_completions(system_prompt, user_prompt)
                    api_used = "chat.completions"

                output_text = self._normalize_answer(output_text)
                cache_row = {
                    "ts": _now_ts(),
                    "cache_key": cache_key,
                    "model": self.model,
                    "prompt_hash": prompt_hash,
                    "output_text": output_text,
                    "usage": usage,
                    "api": api_used,
                }
                self.cache[cache_key] = cache_row
                _append_jsonl(self.cache_path, cache_row)
                _append_jsonl(
                    self.trace_path,
                    {
                        "ts": _now_ts(),
                        "example_id": example.get("id", ""),
                        "question": question,
                        "model": self.model,
                        "cached": False,
                        "cache_key": cache_key,
                        "prompt_hash": prompt_hash,
                        "api": api_used,
                        "answer": output_text,
                        "usage": usage,
                        "retrieved_preview": [_truncate(c, 140) for c in retrieved_contexts],
                    },
                )
                return output_text
            except Exception as e:
                last_error = str(e)
                if attempt < self.retries:
                    time.sleep(self.retry_sleep_s * attempt)

        raise RuntimeError(f"OpenAI generation failed after retries. Last error: {last_error}")

