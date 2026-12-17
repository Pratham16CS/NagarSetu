from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0 or not np.isfinite(norm):
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


class Param2Embedder:
    """Client for Param 2 Embedding with SHA-256 SQLite cache and call audit log."""

    def __init__(
        self,
        cache_path: str | Path = "data/state/embed_cache.sqlite",
        audit_log_path: str | Path = "data/state/audit_log.jsonl",
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
        instruction_mode: str | None = None,
        auth_mode: str | None = None,
        timeout: int = 60,
        max_retries: int = 4,
    ) -> None:
        self.api_url = (api_url or os.getenv("PARAM2_API_URL", "")).strip()
        self.api_key = (api_key or os.getenv("PARAM2_API_KEY", "")).strip()
        self.model = (model or os.getenv("PARAM2_MODEL", "param-2-embedding")).strip()

        env_dim = os.getenv("PARAM2_DIMENSIONS", "").strip()
        self.dimensions = dimensions if dimensions is not None else (int(env_dim) if env_dim else None)
        self.batch_size = batch_size or int(os.getenv("PARAM2_BATCH_SIZE", "32"))
        self.instruction_mode = (instruction_mode or os.getenv("PARAM2_INSTRUCTION_MODE", "none")).strip().lower()
        self.auth_mode = (auth_mode or os.getenv("PARAM2_AUTH_MODE", "bearer")).strip().lower()
        self.timeout = timeout
        self.max_retries = max_retries

        self.cache_path = Path(cache_path)
        self.audit_log_path = Path(audit_log_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_cache_db()

    def _init_cache_db(self) -> None:
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _make_cache_key(self, text: str, instruction: str) -> str:
        dim_tag = str(self.dimensions) if self.dimensions is not None else "default"
        raw = f"{self.model}|{dim_tag}|{self.instruction_mode}|{instruction}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        with sqlite3.connect(self.cache_path) as conn:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT cache_key, dim, vector FROM embeddings WHERE cache_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for cache_key, dim, blob in rows:
                    vec = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
                    found[cache_key] = _l2_normalize(vec)
        return found

    def _cache_put_many(self, items: list[tuple[str, np.ndarray]]) -> None:
        if not items:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.cache_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (cache_key, model, dim, vector, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (key, self.model, int(vec.shape[0]), vec.astype(np.float32).tobytes(), now_iso)
                    for key, vec in items
                ],
            )
            conn.commit()

    def _log_audit(self, entry: dict[str, Any]) -> None:
        with open(self.audit_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _build_headers(self) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError(
                "PARAM2_API_KEY is not set. Add it to .env or your environment before calling Param 2 Embedding."
            )
        headers = {"Content-Type": "application/json"}
        if self.auth_mode == "api-key":
            headers["x-api-key"] = self.api_key
        else:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _call_api_batch(self, texts: list[str], instruction: str) -> list[np.ndarray]:
        if not self.api_url:
            raise RuntimeError("PARAM2_API_URL is not set. Add the endpoint from your BharatGen email to .env.")

        if self.instruction_mode == "prefix" and instruction:
            payload_input = [f"{instruction}\n{t}" for t in texts]
        else:
            payload_input = texts

        payload: dict[str, Any] = {
            "model": self.model,
            "input": payload_input,
        }
        if self.dimensions is not None:
            payload["dimensions"] = self.dimensions
        if self.instruction_mode == "field" and instruction:
            payload["instruction"] = instruction

        headers = self._build_headers()
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = min(2 ** attempt, 16)
                    time.sleep(wait)
                    last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Param 2 API error HTTP {resp.status_code}: {resp.text[:500]}")

                body = resp.json()
                # OpenAI-compatible format: {"data": [{"embedding": [...], "index": 0}, ...]}
                if "data" in body and isinstance(body["data"], list):
                    data_sorted = sorted(body["data"], key=lambda item: item.get("index", 0))
                    raw_vecs = [item["embedding"] for item in data_sorted]
                # Direct list format: {"embeddings": [[...], ...]}
                elif "embeddings" in body and isinstance(body["embeddings"], list):
                    raw_vecs = body["embeddings"]
                else:
                    raise RuntimeError(
                        f"Unexpected response schema keys={list(body.keys())}. "
                        "Update _call_api_batch() in engine/embedder.py to match the BharatGen schema."
                    )

                if len(raw_vecs) != len(texts):
                    raise RuntimeError(f"Expected {len(texts)} embeddings, received {len(raw_vecs)}.")

                return [_l2_normalize(np.asarray(v, dtype=np.float32)) for v in raw_vecs]

            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(2 ** attempt, 16))
                else:
                    break

        raise RuntimeError(f"Param 2 Embedding API failed after {self.max_retries} attempts: {last_error}")

    def embed_texts(
        self,
        texts: list[str],
        instruction: str = "",
        operation: str = "embed",
    ) -> np.ndarray:
        """Return an (N, D) float32 array of L2-normalized embeddings."""
        if not texts:
            dim = self.dimensions or 0
            return np.empty((0, dim), dtype=np.float32)

        cleaned = [str(t).strip() for t in texts]
        keys = [self._make_cache_key(t, instruction) for t in cleaned]
        cached = self._cache_get_many(keys)

        results: dict[str, np.ndarray] = dict(cached)
        missing_pairs: list[tuple[str, str]] = []
        seen_missing: set[str] = set()
        for key, text in zip(keys, cleaned):
            if key not in results and key not in seen_missing:
                missing_pairs.append((key, text))
                seen_missing.add(key)

        cache_hits = len(cleaned) - sum(1 for k in keys if k not in cached)
        api_calls = 0
        total_latency_ms = 0.0

        for start in range(0, len(missing_pairs), self.batch_size):
            batch = missing_pairs[start : start + self.batch_size]
            batch_keys = [k for k, _ in batch]
            batch_texts = [t for _, t in batch]

            t0 = time.perf_counter()
            vecs = self._call_api_batch(batch_texts, instruction=instruction)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            total_latency_ms += latency_ms
            api_calls += 1

            batch_items = list(zip(batch_keys, vecs))
            self._cache_put_many(batch_items)
            for k, v in batch_items:
                results[k] = v

        ordered = np.vstack([results[k] for k in keys]).astype(np.float32)

        self._log_audit(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "operation": operation,
                "model": self.model,
                "texts_requested": len(cleaned),
                "cache_hits": cache_hits,
                "live_api_batches": api_calls,
                "input_chars": sum(len(t) for t in cleaned),
                "vector_dim": int(ordered.shape[1]),
                "latency_ms": round(total_latency_ms, 2),
                "instruction_used": instruction or None,
            }
        )
        return ordered

    def embed_one(self, text: str, instruction: str = "", operation: str = "embed_one") -> np.ndarray:
        return self.embed_texts([text], instruction=instruction, operation=operation)[0]

    def read_audit_log(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.audit_log_path.exists():
            return []
        lines = self.audit_log_path.read_text(encoding="utf-8").splitlines()
        entries = []
        for line in lines[-limit:]:
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return list(reversed(entries))