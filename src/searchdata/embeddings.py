from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EncoderSpec:
    model_id: str
    revision: str
    max_length: int = 256
    device: str = "cpu"
    dtype: str = "float32"
    input_format: str = "title-newline-body-v1"

    @property
    def namespace(self) -> str:
        if not self.revision:
            raise ValueError("An immutable model revision is required for reusable embeddings")
        payload = json.dumps(self.__dict__, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def key(self, text: str) -> str:
        return hashlib.sha256((self.namespace + "\0" + text).encode()).hexdigest()


def document_text(row: dict) -> str:
    return row["title"] + "\n" + row["text"]


class EmbeddingCache:
    """Local reference cache. Model identity and preprocessing are part of every key."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, vector BLOB NOT NULL)"
        )

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        result = {}
        unique = list(dict.fromkeys(keys))
        for start in range(0, len(unique), 500):
            selected = unique[start : start + 500]
            query = (
                "SELECT key, dimensions, vector FROM embeddings WHERE key IN ("
                + ",".join("?" for _ in selected)
                + ")"
            )
            for key, dimensions, blob in self.connection.execute(query, selected):
                vector = np.frombuffer(blob, dtype=np.float32).copy()
                if len(vector) != dimensions or not np.isfinite(vector).all():
                    raise ValueError("Invalid cached embedding")
                result[key] = vector
        return result

    def put_many(self, rows: list[tuple[str, np.ndarray]]) -> None:
        serialized = []
        for key, value in rows:
            value = np.asarray(value, dtype=np.float32)
            if value.ndim != 1 or not len(value) or not np.isfinite(value).all():
                raise ValueError("Embedding must be a finite nonempty vector")
            serialized.append((key, len(value), value.tobytes()))
        with self.connection:
            self.connection.executemany(
                "INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?)", serialized
            )

    def close(self) -> None:
        self.connection.close()


class LocalEncoder:
    def __init__(self, model_path: str, spec: EncoderSpec):
        import torch
        from sentence_transformers import SentenceTransformer

        if spec.dtype != "float32":
            raise ValueError("Only float32 is implemented in this reference encoder")
        started = time.perf_counter()
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model = SentenceTransformer(model_path, device=spec.device, local_files_only=True)
        self.model.max_seq_length = spec.max_length
        self.spec = spec
        self.load_seconds = time.perf_counter() - started
        self.torch = torch
        self.encode(["Model warm-up."], batch_size=1)

    def synchronize(self):
        if self.spec.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def token_lengths(self, texts: list[str]) -> list[int]:
        lengths = []
        for start in range(0, len(texts), 256):
            tokenized = self.model.tokenize(texts[start : start + 256])
            lengths.extend(tokenized["attention_mask"].sum(dim=1).tolist())
        return lengths

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def encode_layout(
        self, texts: list[str], lengths: list[int], batch_size: int, layout: str
    ) -> tuple[np.ndarray, dict]:
        if layout not in {"library", "arrival", "token_length"}:
            raise ValueError("Unknown batch layout")
        if layout == "library":
            # SentenceTransformer 3.4.1 already sorts by its text-length estimate.
            order = sorted(range(len(texts)), key=lambda i: -self.model._text_length(texts[i]))
        elif layout == "token_length":
            order = sorted(range(len(texts)), key=lambda i: (-lengths[i], i))
        else:
            order = list(range(len(texts)))
        padded = sum(
            len(order[start : start + batch_size])
            * max(lengths[i] for i in order[start : start + batch_size])
            for start in range(0, len(order), batch_size)
        )
        self.synchronize()
        started = time.perf_counter()
        if layout == "library":
            vectors = self.encode(texts, batch_size)
        else:
            blocks = []
            for start in range(0, len(order), batch_size):
                selected = order[start : start + batch_size]
                blocks.append(self.encode([texts[i] for i in selected], batch_size))
            sorted_vectors = np.concatenate(blocks)
            vectors = np.empty_like(sorted_vectors)
            vectors[order] = sorted_vectors
        self.synchronize()
        elapsed = time.perf_counter() - started
        return vectors, {
            "layout": layout,
            "rows": len(texts),
            "batch_size": batch_size,
            "seconds": elapsed,
            "rows_per_second": len(texts) / elapsed,
            "useful_tokens": sum(lengths),
            "padded_tokens_proxy": padded,
            "padding_fraction_proxy": 1 - sum(lengths) / padded,
            "scope": "Warm model encoding, including tokenization and result transfer; precomputed token-length analysis excluded and reported separately.",
        }


def cached_encode(
    texts: list[str], encoder: LocalEncoder, cache: EmbeddingCache, batch_size: int = 32
) -> tuple[np.ndarray, dict]:
    started = time.perf_counter()
    keys = [encoder.spec.key(text) for text in texts]
    existing = cache.get_many(keys)
    missing: dict[str, str] = {}
    for key, text in zip(keys, texts, strict=True):
        if key not in existing:
            missing.setdefault(key, text)
    forward_started = time.perf_counter()
    if missing:
        computed = encoder.encode(list(missing.values()), batch_size)
        encoder.synchronize()
        additions = list(zip(missing, computed, strict=True))
        cache.put_many(additions)
        existing.update(additions)
    forward_seconds = time.perf_counter() - forward_started
    vectors = np.vstack([existing[key] for key in keys])
    return vectors, {
        "requested_rows": len(texts),
        "unique_inputs": len(set(keys)),
        "computed_rows": len(missing),
        "reused_rows": len(texts) - len(missing),
        "seconds": time.perf_counter() - started,
        "compute_and_cache_write_seconds": forward_seconds,
        "scope": "Content hashing, SQLite cache lookup, missing-input model encoding, cache write and output assembly; model startup excluded.",
    }


class RayEmbeddingWorker:
    def __init__(self, model_path: str, spec_fields: dict, batch_size: int):
        self.encoder = LocalEncoder(model_path, EncoderSpec(**spec_fields))
        self.batch_size = batch_size

    def __call__(self, batch: dict) -> dict:
        values = [str(text) for text in batch["text"]]
        return {
            "position": batch["position"],
            "vector": self.encoder.encode(values, self.batch_size),
        }


def encode_ray(
    texts: list[str],
    lengths: list[int],
    model_path: str,
    spec: EncoderSpec,
    batch_size: int,
    layout: str,
    temp_dir: Path,
) -> tuple[np.ndarray, dict]:
    import ray

    if layout not in {"arrival", "token_length"}:
        raise ValueError("Ray layout must be arrival or token_length")
    order = (
        sorted(range(len(texts)), key=lambda i: (-lengths[i], i))
        if layout == "token_length"
        else list(range(len(texts)))
    )
    temp_dir.mkdir(parents=True, exist_ok=True)
    initialized_here = not ray.is_initialized()
    started = time.perf_counter()
    if initialized_here:
        ray.init(
            num_cpus=4,
            num_gpus=int(spec.device.startswith("cuda")),
            object_store_memory=256 * 1024**2,
            include_dashboard=False,
            log_to_driver=False,
            _temp_dir=str(temp_dir.resolve()),
        )
    startup = time.perf_counter() - started
    started = time.perf_counter()
    try:
        dataset = ray.data.from_items(
            [{"position": i, "text": texts[i]} for i in order], override_num_blocks=4
        )
        results = dataset.map_batches(
            RayEmbeddingWorker,
            batch_size=batch_size,
            fn_constructor_kwargs={
                "model_path": model_path,
                "spec_fields": spec.__dict__,
                "batch_size": batch_size,
            },
            compute=ray.data.ActorPoolStrategy(size=1),
            num_cpus=1,
            num_gpus=int(spec.device.startswith("cuda")),
        ).take_all()
        results.sort(key=lambda row: row["position"])
        vectors = np.asarray([row["vector"] for row in results], dtype=np.float32)
        elapsed = time.perf_counter() - started
        return vectors, {
            "layout": layout,
            "rows": len(texts),
            "seconds": elapsed,
            "rows_per_second": len(texts) / elapsed,
            "ray_startup_seconds": startup,
            "scope": "Ray Data job including actor/model startup, scheduling and result materialization. Not directly equivalent to warm in-process kernel time.",
        }
    finally:
        if initialized_here:
            ray.shutdown()
