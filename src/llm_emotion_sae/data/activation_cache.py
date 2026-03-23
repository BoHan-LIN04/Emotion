from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CachePaths:
    root: Path

    @property
    def activations(self) -> Path:
        return self.root / "activations.f16.mmap"

    @property
    def sample_ids(self) -> Path:
        return self.root / "sample_ids.i32.mmap"

    @property
    def token_ids(self) -> Path:
        return self.root / "token_ids.i32.mmap"

    @property
    def token_positions(self) -> Path:
        return self.root / "token_positions.i32.mmap"

    @property
    def labels(self) -> Path:
        return self.root / "labels.u8.mmap"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata.json"


class ActivationCacheWriter:
    def __init__(self, root: str | Path, num_tokens: int, hidden_size: int, num_labels: int) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.paths = CachePaths(self.root)
        self.num_tokens = int(num_tokens)
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.offset = 0

        self._activations = np.memmap(
            self.paths.activations,
            dtype=np.float16,
            mode="w+",
            shape=(self.num_tokens, self.hidden_size),
        )
        self._sample_ids = np.memmap(
            self.paths.sample_ids,
            dtype=np.int32,
            mode="w+",
            shape=(self.num_tokens,),
        )
        self._token_ids = np.memmap(
            self.paths.token_ids,
            dtype=np.int32,
            mode="w+",
            shape=(self.num_tokens,),
        )
        self._token_positions = np.memmap(
            self.paths.token_positions,
            dtype=np.int32,
            mode="w+",
            shape=(self.num_tokens,),
        )
        self._labels = np.memmap(
            self.paths.labels,
            dtype=np.uint8,
            mode="w+",
            shape=(self.num_tokens, self.num_labels),
        )

    def write_batch(
        self,
        activations: np.ndarray,
        sample_ids: np.ndarray,
        token_ids: np.ndarray,
        token_positions: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        batch_size = int(activations.shape[0])
        end = self.offset + batch_size
        if end > self.num_tokens:
            raise RuntimeError(f"Cache overflow: {end} > {self.num_tokens}")

        self._activations[self.offset : end] = activations.astype(np.float16, copy=False)
        self._sample_ids[self.offset : end] = sample_ids.astype(np.int32, copy=False)
        self._token_ids[self.offset : end] = token_ids.astype(np.int32, copy=False)
        self._token_positions[self.offset : end] = token_positions.astype(np.int32, copy=False)
        self._labels[self.offset : end] = labels.astype(np.uint8, copy=False)
        self.offset = end

    def scale_activations(self, scale: float, chunk_size: int = 200_000) -> None:
        if scale == 1.0:
            return
        for start in range(0, self.num_tokens, chunk_size):
            end = min(start + chunk_size, self.num_tokens)
            block = self._activations[start:end].astype(np.float32)
            block *= scale
            self._activations[start:end] = block.astype(np.float16)

    def flush(self) -> None:
        self._activations.flush()
        self._sample_ids.flush()
        self._token_ids.flush()
        self._token_positions.flush()
        self._labels.flush()

    def write_metadata(self, payload: dict) -> None:
        payload = dict(payload)
        payload.update(
            {
                "num_tokens": self.num_tokens,
                "hidden_size": self.hidden_size,
                "num_labels": self.num_labels,
                "written_tokens": self.offset,
            }
        )
        with self.paths.metadata.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


class ActivationCacheReader:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.paths = CachePaths(self.root)
        with self.paths.metadata.open("r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.num_tokens = int(self.meta["written_tokens"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.num_labels = int(self.meta["num_labels"])

        self.activations = np.memmap(
            self.paths.activations,
            dtype=np.float16,
            mode="r",
            shape=(self.num_tokens, self.hidden_size),
        )
        self.sample_ids = np.memmap(
            self.paths.sample_ids,
            dtype=np.int32,
            mode="r",
            shape=(self.num_tokens,),
        )
        self.token_ids = np.memmap(
            self.paths.token_ids,
            dtype=np.int32,
            mode="r",
            shape=(self.num_tokens,),
        )
        self.token_positions = np.memmap(
            self.paths.token_positions,
            dtype=np.int32,
            mode="r",
            shape=(self.num_tokens,),
        )
        self.labels = np.memmap(
            self.paths.labels,
            dtype=np.uint8,
            mode="r",
            shape=(self.num_tokens, self.num_labels),
        )

    def iter_slices(self, batch_size: int):
        for start in range(0, self.num_tokens, batch_size):
            yield slice(start, min(start + batch_size, self.num_tokens))

