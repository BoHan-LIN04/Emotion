from __future__ import annotations

import csv
import heapq
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from llm_emotion_sae.data.activation_cache import ActivationCacheReader
from llm_emotion_sae.sae.standard_sae import StandardSAE


def load_samples(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


@torch.inference_mode()
def compute_feature_statistics(
    cache: ActivationCacheReader,
    sae: StandardSAE,
    device: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    num_labels = cache.num_labels
    num_features = sae.num_features

    activation_sum = np.zeros((num_labels, num_features), dtype=np.float64)
    active_sum = np.zeros((num_labels, num_features), dtype=np.float64)
    active_count = np.zeros((num_features,), dtype=np.float64)
    feature_max = np.zeros((num_features,), dtype=np.float32)
    label_counts = np.zeros((num_labels,), dtype=np.float64)

    for sl in tqdm(cache.iter_slices(batch_size), desc="feature_stats_pass"):
        x = torch.from_numpy(cache.activations[sl].astype(np.float32)).to(device)
        labels = cache.labels[sl].astype(np.float32)
        codes = sae.encode(x).detach().cpu().numpy()

        feature_max = np.maximum(feature_max, codes.max(axis=0))
        active = codes > 0
        active_count += active.sum(axis=0)
        label_counts += labels.sum(axis=0)

        for label_idx in range(num_labels):
            mask = labels[:, label_idx] > 0.5
            if not np.any(mask):
                continue
            activation_sum[label_idx] += codes[mask].sum(axis=0)
            active_sum[label_idx] += active[mask].sum(axis=0)

    return {
        "activation_sum": activation_sum,
        "active_sum": active_sum,
        "active_count": active_count,
        "feature_max": feature_max,
        "label_counts": label_counts,
    }


def build_feature_table(
    stats: dict[str, np.ndarray],
    label_names: list[str],
    total_tokens: int,
    eps: float = 1e-8,
) -> list[dict[str, Any]]:
    activation_sum = stats["activation_sum"]
    active_sum = stats["active_sum"]
    active_count = stats["active_count"]
    feature_max = stats["feature_max"]
    label_counts = stats["label_counts"]

    num_labels, num_features = activation_sum.shape
    total_activation = activation_sum.sum(axis=0)
    total_active = np.maximum(active_sum.sum(axis=0), eps)

    rows: list[dict[str, Any]] = []
    for fid in range(num_features):
        best_label_idx = int(np.argmax(activation_sum[:, fid]))
        label_name = label_names[best_label_idx]
        target_mean = activation_sum[best_label_idx, fid] / max(label_counts[best_label_idx], 1.0)
        other_count = max(float(label_counts.sum() - label_counts[best_label_idx]), 1.0)
        other_mean = (total_activation[fid] - activation_sum[best_label_idx, fid]) / other_count
        log_odds = float(np.log((target_mean + eps) / (other_mean + eps)))
        purity = float(activation_sum[best_label_idx, fid] / max(total_activation[fid], eps))
        density = float(active_count[fid] / max(total_tokens, 1))
        active_purity = float(active_sum[best_label_idx, fid] / total_active[fid])

        rows.append(
            {
                "feature_id": fid,
                "best_label": label_name,
                "best_label_idx": best_label_idx,
                "target_mean": float(target_mean),
                "other_mean": float(other_mean),
                "log_odds": log_odds,
                "activation_density": density,
                "category_purity": purity,
                "active_purity": active_purity,
                "max_activation": float(feature_max[fid]),
                "active_token_count": int(active_count[fid]),
            }
        )
    return rows


def select_top_features_per_label(
    feature_rows: list[dict[str, Any]],
    label_names: list[str],
    top_n: int,
) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in feature_rows:
        by_label[row["best_label"]].append(row)

    selected: list[dict[str, Any]] = []
    for label in label_names:
        candidates = sorted(
            by_label.get(label, []),
            key=lambda row: (row["log_odds"], row["category_purity"], row["max_activation"]),
            reverse=True,
        )[:top_n]
        for rank, row in enumerate(candidates, start=1):
            selected.append(
                {
                    **row,
                    "label": label,
                    "rank": rank,
                }
            )
    return selected


@torch.inference_mode()
def collect_top_examples(
    cache: ActivationCacheReader,
    sae: StandardSAE,
    tracked_features: list[int],
    samples: list[dict[str, Any]],
    *,
    batch_size: int,
    top_examples: int,
    device: str,
) -> dict[int, list[dict[str, Any]]]:
    tracked = np.array(sorted(set(int(fid) for fid in tracked_features)), dtype=np.int32)
    heaps: dict[int, list[tuple[float, int, int]]] = defaultdict(list)

    for sl in tqdm(cache.iter_slices(batch_size), desc="top_examples_pass"):
        x = torch.from_numpy(cache.activations[sl].astype(np.float32)).to(device)
        codes = sae.encode(x).detach().cpu().numpy()
        values = codes[:, tracked]
        rows, cols = np.where(values > 0)

        sample_ids = cache.sample_ids[sl]
        token_positions = cache.token_positions[sl]
        for row_idx, col_idx in zip(rows.tolist(), cols.tolist()):
            fid = int(tracked[col_idx])
            item = (
                float(values[row_idx, col_idx]),
                int(sample_ids[row_idx]),
                int(token_positions[row_idx]),
            )
            heap = heaps[fid]
            if len(heap) < top_examples:
                heapq.heappush(heap, item)
            elif item[0] > heap[0][0]:
                heapq.heapreplace(heap, item)

    result: dict[int, list[dict[str, Any]]] = {}
    for fid, heap in heaps.items():
        best = sorted(heap, key=lambda item: item[0], reverse=True)
        rows = []
        for activation, sample_id, token_position in best:
            sample = samples[sample_id]
            rows.append(
                {
                    "activation": activation,
                    "sample_id": sample_id,
                    "token_position": token_position,
                    "text": sample["text"],
                    "emotion": sample["emotion"],
                    "label_id": sample["label_id"],
                }
            )
        result[fid] = rows
    return result


def save_feature_rows_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

