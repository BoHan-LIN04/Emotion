from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm


PRESET_SPLITS: dict[str, dict[str, int | None]] = {
    "tiny_256": {"train": 192, "validation": 32, "test": 32},
    "small_20k": {"train": 16_000, "validation": 2_000, "test": 2_000},
    "medium_40k": {"train": 32_000, "validation": 4_000, "test": 4_000},
    "full_all": {"train": None, "validation": None, "test": None},
}

DEFAULT_EMOTIONS = ["anger", "fear", "joy", "love", "sadness", "surprise"]


@dataclass
class EmotionRecord:
    source_id: str
    text: str
    emotion: str
    label_id: int
    metadata: dict[str, Any]


def _load_dataset(name: str, split: str):
    from datasets import load_dataset

    return load_dataset(name, split=split)


def _infer_text_field(columns: list[str]) -> str:
    for candidate in ["text", "content", "prompt", "utterance", "sentence"]:
        if candidate in columns:
            return candidate
    raise ValueError(f"Could not infer text field from columns={columns}")


def _infer_emotion_field(columns: list[str]) -> str:
    for candidate in ["emotion_assigned", "emotion", "label", "labels"]:
        if candidate in columns:
            return candidate
    raise ValueError(f"Could not infer emotion field from columns={columns}")


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_emotion(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, list) and value:
        return _normalize_emotion(value[0])
    if isinstance(value, dict):
        for key in ["emotion_assigned", "emotion", "label"]:
            if key in value:
                return _normalize_emotion(value[key])
    return str(value).strip().lower()


def load_llm_emotion_records(
    dataset_name: str = "jzhang92/LLM-Emotion",
    split: str = "train",
    *,
    allowed_emotions: list[str] | None = None,
    excluded_emotions: tuple[str, ...] = ("none", ""),
) -> tuple[list[EmotionRecord], dict[str, Any]]:
    dataset = _load_dataset(dataset_name, split=split)
    columns = list(dataset.column_names)
    text_field = _infer_text_field(columns)
    emotion_field = _infer_emotion_field(columns)

    raw_rows: list[tuple[str, str, dict[str, Any]]] = []
    counter: Counter[str] = Counter()

    for idx, row in enumerate(tqdm(dataset, desc="load_llm_emotion_dataset")):
        text = _normalize_text(row.get(text_field))
        emotion = _normalize_emotion(row.get(emotion_field))
        if not text or emotion in excluded_emotions:
            continue
        source_id = str(row.get("id", idx))
        metadata = {k: row[k] for k in columns if k not in {text_field, emotion_field}}
        raw_rows.append((source_id, text, {"emotion": emotion, **metadata}))
        counter[emotion] += 1

    if allowed_emotions is None:
        available = [emotion for emotion in DEFAULT_EMOTIONS if counter[emotion] > 0]
        if len(available) >= 3:
            allowed_emotions = available
        else:
            allowed_emotions = [
                emotion
                for emotion, _ in counter.most_common(6)
                if emotion not in excluded_emotions
            ]

    label_names = list(allowed_emotions)
    label_to_id = {name: idx for idx, name in enumerate(label_names)}
    records: list[EmotionRecord] = []
    for source_id, text, metadata in raw_rows:
        emotion = str(metadata["emotion"])
        if emotion not in label_to_id:
            continue
        records.append(
            EmotionRecord(
                source_id=source_id,
                text=text,
                emotion=emotion,
                label_id=label_to_id[emotion],
                metadata={k: v for k, v in metadata.items() if k != "emotion"},
            )
        )

    info = {
        "dataset_name": dataset_name,
        "split": split,
        "text_field": text_field,
        "emotion_field": emotion_field,
        "label_names": label_names,
        "raw_counts": dict(counter),
        "kept_records": len(records),
    }
    return records, info


def _allocate_counts(total: int, labels: list[str], available: dict[str, int]) -> dict[str, int]:
    if total <= 0:
        return {label: 0 for label in labels}

    base = total // len(labels)
    counts = {label: min(base, available[label]) for label in labels}
    used = sum(counts.values())
    remaining = total - used

    while remaining > 0:
        progress = False
        for label in labels:
            if counts[label] < available[label]:
                counts[label] += 1
                remaining -= 1
                progress = True
                if remaining == 0:
                    break
        if not progress:
            break
    return counts


def _stratified_sample(records: list[EmotionRecord], total: int, seed: int) -> list[EmotionRecord]:
    by_label: dict[str, list[EmotionRecord]] = defaultdict(list)
    for record in records:
        by_label[record.emotion].append(record)

    rng = random.Random(seed)
    for rows in by_label.values():
        rng.shuffle(rows)

    labels = sorted(by_label.keys())
    available = {label: len(by_label[label]) for label in labels}
    if total >= sum(available.values()):
        return [item for label in labels for item in by_label[label]]

    counts = _allocate_counts(total=total, labels=labels, available=available)
    sampled: list[EmotionRecord] = []
    for label in labels:
        sampled.extend(by_label[label][: counts[label]])
    rng.shuffle(sampled)
    return sampled


def build_split_records(
    records: list[EmotionRecord],
    preset: str,
    seed: int,
) -> dict[str, list[EmotionRecord]]:
    if preset not in PRESET_SPLITS:
        raise ValueError(f"Unknown preset: {preset}")

    target = PRESET_SPLITS[preset]
    rng = random.Random(seed)

    if target["train"] is None:
        by_label: dict[str, list[EmotionRecord]] = defaultdict(list)
        for record in records:
            by_label[record.emotion].append(record)
        for rows in by_label.values():
            rng.shuffle(rows)

        splits = {"train": [], "validation": [], "test": []}
        for rows in by_label.values():
            total = len(rows)
            n_train = int(math.floor(total * 0.8))
            n_val = int(math.floor(total * 0.1))
            n_test = total - n_train - n_val
            splits["train"].extend(rows[:n_train])
            splits["validation"].extend(rows[n_train : n_train + n_val])
            splits["test"].extend(rows[n_train + n_val : n_train + n_val + n_test])
        for split_rows in splits.values():
            rng.shuffle(split_rows)
        return splits

    total_needed = sum(int(target[split]) for split in ["train", "validation", "test"])
    subset = _stratified_sample(records, total_needed, seed=seed)
    train_count = int(target["train"])
    val_count = int(target["validation"])

    train_split = _stratified_sample(subset, train_count, seed=seed)
    train_keys = {(row.source_id, row.text) for row in train_split}
    remaining = [row for row in subset if (row.source_id, row.text) not in train_keys]

    val_split = _stratified_sample(remaining, val_count, seed=seed + 1)
    val_keys = {(row.source_id, row.text) for row in val_split}
    test_split = [row for row in remaining if (row.source_id, row.text) not in val_keys]

    rng.shuffle(train_split)
    rng.shuffle(val_split)
    rng.shuffle(test_split)
    return {"train": train_split, "validation": val_split, "test": test_split}


def _label_distribution(records: list[EmotionRecord]) -> dict[str, int]:
    counter: Counter[str] = Counter(record.emotion for record in records)
    return dict(sorted(counter.items()))


def write_split_files(
    output_dir: str | Path,
    split_records: dict[str, list[EmotionRecord]],
    info: dict[str, Any],
    preset: str,
    seed: int,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    label_names = info["label_names"]
    label_to_id = {name: idx for idx, name in enumerate(label_names)}

    manifest = {
        "preset": preset,
        "seed": seed,
        "dataset_name": info["dataset_name"],
        "dataset_split": info["split"],
        "label_names": label_names,
        "label_to_id": label_to_id,
        "text_field": info["text_field"],
        "emotion_field": info["emotion_field"],
        "raw_counts": info["raw_counts"],
        "kept_records": info["kept_records"],
        "splits": {},
    }

    for split_name, records in split_records.items():
        split_path = output / f"{split_name}.jsonl"
        with split_path.open("w", encoding="utf-8") as f:
            for idx, record in enumerate(records):
                row = {
                    "sample_id": idx,
                    "source_id": record.source_id,
                    "text": record.text,
                    "emotion": record.emotion,
                    "label_id": record.label_id,
                    "metadata": record.metadata,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        manifest["splits"][split_name] = {
            "path": str(split_path),
            "num_records": len(records),
            "label_distribution": _label_distribution(records),
        }

    with (output / "split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    with (output / "labels.json").open("w", encoding="utf-8") as f:
        json.dump({"label_names": label_names, "label_to_id": label_to_id}, f, ensure_ascii=False, indent=2)

    return manifest


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows
