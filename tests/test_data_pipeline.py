from __future__ import annotations

from llm_emotion_sae.data.llm_emotion import EmotionRecord, build_split_records


def make_records():
    labels = ["anger", "fear", "joy", "love", "sadness", "surprise"]
    records = []
    for label_idx, label in enumerate(labels):
        for idx in range(50):
            records.append(
                EmotionRecord(
                    source_id=f"{label}-{idx}",
                    text=f"{label} text {idx}",
                    emotion=label,
                    label_id=label_idx,
                    metadata={},
                )
            )
    return records


def test_build_split_records_tiny_is_reproducible():
    records = make_records()
    split_a = build_split_records(records, preset="tiny_256", seed=123)
    split_b = build_split_records(records, preset="tiny_256", seed=123)

    assert len(split_a["train"]) == 192
    assert len(split_a["validation"]) == 32
    assert len(split_a["test"]) == 32
    assert [row.source_id for row in split_a["train"]] == [row.source_id for row in split_b["train"]]
