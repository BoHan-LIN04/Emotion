from __future__ import annotations

import numpy as np

from llm_emotion_sae.data.activation_cache import ActivationCacheReader, ActivationCacheWriter


def test_activation_cache_roundtrip(tmp_path):
    writer = ActivationCacheWriter(tmp_path, num_tokens=4, hidden_size=3, num_labels=2)
    writer.write_batch(
        activations=np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        sample_ids=np.asarray([0, 1], dtype=np.int32),
        token_ids=np.asarray([11, 12], dtype=np.int32),
        token_positions=np.asarray([0, 1], dtype=np.int32),
        labels=np.asarray([[1, 0], [0, 1]], dtype=np.uint8),
    )
    writer.scale_activations(2.0)
    writer.flush()
    writer.write_metadata({"hello": "world"})

    reader = ActivationCacheReader(tmp_path)
    assert reader.num_tokens == 2
    np.testing.assert_allclose(reader.activations[:2].astype(np.float32), np.asarray([[2, 4, 6], [8, 10, 12]], dtype=np.float32))
    np.testing.assert_array_equal(reader.sample_ids[:2], np.asarray([0, 1], dtype=np.int32))
