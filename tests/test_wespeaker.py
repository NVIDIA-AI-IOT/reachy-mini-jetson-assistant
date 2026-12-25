# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import sys

import numpy as np
import pytest

from app import wespeaker


def _test_audio():
    times = np.arange(16000, dtype=np.float32) / 16000
    return 0.1 * np.sin(2 * np.pi * 220 * times).astype(np.float32)


def test_fbank_uses_16khz_we_speaker_feature_shape_and_cmvn():
    features = wespeaker.compute_fbank(_test_audio())

    assert features.shape == (98, 80)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features.mean(axis=0), 0.0, atol=1e-5)
    assert np.isfinite(features).all()


def test_onnx_tensor_names_are_read_from_model_and_embeddings_are_normalized(
    monkeypatch, tmp_path
):
    class FakeSession:
        def __init__(self, path, **kwargs):
            assert kwargs["providers"] == ["CPUExecutionProvider"]
            self.input = SimpleNamespace(name="feats", shape=[1, "frames", 80])
            self.output = SimpleNamespace(name="embs")
            self.feed = None

        def get_inputs(self):
            return [self.input]

        def get_outputs(self):
            return [self.output]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, names, feed):
            assert names == ["embs"]
            self.feed = feed
            return [np.array([[3.0, 4.0]], dtype=np.float32)]

    session = FakeSession("model", providers=["CPUExecutionProvider"])
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            get_available_providers=lambda: ["CPUExecutionProvider"],
            SessionOptions=lambda: SimpleNamespace(
                inter_op_num_threads=0, intra_op_num_threads=0
            ),
            InferenceSession=lambda *args, **kwargs: session,
        ),
    )
    monkeypatch.setattr(wespeaker, "SpeakerVoiceStore", lambda *_args: object())

    model_path = tmp_path / "model.onnx"
    model_path.touch()
    recognizer = wespeaker.WeSpeaker(
        enabled=True,
        provider="cpu",
        model_variant="c512",
        model_path=str(model_path),
        sample_rate=16000,
        num_mel_bins=80,
        embedding_dim=2,
        cosine_threshold=0.65,
        collection_name="speaker_voices",
        model_tag="test-c512",
        persist_dir=str(tmp_path / "db"),
    )
    assert recognizer.load()

    embedding = recognizer._embed(_test_audio())

    assert session.feed["feats"].shape == (1, 98, 80)
    np.testing.assert_allclose(embedding, [0.6, 0.8])


def test_unknown_speaker_is_not_saved_and_enrollment_requires_a_clip(capsys):
    class Store:
        def __init__(self):
            self.saved = []

        def match(self, _tag, _embedding):
            return "Alice", 0.64, 1

        def save(self, *args):
            self.saved.append(args)

    recognizer = wespeaker.WeSpeaker(
        enabled=True,
        provider="cpu",
        model_variant="c512",
        model_path="not-loaded.onnx",
        sample_rate=16000,
        num_mel_bins=80,
        embedding_dim=2,
        cosine_threshold=0.65,
        collection_name="speaker_voices",
        model_tag="test-c512",
        persist_dir="unused",
    )
    recognizer._session = SimpleNamespace(
        run=lambda *_args: [np.array([[1.0, 0.0]], dtype=np.float32)]
    )
    recognizer._input_name = "feats"
    recognizer._output_name = "embs"
    recognizer._store = Store()

    assert recognizer.identify(_test_audio()) == "unknown"
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 1
    assert "person_id=unknown" in output[0]
    assert "cosine_score=0.6400" in output[0]
    assert "threshold=0.6500" in output[0]
    assert "model_tag=test-c512" in output[0]
    assert "model_tag_count=1" in output[0]
    assert recognizer._store.saved == []

    with pytest.raises(RuntimeError, match="No voice clip"):
        recognizer.enroll_last("Alice")

    recognizer.remember_audio(_test_audio())
    assert recognizer.enroll_last("Alice")["person_id"] == "Alice"
    assert len(recognizer._store.saved) == 1


def test_chroma_voiceprints_are_filtered_by_model_tag(tmp_path):
    store = wespeaker.SpeakerVoiceStore(str(tmp_path), "speaker_voices")
    store.save("Alice", "ecapa512-test", np.array([1.0, 0.0], dtype=np.float32))

    person_id, similarity, model_tag_count = store.match(
        "ecapa512-test", np.array([0.99, 0.01], dtype=np.float32)
    )
    other_model_match = store.match(
        "ecapa1024-test", np.array([1.0, 0.0], dtype=np.float32)
    )

    assert person_id == "Alice"
    assert similarity > 0.99
    assert model_tag_count == 1
    assert other_model_match == (None, None, 0)


def test_speaker_collection_does_not_change_text_knowledge_collection(tmp_path):
    from app.rag import KnowledgeBase

    knowledge = KnowledgeBase(persist_dir=str(tmp_path))
    voices = wespeaker.SpeakerVoiceStore(str(tmp_path), "speaker_voices")
    voices.save("Alice", "ecapa512-test", np.array([1.0, 0.0], dtype=np.float32))

    assert knowledge._collection.name == "knowledge_llamacpp"
    assert knowledge.count() == 0
