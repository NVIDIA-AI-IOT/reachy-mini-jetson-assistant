# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU ONNX speaker embeddings and explicit, local voice enrollment."""

import hashlib
import threading
from pathlib import Path
from typing import Optional

import numpy as np


UNKNOWN_SPEAKER = "unknown"


def compute_fbank(
    audio: np.ndarray,
    sample_rate: int = 16000,
    num_mel_bins: int = 80,
) -> np.ndarray:
    """Compute WeSpeaker-compatible Kaldi fbank features and per-utterance CMN."""
    if sample_rate != 16000:
        raise ValueError("WeSpeaker models require 16 kHz audio")
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    waveform = waveform.reshape(-1)
    if not waveform.size:
        raise ValueError("audio clip is empty")
    if not np.isfinite(waveform).all():
        raise ValueError("audio clip contains non-finite samples")
    if np.max(np.abs(waveform)) > 1.5:
        waveform = waveform / 32768.0
    waveform = waveform * 32768.0

    frame_length = int(sample_rate * 0.025)
    frame_shift = int(sample_rate * 0.010)
    if waveform.size < frame_length:
        raise ValueError("audio clip must be at least 25 ms long")
    frame_count = 1 + (waveform.size - frame_length) // frame_shift
    frames = np.lib.stride_tricks.sliding_window_view(waveform, frame_length)[
        ::frame_shift
    ][:frame_count].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1].copy()
    window = np.hamming(frame_length).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, n=512, axis=1)
    power = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)

    def mel(hz):
        return 1127.0 * np.log1p(hz / 700.0)

    low_mel, high_mel = mel(20.0), mel(sample_rate / 2)
    mel_points = np.linspace(low_mel, high_mel, num_mel_bins + 2)
    frequencies = np.linspace(0.0, sample_rate / 2, power.shape[1])
    frequency_mels = mel(frequencies)
    filters = np.zeros((num_mel_bins, power.shape[1]), dtype=np.float32)
    for index in range(num_mel_bins):
        left, center, right = mel_points[index:index + 3]
        filters[index] = np.maximum(
            0.0,
            np.minimum(
                (frequency_mels - left) / (center - left),
                (right - frequency_mels) / (right - center),
            ),
        )
    energies = power @ filters.T
    features = np.log(np.maximum(energies, np.finfo(np.float32).tiny))
    features -= features.mean(axis=0, keepdims=True)
    return np.asarray(features, dtype=np.float32)


class SpeakerVoiceStore:
    """A Chroma collection isolated from the assistant's text knowledge base."""

    def __init__(self, persist_dir: str, collection_name: str):
        import chromadb
        from chromadb.config import Settings

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def save(self, person_id: str, model_tag: str, embedding: np.ndarray) -> None:
        voice_id = hashlib.sha256(
            f"{model_tag}\0{person_id}".encode("utf-8")
        ).hexdigest()
        self._collection.upsert(
            ids=[voice_id],
            embeddings=[embedding.tolist()],
            metadatas=[{"person_id": person_id, "model_tag": model_tag}],
        )

    def match(
        self, model_tag: str, embedding: np.ndarray
    ) -> tuple[Optional[str], Optional[float], int]:
        tagged_voices = self._collection.get(
            where={"model_tag": model_tag},
            include=["metadatas"],
        )
        model_tag_count = len(tagged_voices.get("ids") or [])
        if model_tag_count == 0:
            return None, None, 0
        result = self._collection.query(
            query_embeddings=[embedding.tolist()],
            n_results=1,
            where={"model_tag": model_tag},
            include=["metadatas", "distances"],
        )
        metadatas = result.get("metadatas") or [[]]
        distances = result.get("distances") or [[]]
        if not metadatas[0] or not distances[0]:
            return None, None, model_tag_count
        metadata = metadatas[0][0] or {}
        person_id = metadata.get("person_id")
        if not isinstance(person_id, str) or not person_id:
            return None, None, model_tag_count
        return person_id, 1.0 - float(distances[0][0]), model_tag_count


class WeSpeaker:
    """Lazy-loaded ONNX ECAPA speaker encoder and voiceprint matcher."""

    def __init__(
        self,
        *,
        enabled: bool,
        provider: str,
        model_variant: str,
        model_path: str,
        sample_rate: int,
        num_mel_bins: int,
        embedding_dim: int,
        cosine_threshold: float,
        collection_name: str,
        model_tag: str,
        persist_dir: str,
    ):
        self.enabled = enabled
        self.provider = provider
        self.model_variant = model_variant
        self.model_path = Path(model_path).expanduser()
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins
        self.embedding_dim = embedding_dim
        self.cosine_threshold = cosine_threshold
        self.collection_name = collection_name
        self.model_tag = model_tag
        self.persist_dir = persist_dir
        self._session = None
        self._input_name: Optional[str] = None
        self._output_name: Optional[str] = None
        self._store: Optional[SpeakerVoiceStore] = None
        self._last_audio: Optional[np.ndarray] = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        if not self.enabled:
            return False
        if self.provider != "cpu":
            raise ValueError("WeSpeaker provider must be 'cpu'")
        if self.model_variant not in {"c512", "c1024"}:
            raise ValueError("WeSpeaker model_variant must be 'c512' or 'c1024'")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"WeSpeaker ONNX model not found: {self.model_path}")

        import onnxruntime as ort

        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime has no CPUExecutionProvider")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if "CPUExecutionProvider" not in session.get_providers():
            raise RuntimeError("WeSpeaker did not initialize on CPU")
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise ValueError("WeSpeaker ONNX model must have one input and an output")
        input_info = inputs[0]
        output_info = outputs[0]
        input_shape = input_info.shape
        if len(input_shape) != 3 or (
            isinstance(input_shape[-1], int)
            and input_shape[-1] != self.num_mel_bins
        ):
            raise ValueError(
                f"Unexpected WeSpeaker input shape {input_shape!r}; "
                f"expected [batch, frames, {self.num_mel_bins}]"
            )
        self._session = session
        self._input_name = input_info.name
        self._output_name = output_info.name
        self._store = SpeakerVoiceStore(self.persist_dir, self.collection_name)
        return True

    def unload(self) -> None:
        self._session = None
        self._store = None
        self._input_name = None
        self._output_name = None

    def health_check(self) -> bool:
        return self._session is not None and self._store is not None

    def remember_audio(self, audio: np.ndarray) -> None:
        with self._lock:
            self._last_audio = np.asarray(audio, dtype=np.float32).reshape(-1).copy()

    def _embed(self, audio: np.ndarray) -> np.ndarray:
        if self._session is None or self._input_name is None or self._output_name is None:
            raise RuntimeError("WeSpeaker model is not loaded")
        features = compute_fbank(
            audio,
            sample_rate=self.sample_rate,
            num_mel_bins=self.num_mel_bins,
        )
        output = self._session.run(
            [self._output_name],
            {self._input_name: features[np.newaxis, :, :]},
        )[0]
        embedding = np.asarray(output, dtype=np.float32).reshape(-1)
        if embedding.size != self.embedding_dim:
            raise ValueError(
                f"WeSpeaker returned {embedding.size} dimensions; "
                f"expected {self.embedding_dim}"
            )
        norm = float(np.linalg.norm(embedding))
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("WeSpeaker returned an invalid embedding")
        return embedding / norm

    def identify(self, audio: np.ndarray) -> str:
        if self._session is None or self._store is None:
            return UNKNOWN_SPEAKER
        embedding = self._embed(audio)
        person_id, similarity, model_tag_count = self._store.match(
            self.model_tag, embedding
        )
        resolved_person_id = (
            person_id
            if person_id is not None
            and similarity is not None
            and similarity >= self.cosine_threshold
            else UNKNOWN_SPEAKER
        )
        score = f"{similarity:.4f}" if similarity is not None else "n/a"
        print(
            f"WeSpeaker match: person_id={resolved_person_id} "
            f"cosine_score={score} threshold={self.cosine_threshold:.4f} "
            f"model_tag={self.model_tag} model_tag_count={model_tag_count}",
            flush=True,
        )
        if person_id is None or similarity is None:
            return UNKNOWN_SPEAKER
        if similarity < self.cosine_threshold:
            return UNKNOWN_SPEAKER
        return person_id

    def enroll_last(self, person_id: str) -> dict:
        if self._session is None or self._store is None:
            raise RuntimeError("WeSpeaker enrollment is unavailable")
        label = " ".join(person_id.split())
        if not label or len(label) > 64:
            raise ValueError("person_id must contain 1 to 64 characters")
        with self._lock:
            audio = None if self._last_audio is None else self._last_audio.copy()
        if audio is None:
            raise RuntimeError("No voice clip is buffered yet")
        embedding = self._embed(audio)
        self._store.save(label, self.model_tag, embedding)
        return {"person_id": label, "model_tag": self.model_tag}
