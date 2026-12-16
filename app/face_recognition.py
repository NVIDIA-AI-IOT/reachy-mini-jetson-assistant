# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local OpenCV SFace recognition using YuNet detections and a disk gallery."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.face_detector import FaceDetector

_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_EMBEDDING_SIZE = 128


class FaceRecognitionGallery:
    """Cache reference-photo SFace features and match live faces in memory."""

    def __init__(
        self,
        detector: FaceDetector,
        model_path: str | Path,
        gallery_dir: str | Path,
        cache_file: str | Path,
        cosine_threshold: float = 0.38,
    ):
        self._detector = detector
        self.model_path = Path(model_path)
        self.gallery_dir = Path(gallery_dir)
        self.cache_file = Path(cache_file)
        self.cosine_threshold = float(cosine_threshold)
        self._recognizer = None
        self._filenames: list[str] = []
        self._labels: list[str] = []
        self._embeddings = np.empty((0, _EMBEDDING_SIZE), dtype=np.float32)
        self._cache_invalid = False

    @property
    def reference_count(self) -> int:
        return len(self._filenames)

    def load(self) -> bool:
        """Load SFace and refresh embeddings only for changed gallery photos."""
        if not hasattr(cv2, "FaceRecognizerSF"):
            print(
                "FaceRecognition: this OpenCV build has no FaceRecognizerSF; "
                "install an OpenCV build with the face recognizer API"
            )
            return False
        if not self._ensure_model():
            return False
        try:
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.model_path), "")
            self._refresh_gallery()
        except Exception as exc:
            self._recognizer = None
            print(f"FaceRecognition: load failed: {exc}")
            return False
        return True

    def identify_faces(
        self, frame: np.ndarray, faces: np.ndarray
    ) -> list[Optional[str]]:
        """Return the best thresholded identity for each YuNet row."""
        if self._recognizer is None or faces is None:
            return []
        results: list[Optional[str]] = []
        if not self._filenames:
            return [None] * len(faces)

        for face in faces:
            try:
                feature = self._extract_feature(frame, face)
                best_label = None
                best_score = float("-inf")
                for label, gallery_feature in zip(self._labels, self._embeddings):
                    score = float(
                        self._recognizer.match(
                            feature,
                            gallery_feature.reshape(1, -1),
                            cv2.FaceRecognizerSF_FR_COSINE,
                        )
                    )
                    if score > best_score:
                        best_label, best_score = label, score
                results.append(
                    best_label if best_score >= self.cosine_threshold else None
                )
            except Exception as exc:
                print(f"FaceRecognition: live face match failed: {exc}")
                results.append(None)
        return results

    def unload(self) -> None:
        self._recognizer = None
        self._embeddings = np.empty((0, _EMBEDDING_SIZE), dtype=np.float32)
        self._filenames.clear()
        self._labels.clear()

    def _ensure_model(self) -> bool:
        if self.model_path.is_file():
            return True
        try:
            import httpx
        except ImportError:
            print("FaceRecognition: install httpx to download the SFace model")
            return False

        temporary = self.model_path.with_name(self.model_path.name + ".download")
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"FaceRecognition: downloading SFace model to {self.model_path}")
            with httpx.stream(
                "GET", _MODEL_URL, follow_redirects=True, timeout=180.0
            ) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_bytes(chunk_size=262144):
                        output.write(chunk)
            if temporary.stat().st_size < 1_000_000:
                raise ValueError("downloaded SFace model is unexpectedly small")
            os.replace(temporary, self.model_path)
            return True
        except Exception as exc:
            print(f"FaceRecognition: model download failed: {exc}")
            temporary.unlink(missing_ok=True)
            return False

    def _refresh_gallery(self) -> None:
        self.gallery_dir.mkdir(parents=True, exist_ok=True)
        cached = self._read_cache()
        current: dict[str, tuple[int, str, np.ndarray]] = {}
        changed = self._cache_invalid

        image_paths = sorted(
            path
            for path in self.gallery_dir.rglob("*")
            if (
                path.is_file()
                and path.suffix.lower() in _IMAGE_SUFFIXES
                and len(path.relative_to(self.gallery_dir).parts) >= 2
            )
        )
        current_names = {
            path.relative_to(self.gallery_dir).as_posix() for path in image_paths
        }
        if current_names != set(cached):
            changed = True

        for path in image_paths:
            relative = path.relative_to(self.gallery_dir).as_posix()
            label = path.relative_to(self.gallery_dir).parts[0]
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError as exc:
                print(f"FaceRecognition: cannot stat {path}: {exc}")
                continue
            old = cached.get(relative)
            if old is not None and old[0] == mtime_ns and old[1] == label:
                current[relative] = old
                continue

            changed = True
            embedding = self._embed_reference(path)
            if embedding is not None:
                current[relative] = (mtime_ns, label, embedding)

        if changed or not self.cache_file.exists():
            self._write_cache(current)
        ordered = sorted(current.items())
        self._filenames = [name for name, _ in ordered]
        self._labels = [entry[1] for _, entry in ordered]
        self._embeddings = (
            np.stack([entry[2] for _, entry in ordered]).astype(np.float32)
            if ordered else np.empty((0, _EMBEDDING_SIZE), dtype=np.float32)
        )
        print(
            f"FaceRecognition: {len(self._filenames)} reference photo(s) loaded "
            f"from {self.gallery_dir}"
        )

    def _read_cache(self) -> dict[str, tuple[int, str, np.ndarray]]:
        if not self.cache_file.is_file():
            return {}
        try:
            with np.load(self.cache_file, allow_pickle=False) as data:
                filenames = data["filenames"].astype(str)
                mtimes = data["mtimes_ns"].astype(np.int64)
                labels = data["labels"].astype(str)
                embeddings = data["embeddings"].astype(np.float32)
            if (
                len(filenames) != len(mtimes)
                or len(filenames) != len(labels)
                or embeddings.shape != (len(filenames), _EMBEDDING_SIZE)
                or not np.isfinite(embeddings).all()
            ):
                raise ValueError("cache arrays have invalid dimensions or values")
            return {
                name: (int(mtime), label, embedding.copy())
                for name, mtime, label, embedding
                in zip(filenames, mtimes, labels, embeddings)
            }
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            self._cache_invalid = True
            print(f"FaceRecognition: ignoring invalid embedding cache: {exc}")
            return {}

    def _write_cache(
        self, entries: dict[str, tuple[int, str, np.ndarray]]
    ) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(entries.items())
        temporary = self.cache_file.with_name(self.cache_file.name + ".tmp")
        try:
            with temporary.open("wb") as output:
                np.savez_compressed(
                    output,
                    filenames=np.asarray([name for name, _ in ordered], dtype=str),
                    mtimes_ns=np.asarray(
                        [entry[0] for _, entry in ordered], dtype=np.int64
                    ),
                    labels=np.asarray([entry[1] for _, entry in ordered], dtype=str),
                    embeddings=(
                        np.stack([entry[2] for _, entry in ordered]).astype(np.float32)
                        if ordered else np.empty((0, _EMBEDDING_SIZE), dtype=np.float32)
                    ),
                )
            os.replace(temporary, self.cache_file)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            print(f"FaceRecognition: cannot write embedding cache: {exc}")

    def _embed_reference(self, path: Path) -> Optional[np.ndarray]:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"FaceRecognition: cannot decode reference photo {path}")
            return None
        faces = self._detector.detect_all(image)
        if faces is None or len(faces) == 0:
            print(f"FaceRecognition: no face found in reference photo {path}")
            return None
        face = max(
            faces,
            key=lambda row: max(0.0, float(row[2])) * max(0.0, float(row[3])),
        )
        try:
            return self._extract_feature(image, face).reshape(_EMBEDDING_SIZE)
        except Exception as exc:
            print(f"FaceRecognition: cannot embed reference photo {path}: {exc}")
            return None

    def _extract_feature(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        row = np.asarray(face, dtype=np.float32).reshape(1, -1)
        aligned = self._recognizer.alignCrop(frame, row)
        feature = np.asarray(self._recognizer.feature(aligned), dtype=np.float32)
        if feature.size != _EMBEDDING_SIZE or not np.isfinite(feature).all():
            raise ValueError("SFace returned an invalid embedding")
        return feature.reshape(1, _EMBEDDING_SIZE)
