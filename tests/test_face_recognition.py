# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import numpy as np

from app.face_detector import FaceDetector
from app.face_recognition import FaceRecognitionGallery


class FakeYuNet:
    def __init__(self):
        self.calls = 0

    def setInputSize(self, _size):
        pass

    def detect(self, _frame):
        self.calls += 1
        row = np.arange(15, dtype=np.float32).reshape(1, 15)
        row[0, :4] = [10, 20, 30, 40]
        row[0, 14] = 0.9
        return None, row


def test_yunet_detect_all_scales_boxes_and_landmarks_back_to_source():
    detector = FaceDetector()
    detector._detector = FakeYuNet()

    faces = detector.detect_all(np.zeros((1080, 1920, 3), dtype=np.uint8))

    assert faces.shape == (1, 15)
    assert faces[0, :14].tolist() == [
        30, 60, 90, 120, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39
    ]
    assert faces[0, 14] == 0.9


def test_gallery_cache_reembeds_only_new_or_modified_reference_images(
    tmp_path, monkeypatch
):
    import cv2

    class FakeSFace:
        @classmethod
        def create(cls, _model_path, _config):
            return cls()

        def alignCrop(self, image, _face):
            return image

        def feature(self, _aligned):
            return np.ones((1, 128), dtype=np.float32)

        def match(self, _left, _right, _method):
            return 0.9

    monkeypatch.setattr(cv2, "FaceRecognizerSF", FakeSFace, raising=False)
    root = tmp_path / "faces"
    photo = root / "User" / "portrait.png"
    photo.parent.mkdir(parents=True)
    assert cv2.imwrite(str(photo), np.full((32, 32, 3), 127, dtype=np.uint8))

    detector = FaceDetector()
    detector._detector = FakeYuNet()
    model = tmp_path / "sface.onnx"
    model.write_bytes(b"test model stub")
    cache = root / "gallery_embeddings.npz"

    first = FaceRecognitionGallery(detector, model, root, cache)
    assert first.load()
    assert detector._detector.calls == 1
    live_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    live_faces = np.zeros((1, 15), dtype=np.float32)
    assert first.identify_faces(live_frame, live_faces) == ["User"]
    first.cosine_threshold = 0.95
    assert first.identify_faces(live_frame, live_faces) == [None]

    second = FaceRecognitionGallery(detector, model, root, cache)
    assert second.load()
    assert detector._detector.calls == 1
    with np.load(cache, allow_pickle=False) as data:
        assert data["filenames"].tolist() == ["User/portrait.png"]
        assert data["labels"].tolist() == ["User"]
        assert data["embeddings"].shape == (1, 128)

    stat = photo.stat()
    os.utime(photo, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    modified = FaceRecognitionGallery(detector, model, root, cache)
    assert modified.load()
    assert detector._detector.calls == 2

    carer_photo = root / "Carer" / "portrait.png"
    carer_photo.parent.mkdir()
    assert cv2.imwrite(
        str(carer_photo), np.full((32, 32, 3), 180, dtype=np.uint8)
    )
    third = FaceRecognitionGallery(detector, model, root, cache)
    assert third.load()
    assert detector._detector.calls == 3
    assert third.reference_count == 2
