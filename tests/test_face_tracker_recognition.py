# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from app.face_tracker import FaceTracker


class FakeMovementManager:
    def reset(self):
        pass


class FakeCamera:
    def read_raw_live(self):
        return np.zeros((480, 640, 3), dtype=np.uint8)


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces

    def detect_all(self, _frame):
        return self.faces

    def detect(self, _frame):
        raise AssertionError("recognition path must reuse YuNet's multi-face rows")


class FakeRecognizer:
    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def identify_faces(self, _frame, faces):
        self.calls += 1
        assert len(faces) == len(self.results[0])
        return self.results.pop(0)


def _faces(*boxes):
    rows = np.zeros((len(boxes), 15), dtype=np.float32)
    for row, (x, y, width, height) in zip(rows, boxes):
        row[:4] = [x, y, width, height]
    return rows


def _tracker(recognizer, **kwargs):
    options = {
        "recognizer": recognizer,
        "recognition_check_interval_secs": 2.5,
        "recognition_confirm_hits": 2,
        "motion_enabled": False,
    }
    options.update(kwargs)
    return FaceTracker(None, None, FakeMovementManager(), **options)


def test_recognition_is_entry_and_interval_driven_and_confirms_before_greeting():
    recognizer = FakeRecognizer([["User"], ["User"]])
    busy = {"value": True}
    greetings = []
    tracker = _tracker(
        recognizer,
        recognition_busy=lambda: busy["value"],
        on_greeting=lambda name: greetings.append(name) or True,
    )
    faces = _faces((10, 10, 50, 50))

    tracker._update_recognition(None, faces, 100.0)
    assert recognizer.calls == 0
    assert tracker._recognition_pending_entry

    busy["value"] = False
    tracker._update_recognition(None, faces, 101.0)
    tracker._update_recognition(None, faces, 102.0)
    assert recognizer.calls == 1
    assert tracker.visible_recognized_names == ()
    assert greetings == []

    tracker._update_recognition(None, faces, 103.5)
    assert recognizer.calls == 2
    assert tracker.visible_recognized_names == ("User",)
    assert greetings == ["User"]
    assert "User" in tracker.last_greeted


def test_multiple_people_are_checked_and_named_independently():
    recognizer = FakeRecognizer([["User", "Carer"]])
    greetings = []
    tracker = _tracker(
        recognizer,
        recognition_confirm_hits=1,
        on_greeting=lambda name: greetings.append(name) or True,
    )

    tracker._update_recognition(
        None,
        _faces((10, 10, 50, 50), (100, 10, 50, 50)),
        100.0,
    )

    assert recognizer.calls == 1
    assert tracker.visible_recognized_names == ("User", "Carer")
    assert greetings == ["User", "Carer"]


def test_below_threshold_face_remains_unknown_and_does_not_greet():
    recognizer = FakeRecognizer([[None]])
    greetings = []
    tracker = _tracker(
        recognizer,
        recognition_confirm_hits=1,
        on_greeting=lambda name: greetings.append(name) or True,
    )

    tracker._update_recognition(None, _faces((10, 10, 50, 50)), 100.0)

    assert tracker.visible_recognized_names == ()
    assert tracker._identity_tracks[0].name == "Unknown"
    assert greetings == []


def test_tracker_reuses_yunet_rows_for_all_detected_people():
    faces = _faces((10, 10, 50, 50), (100, 10, 50, 50))
    recognizer = FakeRecognizer([["User", "Carer"]])
    tracker = FaceTracker(
        FakeCamera(),
        FakeDetector(faces),
        FakeMovementManager(),
        recognizer=recognizer,
        recognition_confirm_hits=1,
        motion_enabled=False,
    )

    tracker._tick()

    assert recognizer.calls == 1
    assert tracker.visible_recognized_names == ("User", "Carer")


def test_tiny_yunet_faces_do_not_retrigger_recognition_each_tracking_frame():
    faces = _faces((10, 10, 5, 5))
    recognizer = FakeRecognizer([[None]])
    tracker = FaceTracker(
        FakeCamera(),
        FakeDetector(faces),
        FakeMovementManager(),
        recognizer=recognizer,
        recognition_check_interval_secs=2.5,
        motion_enabled=False,
    )

    tracker._tick()
    tracker._tick()

    assert recognizer.calls == 1


def test_greeting_cooldown_survives_room_empty_transition():
    recognizer = FakeRecognizer([["User"], ["User"]])
    greetings = []
    tracker = _tracker(
        recognizer,
        recognition_confirm_hits=1,
        greeting_cooldown_secs=1800,
        on_greeting=lambda name: greetings.append(name) or True,
    )
    faces = _faces((10, 10, 50, 50))

    tracker._update_recognition(None, faces, 100.0)
    tracker._clear_recognition_presence()
    tracker._update_recognition(None, faces, 200.0)

    assert greetings == ["User"]
    assert tracker.visible_recognized_names == ("User",)


def test_short_detection_dropout_does_not_count_as_an_empty_room():
    recognizer = FakeRecognizer([["User"]])
    tracker = _tracker(recognizer, recognition_confirm_hits=1)
    faces = _faces((10, 10, 50, 50))

    tracker._update_recognition(None, faces, 100.0)
    tracker._handle_recognition_no_faces(101.0)
    assert tracker._presence_active
    assert tracker.visible_recognized_names == ()

    tracker._handle_recognition_no_faces(104.1)
    assert not tracker._presence_active
