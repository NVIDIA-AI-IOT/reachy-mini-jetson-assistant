# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from app.config import Config


def _clear_platform_environment(monkeypatch):
    monkeypatch.delenv("REACHY_PLATFORM", raising=False)
    monkeypatch.delenv("REACHY_ASSISTANT_CONFIG", raising=False)
    monkeypatch.delenv("REACHY_PRODUCTION_MODE", raising=False)
    monkeypatch.delenv("REACHY_WEB_API_TOKEN", raising=False)


def test_orin_nano_keeps_upstream_jetpack_72_defaults(monkeypatch):
    _clear_platform_environment(monkeypatch)
    config = Config.load()

    assert config.platform.profile == "orin_nano"
    assert config.platform.supported is True
    assert config.platform.model_server == "llama_cpp"
    assert config.llm.base_url == "http://localhost:8080"
    assert config.llm.model == ""
    assert config.platform.jetpack == "7.2"
    assert config.stt.compute_type == "float16"
    assert config.audio.output_device == "Reachy Mini Audio"
    assert config.audio.echo_cancellation is True
    assert config.vision.camera_device == 1
    assert config.vision.history_turns == 5
    assert config.runtime.production_mode is False
    assert config.web.require_auth is False


def test_thor_profile_applies_validated_overrides(monkeypatch):
    _clear_platform_environment(monkeypatch)
    config = Config.load(platform="thor")

    assert config.platform.display_name == "Jetson AGX Thor"
    assert config.platform.model_server == "vllm"
    assert config.llm.model == "google/gemma-4-E4B-it"
    assert config.llm.base_url == "http://localhost:8001"
    assert config.stt.model == "large-v3"
    assert config.stt.compute_type == "float16"
    assert config.stt.beam_size == 5
    assert config.audio.output_device is None
    assert config.audio.echo_cancellation is False
    assert config.vision.camera_device == -1
    assert config.vision.history_turns == 5
    assert config.runtime.production_mode is False
    assert config.web.host == "0.0.0.0"
    assert config.web.require_auth is False
    assert config.web.max_clients == 8
    assert config.validation_errors() == []


def test_agx_orin_profile_uses_jp72_orin_runtime_and_validates(monkeypatch):
    _clear_platform_environment(monkeypatch)
    config = Config.load(platform="agx_orin")

    assert config.platform.display_name == "Jetson AGX Orin"
    assert config.platform.implementation_status == "implemented"
    assert config.platform.supported is True
    assert config.platform.jetpack == "7.2"
    assert config.platform.model_server == "llama_cpp"
    assert config.llm.base_url == "http://localhost:8080"
    assert config.llm.max_tokens == 2048
    assert config.stt.model == "medium.en"
    assert config.stt.compute_type == "float16"
    assert config.guardrails.max_words == 200
    assert config.guardrails.max_sentences == 5
    assert config.vision.width == 1280
    assert config.vision.height == 720
    assert config.vision.frames == 1
    assert config.vision.history_turns == 5
    assert config.vision.capture_fps == 20.0
    assert config.face_recognition.enabled is True
    assert config.face_recognition.cosine_threshold == 0.38
    assert config.face_recognition.check_interval_secs == 2.5
    assert config.face_recognition.confirm_hits == 2
    assert config.face_recognition.greeting_cooldown_mins == 30
    assert config.face_recognition.inject_context is True
    assert config.rag.embedding_base_url == "http://localhost:8081"
    assert config.rag.min_relevance == 0.78
    assert "cake" in config.rag.topic_triggers
    assert config.validation_errors() == []


def test_auto_detects_64gb_agx_orin_only(monkeypatch, tmp_path):
    from app.config import _detect_platform_profile

    compatible = tmp_path / "compatible"
    meminfo = tmp_path / "meminfo"
    compatible.write_bytes(b"nvidia,tegra234\0nvidia,p3701-0000\0")
    meminfo.write_text("MemTotal:       66000000 kB\n", encoding="ascii")
    assert _detect_platform_profile(compatible, meminfo) == "agx_orin"

    meminfo.write_text("MemTotal:        8000000 kB\n", encoding="ascii")
    assert _detect_platform_profile(compatible, meminfo) is None

    monkeypatch.setattr("app.config._detect_platform_profile", lambda: "agx_orin")
    assert Config.load().platform.profile == "agx_orin"
    monkeypatch.setenv("REACHY_PLATFORM", "orin_nano")
    assert Config.load().platform.profile == "orin_nano"


def test_environment_and_aliases_select_profiles(monkeypatch):
    _clear_platform_environment(monkeypatch)
    monkeypatch.setenv("REACHY_PLATFORM", "orin-nano")
    assert Config.load().platform.profile == "orin_nano"

    monkeypatch.setenv("REACHY_PLATFORM", "jetson-thor")
    assert Config.load().platform.profile == "thor"


def test_custom_config_overlays_selected_platform(tmp_path, monkeypatch):
    _clear_platform_environment(monkeypatch)
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "platform:\n  profile: thor\nllm:\n  temperature: 0.05\n",
        encoding="utf-8",
    )

    config = Config.load(str(custom))
    assert config.platform.profile == "thor"
    assert config.llm.base_url == "http://localhost:8001"
    assert config.llm.temperature == 0.05


def test_unknown_platform_is_rejected(monkeypatch):
    _clear_platform_environment(monkeypatch)
    with pytest.raises(ValueError, match="Unknown Jetson platform profile"):
        Config.load(platform="future_device")


def test_thor_profile_combines_with_upstream_no_reachy_overlay(monkeypatch):
    from app.config import CONFIG_ROOT

    _clear_platform_environment(monkeypatch)
    monkeypatch.setenv("REACHY_PLATFORM", "thor")
    monkeypatch.setenv(
        "REACHY_ASSISTANT_CONFIG", str(CONFIG_ROOT / "settings.jp72-no-reachy.yaml")
    )

    config = Config.load()

    assert config.platform.profile == "thor"
    assert config.platform.jetpack == "7.1"
    assert config.llm.model == "google/gemma-4-E4B-it"
    assert config.llm.base_url == "http://localhost:8001"
    assert config.stt.model == "large-v3"
    assert config.stt.beam_size == 5
    assert config.stt.compute_type == "float16"
    assert config.reachy.enabled is False
    assert config.reachy.spawn_daemon is False
    assert config.audio.input_device is None
    assert config.rag.enabled is False
    assert config.validation_errors() == []


def test_explicit_config_overrides_environment_overlay(tmp_path, monkeypatch):
    from app.config import CONFIG_ROOT

    _clear_platform_environment(monkeypatch)
    monkeypatch.setenv("REACHY_PLATFORM", "thor")
    monkeypatch.setenv("REACHY_ASSISTANT_CONFIG", str(CONFIG_ROOT / "settings.jp6.yaml"))
    custom = tmp_path / "custom.yaml"
    custom.write_text("llm:\n  temperature: 0.05\n", encoding="utf-8")

    config = Config.load(str(custom))

    assert config.platform.profile == "thor"
    assert config.stt.compute_type == "float16"
    assert config.llm.temperature == 0.05


def test_legacy_overlay_preserves_jetpack_6_defaults(monkeypatch):
    from app.config import CONFIG_ROOT

    _clear_platform_environment(monkeypatch)
    config = Config.load(str(CONFIG_ROOT / "settings.jp6.yaml"), platform="orin_nano")

    assert config.platform.jetpack == "6.x"
    assert config.stt.compute_type == "int8"
    assert config.audio.output_device == "Anker PowerConf"
    assert config.audio.echo_cancellation is True
