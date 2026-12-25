# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _launcher_fixture(tmp_path):
    project = tmp_path / "project"
    models = project / "models"
    fake_bin = tmp_path / "bin"
    models.mkdir(parents=True)
    fake_bin.mkdir()
    launcher = project / "run_llama_cpp.sh"
    shutil.copy2(ROOT / "run_llama_cpp.sh", launcher)

    docker = fake_bin / "docker"
    docker.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "ps" ]; then exit 0; fi\n'
        'printf "%s\\n" "$@" > "$DOCKER_ARGS_LOG"\n'
    )
    docker.chmod(0o755)
    wget = fake_bin / "wget"
    wget.write_text('#!/bin/sh\nexit 1\n')
    wget.chmod(0o755)
    return launcher, models, fake_bin


def _run(launcher, fake_bin, model, **overrides):
    env = os.environ.copy()
    env.update(overrides)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"
    env["DOCKER_ARGS_LOG"] = str(launcher.parent / "docker-args.log")
    return subprocess.run(
        [str(launcher), str(model)],
        cwd=launcher.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_huggingface_spec_never_reuses_an_unrelated_quantized_model(tmp_path):
    launcher, models, fake_bin = _launcher_fixture(tmp_path)
    (models / "cosmos-reason2-Q4_K_M.gguf").touch()

    result = _run(
        launcher,
        fake_bin,
        "unsloth/gemma-4-E2B-it-GGUF:Q4_K_M",
    )

    assert result.returncode != 0
    assert "Model not found" in result.stdout
    assert not (launcher.parent / "docker-args.log").exists()


def test_generic_projector_requires_explicit_selection(tmp_path):
    launcher, models, fake_bin = _launcher_fixture(tmp_path)
    model = models / "gemma-4-E2B-it-Q4_K_M.gguf"
    projector = models / "mmproj-F16.gguf"
    model.touch()
    projector.touch()

    result = _run(launcher, fake_bin, model)
    assert result.returncode == 0, result.stderr


def test_vlm_defaults_disable_reasoning_and_prompt_cache(tmp_path):
    launcher, models, fake_bin = _launcher_fixture(tmp_path)
    model = models / "gemma-4-E2B-it-Q4_K_M.gguf"
    projector = models / "mmproj-F16.gguf"
    model.touch()
    projector.touch()

    result = _run(
        launcher,
        fake_bin,
        model,
        MMPROJ=str(projector),
    )

    assert result.returncode == 0, result.stderr
    docker_args = (launcher.parent / "docker-args.log").read_text().splitlines()
    reasoning_index = docker_args.index("--reasoning")
    cache_ram_index = docker_args.index("--cache-ram")
    assert docker_args[reasoning_index + 1] == "off"
    assert docker_args[cache_ram_index + 1] == "0"


def test_agx_orin_uses_larger_context_and_cache_without_changing_image(tmp_path):
    launcher, models, fake_bin = _launcher_fixture(tmp_path)
    model = models / "gemma-4-E2B-it-Q4_K_M.gguf"
    model.touch()
    projector = models / "mmproj-F16.gguf"
    projector.touch()

    result = _run(
        launcher,
        fake_bin,
        model,
        REACHY_PLATFORM="agx_orin",
        MMPROJ=str(projector),
    )

    assert result.returncode == 0, result.stderr
    docker_args = (launcher.parent / "docker-args.log").read_text().splitlines()
    assert docker_args[docker_args.index("-c") + 1] == "8192"
    assert docker_args[docker_args.index("--cache-ram") + 1] == "4096"
    assert "ghcr.io/nvidia-ai-iot/llama_cpp:latest-jetson-orin" in docker_args


def test_agx_orin_embedding_server_keeps_small_context_and_no_prompt_cache(tmp_path):
    launcher, models, fake_bin = _launcher_fixture(tmp_path)
    model = models / "bge-small-en-v1.5-q8_0.gguf"
    model.touch()

    result = _run(
        launcher,
        fake_bin,
        model,
        REACHY_PLATFORM="agx_orin",
        EMBED="1",
    )

    assert result.returncode == 0, result.stderr
    docker_args = (launcher.parent / "docker-args.log").read_text().splitlines()
    assert docker_args[docker_args.index("-c") + 1] == "4096"
    assert docker_args[docker_args.index("--cache-ram") + 1] == "0"
    assert "--embeddings" in docker_args


def test_agx_orin_launcher_selects_profile_and_forwards_arguments(tmp_path):
    repo = tmp_path / "repo"
    python_bin = repo / ".venv" / "bin" / "python"
    python_bin.parent.mkdir(parents=True)
    record = tmp_path / "launcher.log"
    python_bin.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$REACHY_PLATFORM" "$@" > "$LAUNCHER_LOG"\n'
    )
    python_bin.chmod(0o755)
    launcher = repo / "run_reachy_agx_orin.sh"
    shutil.copy2(ROOT / "run_reachy_agx_orin.sh", launcher)

    env = os.environ.copy()
    env["LAUNCHER_LOG"] = str(record)
    result = subprocess.run(
        [str(launcher), "--port", "9000"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert record.read_text().splitlines() == [
        "agx_orin",
        "-u",
        "run_web_vision_chat.py",
        "--port",
        "9000",
    ]
