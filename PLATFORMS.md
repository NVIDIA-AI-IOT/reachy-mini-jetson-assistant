# Jetson Platform Architecture

The application uses layered configuration so robot behavior, guardrails, and
UI code stay shared while model servers, CUDA runtimes, memory choices, camera
nodes, and deployment policy remain platform-specific.

Configuration is merged in this order:

1. `config/settings.yaml` — shared behavior and Orin Nano JetPack 7.2 defaults.
2. `config/platforms/<profile>.yaml` — hardware and model-server overrides.
3. An optional custom configuration file (`--config` or `REACHY_ASSISTANT_CONFIG`) — deployment-specific overrides.
4. Secret/environment overrides such as `REACHY_WEB_API_TOKEN`.

Selection priority is `--platform`, `REACHY_PLATFORM`, a custom file's
`platform.profile`, automatic detection of a 64 GB `tegra234` Jetson, then the
default `orin_nano` profile.

## Orin Nano

- Profile: `orin_nano`
- Status: default platform; JP7.2 runtime with a retained JP6 overlay
- JetPack: 7.2 / L4T r39 / Python 3.12 / CUDA 13.2 (`sm_87`)
- Model server: llama.cpp on port 8080
- Default VLM: Gemma 4 E2B GGUF
- Speech: faster-whisper `small.en` CUDA FP16 and Kokoro ONNX CUDA
- Camera default: `/dev/video1`
- Launcher: `./run_reachy_orin_nano.sh`
- Setup: [JetPack 7.2](docs/JETPACK_7_2_SETUP.md)

Existing JetPack 6 / L4T r36 / Python 3.10 installations use
`REACHY_ASSISTANT_CONFIG=config/settings.jp6.yaml` to restore CUDA INT8 STT and
the legacy speaker preference. They must also select the r36/CUDA 12.6
llama.cpp image documented in [SETUP.md](SETUP.md). The Orin launcher prefers
`.venv`, falls back to `venv`, and accepts `VENV` to select an environment
explicitly.

Existing direct commands continue to select Orin Nano when neither
`--platform` nor `REACHY_PLATFORM` is provided.

## Jetson AGX Thor

- Profile: `thor`
- Status: runtime profile implemented
- JetPack: 7.1 / Python 3.12 / CUDA 13 (`sm_110`)
- Model server: pinned vLLM/Gemma on loopback port 8001
- Speech: custom CTranslate2 `sm_110` FP16 and ONNX Runtime GPU
- Camera default: automatic discovery of the Reachy camera's `video-index0`
- UI: LAN-accessible on port `8090`, matching the Orin Nano workflow
- Launcher: `./run_reachy_thor.sh`
- Setup: `SETUP_THOR.md`; optional hardening: `PRODUCTION_THOR.md`

Thor uses its own pinned installer and runtime manifest. The published Orin
JP7.2 `sm_87` wheel bundle is not compatible with this profile.

## Jetson AGX Orin

- Profile: `agx_orin`
- Status: implemented for the shared JetPack 7.2 runtime; device validation is
  still required on the target Developer Kit
- JetPack: 7.2 / L4T r39 / Python 3.12 / CUDA 13.2 (`sm_87`), using the same
  GPU wheels and `latest-jetson-orin` llama.cpp container as Orin Nano
- Model server: llama.cpp on port 8080
- Speech: faster-whisper `medium.en` with CUDA FP16
- Pipeline sizing: 2048 output tokens, 720p camera at 20 FPS; llama.cpp defaults
  to 8192 context and 4096 MiB prompt cache for VLMs
- Automatic profile detection: `tegra234` device-tree compatibility plus at
  least 48 GiB of reported RAM
- Launcher: `./run_reachy_agx_orin.sh`
- Setup: [JetPack 7.2](docs/JETPACK_7_2_SETUP.md)

The shared installer and wheel manifest select the Orin `sm_87` CUDA 13.2
artifacts by exact L4T, Python, and GPU compatibility; they do not depend on
the Orin product's memory size. For the larger llama.cpp defaults in another
terminal, set `REACHY_PLATFORM=agx_orin` when invoking `run_llama_cpp.sh`.

## Custom overrides

Examples:

```bash
REACHY_PLATFORM=orin_nano python3 run_web_vision_chat.py
python3 run_web_vision_chat.py --platform thor
```

A custom YAML file can contain only the fields being changed and specify its
base platform:

```yaml
platform:
  profile: thor
llm:
  temperature: 0.1
```

Unknown profiles fail validation explicitly. AGX Orin auto-detection is
restricted to a `tegra234` device with at least 48 GiB RAM; other Jetsons retain
the Orin Nano default unless selected explicitly.
