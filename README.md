# Reachy Mini Jetson Assistant

<p align="center">
  <a href="https://www.pollen-robotics.com/reachy-mini/"><img src="docs/images/reachy-icon.svg" alt="Reachy Mini Lite" height="180"/></a>
  &nbsp;&nbsp;&nbsp;<b>x</b>&nbsp;&nbsp;&nbsp;
  <a href="https://developer.nvidia.com/embedded/jetson-agx-orin"><img src="docs/images/jetson-family.png" alt="NVIDIA Jetson AGX Orin" height="180"/></a>
</p>

A low-latency, fully on-device voice and vision assistant for [Reachy Mini Lite](https://www.pollen-robotics.com/reachy-mini/), powered by the **NVIDIA Jetson AGX Orin 64GB**. The assistant combines local language and vision models, speech recognition, speech synthesis, face detection, optional face recognition, speaker identification, and expressive robot movement.

The system is designed to run locally with GPU acceleration. No cloud service or API key is required for normal inference after the required models and dependencies have been installed.

> **Primary target:** NVIDIA Jetson AGX Orin 64GB running JetPack 7.2. The AGX Orin is the project's primary and only supported hardware target. Runtime configuration and model settings are maintained for this platform.

## Platform

| Platform | Profile | Model server | Status |
|----------|---------|--------------|--------|
| Jetson AGX Orin 64GB | `agx_orin` | llama.cpp, port 8080 | Primary target; voice, vision, robot control and assistant services |

Shared behavior lives in `config/settings.yaml`; AGX Orin hardware and model-server settings live in `config/platforms/agx_orin.yaml`. Select the profile with the platform launcher, `--platform`, or `REACHY_PLATFORM`.

## What It Does

Speak to Reachy Mini and it responds using a vision-language model that can interpret images from its camera. Reachy can detect and track a face, identify enrolled people when recognition is enabled, and use speech input to hold a conversation. It responds through Kokoro text-to-speech and can use expressive head, body, and antenna movements while speaking.

The browser-based interface provides live video, conversation state, configuration information, and system telemetry.

```text
[Microphone] → [Silero VAD] → [faster-whisper STT] ──┐
[Camera]     → [Frame Buffer] → [Face Detection] ────┼→ [LLM/VLM] → [Kokoro TTS] → [Speaker + Robot]
[Speaker ID] ────────────────────────────────────────┘
                                             └→ [Web UI via WebSocket]
```

## Demo

<p align="center">
  <img src="docs/images/reachy-mini-jetson.png" alt="Reachy Mini Jetson Assistant — Web UI" width="100%"/>
</p>

## Expressive Robot Behavior

The recommended Web Vision Chat mode combines face tracking and speaking gestures through a single 100 Hz motion controller, ensuring that only one component writes motor targets at a time.

### Face Detection and Tracking

YuNet-based face detection and tracking gently frame the user with bounded head and body motion. When no face is visible, the robot can search for the person; once a face is sufficiently well framed, it holds a stable position for reliable camera capture.

### Face Recognition

On the AGX Orin assistant, optional SFace recognition reuses YuNet's face detections and runs only when a face first appears or at the configured interval. Add reference photos, with each person's permission, under `faces/<PersonName>/`. The SFace model downloads on first enabled startup.

The reference photos, local embedding cache, and downloaded model are ignored by Git. Only reference photos are read from disk; live camera frames stay in memory. Names can be used for cooldown-limited greetings and, when enabled, as context in voice and chat turns.

### Voice Activity and Speaker Detection

Silero VAD detects when someone is speaking and helps separate speech from silence and background noise. faster-whisper converts detected speech into text for the assistant.

The AGX Orin assistant also supports optional speaker identification using the WeSpeaker ECAPA ONNX model. Speaker identification uses explicit enrollment; it is separate from speech recognition and does not replace the Whisper transcription stage.

### Speaking Movements

Speaking gestures use curated Pollen Robotics movements, synchronized with TTS playback and blended with live face tracking so Reachy keeps attending to the user.

Face tracking, recognition, and speaking movements are configurable under the `reachy` and `face_recognition` sections of `config/settings.yaml`.

## Supported Modes

| Mode | Entry Point | Description |
|------|-------------|-------------|
| **Vision Chat** | `python3 run_vision_chat.py` | Camera + VLM + voice (terminal only) |
| **Web Vision Chat** | `python3 run_web_vision_chat.py` | Same as above + browser UI at `:8090` |
| **Unified Assistant** | `python3 unified_AI.py` | AGX Orin voice chat, on-demand vision, RAG, motion, and Web UI |
| **Voice Chat** | `python3 run_voice_chat.py` | Text LLM + optional RAG (no camera) |
| **Text Chat** | `python3 main.py chat -t` | Interactive text chat (no mic/speaker) |
| **CLI** | `python3 main.py ask "..."` | Single question, one-shot answer |

## Stack

| Component | Library | Acceleration | Notes |
|-----------|---------|:---:|-------|
| **VLM** | llama.cpp | GPU | Local Gemma 4 GGUF vision-language model |
| **LLM** | OpenAI-compatible local server | GPU | Local text model served through llama.cpp |
| **STT** | faster-whisper | GPU (CUDA) | CTranslate2 with CUDA; speech-to-text |
| **TTS** | Kokoro ONNX | GPU (CUDA) | Natural voices, subprocess-isolated (see [License Notes](#license-notes)) |
| **VAD** | Silero VAD | CPU | Neural voice activity detection |
| **Camera** | OpenCV V4L2 | CPU | Shared latest-frame buffer, configurable resolution/FPS |
| **Face Detection** | YuNet | CPU | Face detection and tracking input |
| **Face Recognition** | SFace | CPU | Optional local recognition using explicitly enrolled reference photos |
| **Speaker ID** | WeSpeaker ECAPA ONNX | CPU | Optional speaker identification; explicit enrollment |
| **Robot** | Reachy Mini SDK + Pollen recorded moves | USB | 100 Hz layered motion, face tracking, expressive TTS gestures |
| **RAG** | ChromaDB + llama.cpp | GPU | bge-small-en-v1.5 embeddings on port 8081 |
| **Web UI** | FastAPI + WebSocket | CPU | Live video, conversation stream, system stats |

Speaker identification setup, model selection, and explicit port-8090 enrollment are documented in [docs/WESPEAKER.md](docs/WESPEAKER.md).

## Prerequisites

- **NVIDIA Jetson AGX Orin 64GB** running JetPack 7.2.
- **Docker with the NVIDIA container runtime** for the local llama.cpp model server.
- **Internet access during setup and first model download**; inference is local afterward.
- **[Reachy Mini Lite](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini_lite/get_started)** connected via USB (optional for software-only testing).
- **NVMe SSD** recommended for model storage and additional working space.
- A compatible USB microphone and speaker/audio output for voice interaction, unless using the software-only or text-chat modes.

## Setup

### Jetson AGX Orin — JetPack 7.2

Clone the repository:

```bash
git clone https://github.com/NVIDIA-AI-IOT/reachy-mini-jetson-assistant.git
cd reachy-mini-jetson-assistant
```

Use the AGX Orin JetPack 7.2 setup guide for the platform checks, dependency installation, CUDA-enabled speech and audio runtimes, and model-server preparation:

**[JetPack 7.2 setup guide](docs/JETPACK_7_2_SETUP.md)**

The setup must use packages and wheels compatible with the AGX Orin, its installed JetPack release, CUDA runtime, and Python environment. Do not install a wheel built for a different Jetson architecture or software stack. Verify that both the faster-whisper/CTranslate2 and ONNX Runtime CUDA backends are available before starting the assistant.

The repository's setup and validation scripts should fail clearly when a required dependency or CUDA backend is unavailable; the assistant should not silently switch to a CPU package when GPU execution is expected.

### Runtime policy

Native CTranslate2 STT and ONNX Runtime Kokoro TTS are the supported speech runtimes. The setup should verify GPU execution rather than silently falling back to portable ARM CPU packages. Speaches may be useful as an optional, separately managed compatibility or comparison service, but this application does not install it or automatically route STT/TTS through it.

## Usage

### Quick Start — Vision Chat with Web UI

This is the recommended mode: local VLM + camera + voice + browser dashboard.

**Terminal 1 — Start the VLM server:**

```bash
CTX=16384 BATCH=1024 UBATCH=512 FLASH_ATTN=1 N_GPU_LAYERS=99 CACHE_RAM=1024 REASONING=auto ./run_llama_cpp.sh /path/to/models/gemma-4-31B-it-Q8_0.gguf
```

Adjust the model path and runtime variables to match the model and available memory on the AGX Orin. The values above are an example configuration, not universal requirements. Monitor memory, temperature, and GPU load while testing. Larger context and batch settings increase memory use.

Wait until you see the server listening at:

```text
http://0.0.0.0:8080
```

**Terminal 2 — Start the assistant:**

```bash
source .venv/bin/activate
python3 run_web_vision_chat.py
```

Open `http://<jetson-ip>:8090` in a browser to see the live UI with camera feed, conversation log, and system stats. The robot listens through its microphone and responds via the local LLM/VLM and TTS pipeline.

Press **Ctrl+C** once to exit cleanly (the robot will go to its sleep position).

### Vision Chat — Terminal Only

Run the same local VLM server, then start the assistant without the web UI:

```bash
./run_llama_cpp.sh /path/to/models/gemma-4-31B-it-Q8_0.gguf

# In another terminal:
source .venv/bin/activate
python3 run_vision_chat.py
```

### Voice Chat — Text LLM, No Camera

For text-only conversations with optional RAG:

```bash
./run_llama_cpp.sh /path/to/models/your-text-model.gguf

# For RAG, also start the embedding server:
./run_llama_embedding.sh ggml-org/bge-small-en-v1.5-Q8_0-GGUF:Q8_0

# In another terminal:
source .venv/bin/activate
python3 run_voice_chat.py           # with RAG
python3 run_voice_chat.py --no-rag  # without RAG
```

### CLI Commands

```bash
python3 main.py chat -t                         # interactive text chat
python3 main.py ask "What is the Jetson AGX Orin?" # single question
python3 main.py info                             # system info
python3 main.py rag-status                       # RAG index status
python3 main.py rag-search "GPU specs"           # search the knowledge base
```

### Test Robot Movement

```bash
python3 scripts/test_reachy_movement.py
```

### Stopping

```bash
# Stop the LLM/VLM Docker container:
docker stop assistant-llm

# Stop the embedding server (if running):
docker stop assistant-embed
```

## Web UI

The web UI (`run_web_vision_chat.py`) provides a real-time dashboard accessible from any browser on the same network:

- **Live camera feed** from the shared camera buffer, including face-detection and tracking state, with VLM capture using the latest stable frame.
- **Conversation log** with streaming LLM/VLM responses.
- **Push-to-talk** button (starts muted; click to unmute).
- **System stats** — CPU, GPU, RAM usage.
- **Config panel** — displays active settings.
- **Platform detection** — identifies the Jetson AGX Orin platform.

Access at `http://<jetson-ip>:8090`. The web UI is designed to add minimal overhead.

## Configuration

`config/settings.yaml` supplies shared settings and defaults. The selected `config/platforms/agx_orin.yaml` profile is merged next, followed by an optional deployment overlay selected with `--config` or `REACHY_ASSISTANT_CONFIG`. Direct commands use the AGX Orin profile by default.

AGX Orin runtime overlays can be used for different deployment situations, for example a software-only benchmark or conservative robot bring-up:

```bash
export REACHY_ASSISTANT_CONFIG=config/settings.agx-orin-no-reachy.yaml  # software benchmark, if present
export REACHY_ASSISTANT_CONFIG=config/settings.agx-orin-reachy.yaml     # conservative robot bring-up, if present
```

Unset `REACHY_ASSISTANT_CONFIG` to return to the normal AGX Orin configuration. Edit the base file to tune shared behavior:

| Section | What It Controls |
|---------|-----------------|
| `llm` | LLM server URL, model, temperature, max tokens, system prompts |
| `stt` | Whisper model size, CUDA device, beam size |
| `tts` | Voice, speed, language, chunking |
| `audio` | Sample rate, input device |
| `vad` | Silero threshold, silence duration, utterance filters |
| `vision` | Camera resolution, capture FPS, frames per query, VLM system prompt, few-shot examples |
| `face_recognition` | Local SFace model, private reference-photo gallery, match threshold, check interval, greeting cooldown, and prompt context |
| `reachy` | Robot connection, daemon behavior, horizontal/vertical tracking, scan/reacquisition, capture settling, and speaking movements |
| `speaker_id` | WeSpeaker model, enrollment, and speaker matching settings, if enabled in the configuration |
| `web` | UI FPS, host, port |
| `rag` | Embedding backend, knowledge directory, retrieval settings |

For developers adding new config fields, see `app/config.py` — typed dataclasses define schema defaults, followed by the base YAML, selected platform profile, deployment overlay, and supported environment overrides. Each layer overrides only the fields it contains.

## Project Structure

```text
reachy-mini-jetson-assistant/
├── .agents/skills/           # Setup, deploy, and debug agent skills
├── app/
│   ├── pipeline.py          # Audio I/O, VAD, TTS streaming, mic recording
│   ├── config.py            # Configuration dataclasses + YAML loader
│   ├── llm.py               # LLM/VLM client (OpenAI-compatible, multimodal)
│   ├── stt.py               # faster-whisper speech-to-text
│   ├── tts.py               # TTS client (spawns subprocess worker)
│   ├── tts_worker.py        # TTS subprocess (Kokoro + GPL deps, isolated)
│   ├── camera.py            # USB webcam ring buffer (OpenCV, V4L2)
│   ├── face_detector.py     # YuNet face detection (OpenCV CPU)
│   ├── face_recognition.py  # SFace gallery embeddings and in-memory matching
│   ├── face_tracker.py      # Horizontal/vertical visual tracking
│   ├── movement_manager.py  # Single-writer 100 Hz layered motion controller
│   ├── speaking_movements.py # Curated official Pollen TTS gestures
│   ├── vision_capture.py    # Stable-frame acquisition and motion settling
│   ├── reachy.py            # Reachy Mini connection, daemon management
│   ├── web.py               # FastAPI + WebSocket server for browser UI
│   ├── monitor.py            # System resource monitoring (CPU/GPU/RAM)
│   ├── rag.py                # ChromaDB + embeddings retrieval
│   ├── audio.py              # PulseAudio / ALSA device helpers
│   └── cli.py                # Typer CLI (chat, ask, rag-*)
├── config/
│   ├── settings.yaml        # Shared and AGX Orin assistant configuration
│   └── platforms/
│       └── agx_orin.yaml    # Jetson AGX Orin 64GB platform profile
├── docs/
│   ├── JETPACK_7_2_SETUP.md # AGX Orin JetPack 7.2 setup guide
│   └── WESPEAKER.md        # Speaker identification setup and enrollment
├── patches/
│   └── onnxruntime-v1.28.0-jp72.patch
├── packaging/
│   └── jetson-wheels.json  # Exact wheel compatibility/checksum manifest, if used
├── static/
│   └── index.html           # Web UI (single-file HTML/CSS/JS)
├── scripts/
│   ├── setup_jetson.sh      # Detect, install, and validate supported AGX Orin dependencies
│   ├── install_jp72_gpu_wheels.sh # Validate/install JetPack 7.2 CUDA wheels, if used
│   ├── bench_ttft.py        # VLM TTFT benchmark
│   ├── bench_mocked_voice_pipeline.py # Software-only latency benchmark
│   ├── test_reachy_movement.py # Robot movement test
│   └── test_vlm_prompts.py  # VLM prompt experiments
├── knowledge_base/          # Markdown docs for RAG
├── models/                  # Local GGUF models (gitignored)
├── voices/                  # TTS voice files (gitignored)
├── run_web_vision_chat.py   # Vision chat + web UI
├── run_vision_chat.py       # Vision chat (terminal only)
├── run_voice_chat.py        # Voice chat with optional RAG
├── run_llama_cpp.sh         # Docker LLM/VLM server launcher
├── run_llama_embedding.sh   # Docker embedding server launcher
├── main.py                  # CLI entry point
└── requirements.txt         # Python dependencies
```

## Performance and Monitoring

Performance depends on the selected model, quantization, context size, batch settings, active speech and vision workloads, and the AGX Orin power profile.

Monitor the system while running the full assistant:

- **RAM:** watch total and available memory, especially when loading a large vision-language model alongside Whisper and Kokoro.
- **GPU:** monitor utilization and memory pressure during model inference and camera/VLM requests.
- **Temperature:** check CPU, GPU, and thermal readings during sustained operation.
- **Latency:** measure speech recognition, VLM time to first token, TTS generation, and end-to-end response time separately.

The VLM's image-encoder prefill can be a significant part of response time. Flash attention can improve performance when supported by the selected llama.cpp build and model. Prompt-cache settings should be chosen with memory headroom in mind, because cache allocation can compete with CUDA speech and TTS workloads.

The assistant should be tested with the actual AGX Orin model, quantization, camera settings, and speech pipeline before publishing fixed benchmark numbers. Do not treat measurements from another Jetson platform as AGX Orin performance results.

## Development and Validation

This project is developed for the [NVIDIA Jetson platform](https://developer.nvidia.com/embedded-computing), with assistance from [Jetson Device Skills](https://github.com/NVIDIA-AI-IOT/jetson-device-skills), a collection of foundational agent skills for working with Jetson devices.

Jetson Device Skills support hardware inspection, [JetPack](https://developer.nvidia.com/embedded/jetpack) and CUDA environment validation, dependency verification, performance diagnostics, and device-level troubleshooting during development and bring-up.

Jetson Device Skills are development and validation tools only. They are not packaged with this application and are not required to install or run the Reachy Mini assistant.

The repository also includes focused project skills under `.agents/skills`: `reachy-jetson-setup`, `reachy-jetson-deploy`, and `reachy-jetson-debug`. They give compatible coding agents setup, safe launch, and evidence-first troubleshooting workflows for this application.

## Roadmap

- [x] **Jetson AGX Orin 64GB** — primary platform profile and local assistant runtime.
- [x] Local LLM/VLM serving through llama.cpp.
- [x] Gemma 4 GGUF vision-language model integration.
- [x] Camera capture and stable-frame acquisition for visual questions.
- [x] YuNet face detection.
- [x] Face tracking with bounded movement, search, and reacquisition.
- [x] Optional SFace face recognition using explicitly enrolled reference photos.
- [x] Silero VAD for voice activity detection.
- [x] faster-whisper speech-to-text integration with CUDA acceleration.
- [x] Kokoro ONNX text-to-speech integration with CUDA acceleration.
- [x] Optional WeSpeaker ECAPA speaker identification and explicit enrollment.
- [x] Web UI with live camera, conversation log, push-to-talk, and system telemetry.
- [x] Reachy Mini movement control through a single-writer layered motion controller.
- [x] TTS-synchronized head, body, and antenna movements using the official Pollen library.
- [x] Five-turn in-memory conversation history for follow-up questions.
- [x] Optional RAG using ChromaDB and local embeddings.
- [ ] Further tuning of end-to-end voice and vision latency on AGX Orin.
- [ ] Expanded multi-language speech recognition and synthesis.
- [ ] Further improvements to speaker-aware and face-aware conversational context.

Contributions, testing, and improvements for the AGX Orin assistant are welcome.

## Troubleshooting

See the [JetPack 7.2 setup guide](docs/JETPACK_7_2_SETUP.md) for AGX Orin setup and runtime troubleshooting.

For speaker identification, enrollment, and model configuration, see [docs/WESPEAKER.md](docs/WESPEAKER.md).

## Reachy Mini Resources

| Resource | Link |
|----------|------|
| Getting Started | [huggingface.co/docs/reachy_mini](https://huggingface.co/docs/reachy_mini/index) |
| Reachy Mini Lite Setup | [Lite Guide](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini_lite/get_started) |
| Python SDK Docs | [SDK Reference](https://huggingface.co/docs/reachy_mini/SDK/readme) |
| Quickstart | [First Behavior](https://huggingface.co/docs/reachy_mini/SDK/quickstart) |
| AI Integrations | [LLMs, Apps, HF Spaces](https://huggingface.co/docs/reachy_mini/SDK/integration) |
| Core Concepts | [Architecture & Coordinates](https://huggingface.co/docs/reachy_mini/SDK/core-concept) |
| Code Examples | [github.com/pollen-robotics/reachy_mini/examples](https://github.com/pollen-robotics/reachy_mini/tree/main/examples) |
| Community Apps | [Hugging Face Spaces](https://hf.co/reachy-mini/#/apps) |
| Discord | [Join the Community](https://discord.gg/Y7FgMqHsub) |
| Troubleshooting | [FAQ Guide](https://huggingface.co/docs/reachy_mini/troubleshooting) |

## License Notes

This project uses [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx) for text-to-speech. Kokoro ONNX itself is MIT-licensed, but it depends on:

- **phonemizer-fork** — GPL-3.0 (text-to-phoneme conversion)
- **espeak-ng** — GPL-3.0 (speech synthesis library loaded by `espeakng-loader`)

TTS runs in a separate subprocess (`app/tts_worker.py`); the main application communicates with it through JSON over stdin/stdout. Distributions that include GPL-licensed dependencies must preserve the applicable notices and corresponding-source materials.

See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for the dependency and native-wheel license inventory and [NOTICE](NOTICE) for project attribution.

## Contributing

We welcome community contributions. Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines, including the Developer Certificate of Origin (DCO) sign-off requirement.

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.
