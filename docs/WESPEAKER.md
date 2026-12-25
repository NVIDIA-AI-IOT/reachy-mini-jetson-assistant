# WeSpeaker voice identification

The AGX Orin unified assistant can run WeSpeaker ECAPA embeddings as a CPU
ONNX Runtime sidecar beside faster-whisper. The sidecar receives the same
16 kHz utterance array as Whisper. It does not record a second clip or alter
the existing launch scripts. If the ONNX file or CPU execution provider is
unavailable, voice recognition stays unavailable and the assistant continues
with speakers reported as `unknown`.

## Model setup

Download a VoxCeleb ONNX runtime model from the
[official WeSpeaker model list](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md)
and place it under `models/`. Model files are not included in this repository.
For the default C=512 model, configure:

```yaml
wespeaker:
  enabled: true
  provider: "cpu"
  model_variant: "c512"
  model_path: "models/voxceleb_ECAPA512.onnx"
  sample_rate: 16000
  num_mel_bins: 80
  embedding_dim: 192
  cosine_threshold: 0.65
  collection_name: "speaker_voices"
  model_tag: "wespeaker-ecapa512-v1"
```

The AGX Orin profile uses these settings. The common/default profile keeps
WeSpeaker disabled, so Orin Nano and existing launch behavior are unchanged.
To use the C=1024 large-margin model, set `model_variant: "c1024"`, point
`model_path` at `models/voxceleb_ECAPA1024_LM.onnx` (or
`models/voxceleb_ECAPA1024.onnx` for the non-LM model), and change `model_tag`
to a new value. The tag scopes searches and enrollment records to those model
weights; do not reuse it for different model weights or preprocessing.

The runtime reads ONNX tensor names from the model. The official WeSpeaker
ECAPA ONNX interface uses `feats` with shape `[1, frames, 80]` and returns
embeddings through `embs`. Features use 25 ms Hamming windows, 10 ms frame
shifts, 80 mel bins, and per-utterance mean normalization, matching the
WeSpeaker ONNX inference example. Audio is processed in memory.

## Enrollment and matching

The first matching voice must be enrolled deliberately from the port 8090 UI:
enter a `person_id`, then press **Save last voice** after the desired speaker
has produced an utterance. This calls the authenticated
`POST /api/speakers/enroll` endpoint and stores only an embedding and its
`person_id` / `model_tag` metadata in the separate `speaker_voices` ChromaDB
collection. Voice clips are not written to disk. Enrollment is never automatic;
unmatched clips remain `unknown`.

Matching uses cosine similarity with `cosine_threshold` (default `0.65`).
Adjust the threshold using consented, representative recordings from the
deployment environment. Re-enrolling a `person_id` under the same model tag
replaces that person's stored voiceprint. The text knowledge collection and
Markdown memory files are not modified.

In the unified assistant, RAG treats chunks carrying `person_id` or
`speaker_id`, `is_personal: true`, `personal: true`, or a personal/private/user
`memory_type` or `scope` as personal. Those chunks are available only to the
matching verified speaker; unassigned personal chunks are never included.
Legacy chunks without personal markers remain general. Rolling conversation
history is tagged with the recognized `person_id`; unknown speakers receive no
prior turns, and verified speakers receive only their own turns.

The unified assistant adds the current local weekday and date/time to each
turn's system prompt. Relative `today`, `tomorrow`, and `yesterday` references
are expanded to local `YYYY-MM-DD` dates for RAG search. Newly indexed memory
chunks receive an integer Unix `timestamp`; older chunks without one remain
valid and are shown without a timestamp prefix.
