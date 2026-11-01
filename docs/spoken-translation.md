# Spoken translation

Listeners can hear the English or German translation instead of reading it.
Each published caption is spoken by a local Qwen3-TTS model in the imam's
cloned voice (only with his recorded consent) or a neutral voice. It is
streamed to phones as a continuous audio stream on the audience page.

Status: the TTS sidecar, its installer and the phase-0 measurements are done
(this file). The scheduler, audio stream, studio settings and audience Listen
button follow the plan in steps 2–8.

## What listeners hear, and when

- Only captions published to the audience are spoken: the same verified text
  they can read. Speech can't be taken back, so nothing provisional is said.
- Delay: about one caption (7–10 s) plus ~2 s after the imam, the same as the
  captions. First audio comes ~0.2 s after a caption is published.
- Labelled on the phone as "AI translation voice".

## Install

```bash
scripts/install_tts.sh
```

- **Mac:** a separate runtime in `models/tts-runtime` (mlx-audio at the same
  pinned commit as Cohere). It downloads Qwen3-TTS 0.6B Base (2.3 GB) and
  quantizes it to 6 bits in `models/qwen3-tts-0.6b-base-6bit` (1.3 GB in
  memory).
- **Windows PC (WSL2):** `INSTALL_TTS=true scripts/windows/install_wsl_runtime.sh`,
  or run `scripts/install_tts.sh` directly. Qwen's `qwen-tts` package on CUDA,
  bf16. It isn't streamed within a sentence, so captions are spoken sentence
  by sentence.

The API starts the sidecar (`scripts/start_tts_server.sh`, port 50063) when a
session with spoken translation begins.

## Voices and consent

- **Neutral voice:** `assets/tts/neutral-voice.flac` is a synthetic male
  voice the model generated, not a real person. Cloning from it keeps one
  consistent voice; without a reference the Base model changes voice between
  captions.
- **Imam's voice:** a voice profile is a 20–30 s recording of the imam
  speaking normally (Arabic is fine: cloning uses the speaker embedding, not
  the words) plus a consent record (who, recorded by, date, the consent text,
  intended use). Profiles live in `data/voices/<id>/`. Deleting one removes
  the recording and the cached voice. Without consent there is no profile.
- A good sample: a quiet room, no music or echo, the microphone used for
  khutbahs, normal speaking pace.

## Measured (M1 Pro, details in docs/evaluation.md)

| | |
|---|---|
| Speed | 0.60 s of synthesis per second of speech (cloned voice, 6-bit) |
| Both languages | ~81% busy during a sermon, so it keeps up |
| First audio | ~0.22 s |
| Memory | 1.3 GB for the sidecar |

Benchmark a machine:

```bash
models/tts-runtime/bin/python scripts/bench_tts.py --out /tmp/tts-bench
```

Add `--voice sample.wav` to time a cloned voice, then listen to the files.
