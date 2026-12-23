# Spoken translation

Listeners can hear the English or German translation instead of reading it.
Each published caption is spoken by a local Qwen3-TTS model in the voice of
the person speaking, learned live once his consent is confirmed, or in a
neutral voice. It is streamed to phones as a continuous audio stream on the
audience page.

Settings: Advanced → Spoken translation in the studio (language, voice,
consent). Phones tap Listen on the audience page.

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
- **Windows PC, faster voice (not yet tried on a card):**
  `TTS_STREAMING=1 scripts/install_tts.sh` installs `faster-qwen3-tts`
  instead. It streams within a sentence; its authors measured 0.4 s to the
  first sound instead of 2.7 s on an RTX 4060. It needs about 0.6 GB more GPU
  memory here. Run the installer without the setting to go back.

The API starts the sidecar (`scripts/start_tts_server.sh`, port 50063) when a
session with spoken translation begins.

## Voices and consent

- **Speaker's own voice, learned live (default):** in session setup, tick
  that the speaker agreed. Spoken translation then learns the voice of
  whoever is speaking in the session's audio, from the video or the
  microphone; nothing is recorded or uploaded beforehand. It starts in the
  neutral voice and switches after about 12 s of clear speech. It refreshes
  from the latest 30 s every 90 s of speech, so a new speaker at the
  microphone is picked up. The learned sample lives in memory only and is
  erased when speech for the session stops or the session ends. The consent
  confirmation is kept in the session's audit log.
- **Neutral voice:** without consent, or when chosen, speech uses
  `assets/tts/neutral-voice.flac`, a synthetic male voice the model
  generated (not a real person). Without a fixed reference the Base model
  would change voice between captions.
- For local, non-commercial use only.

## One language at a time on a Mac

In the first live test on the M1 Pro, German fell 21→29 s behind with English
and German spoken together next to Nemotron and Cohere. A Mac speaks one
language at a time; a CUDA PC may speak both (`TTS_MAX_LANGUAGES` overrides).

## Measured (M1 Pro, details in docs/evaluation.md)

| | |
|---|---|
| Speed | 0.60 s of synthesis per second of speech (cloned voice, 6-bit) |
| Both languages | estimated ~81% busy, but fell behind in the live test, so one language on a Mac |
| First audio | ~0.22 s |
| Memory | 1.3 GB for the sidecar |

Benchmark a machine:

```bash
models/tts-runtime/bin/python scripts/bench_tts.py --out /tmp/tts-bench
```

Add `--voice sample.wav` to time a cloned voice, then listen to the files.
