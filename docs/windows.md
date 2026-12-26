# Running Bayān on a Windows PC (WSL2 + NVIDIA GPU)

For a laptop without NVIDIA hardware, see the [native Windows CPU rehearsal guide](windows-cpu.md).

The same system as on the Mac: Nemotron live words, every caption checked by
Cohere, DeepL translation with Hy-MT as the local fallback, the same studio
and defaults. What differs is how the two speech models run:

| Part | Mac | Windows PC |
|---|---|---|
| Nemotron (live ASR) | Swift sidecar, Core ML on the Neural Engine (`native/nemotron-edge`) | `scripts/nemotron_cuda_server.py`: NVIDIA NeMo on CUDA, same protocol on port 50062 |
| Cohere (accuracy check) | MLX (`mlx_audio`) | transformers on CUDA (`scripts/cohere_cuda_runtime.py`), same server and verification code on port 50061 |
| Hy-MT (fallback translator) | llama-server on Metal | llama-server on the CPU (keeps the 8 GB GPU for speech) |
| Spoken translation (Qwen3-TTS) | MLX, 6-bit | `qwen-tts` on CUDA, bf16, text embedding table in RAM |
| Keep awake while capturing | `caffeinate` | PowerShell asks Windows (SetThreadExecutionState) |
| Start and stop | Bayān app or `scripts/bayan.sh start/stop` | *Start Bayān* / *Stop Bayān* desktop shortcuts (`Start-Bayan.ps1`, `Stop-Bayan.ps1`) |
| WhisperKit recovery | available | Apple-only; not used |

Written for the PC with a Ryzen 7 5800, 16 GB RAM and an RTX 3070 (8 GB).
GPU memory budget (estimated, not yet measured on the PC):

| | 8 GB card |
|---|---|
| Nemotron, bf16 | ~1.5–2 GB |
| Cohere, 8-bit weights (bitsandbytes, as on the Mac; `COHERE_ASR_BITS=16` for bf16, ~2 GB more) | ~2.5–3 GB |
| Spoken translation, bf16 with its 594 MB text embedding in system RAM | ~1.9 GB |
| Windows desktop (the Ryzen 7 5800 has no integrated graphics) | ~0.5 GB |
| **Total with spoken translation** | **~6.5–7.5 GB** |

The logs say which savings applied ("Cohere loaded with 8-bit weights",
"TTS text embedding kept in RAM"); each falls back to bf16 on the GPU if it
fails. Speed and accuracy will be close to the Mac's but not identical; step
8 measures it.

## 1. Windows prerequisites

1. Windows 11 fully updated.
2. The current NVIDIA Game Ready or Studio driver, installed on **Windows**.
   Do not install a Linux NVIDIA driver inside WSL; WSL uses the Windows one.
3. In an **elevated** PowerShell, from a copy of this repository on Windows
   (or download just that one script):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\windows\Setup-Windows.ps1
   ```

   This installs WSL2 with Ubuntu 24.04, gives WSL 12 GB RAM and *mirrored*
   networking (phones reach the PC's own address), and opens ports 8000 and
   8443 on private networks. Reboot if asked, open "Ubuntu 24.04" once to
   create the Linux user, and run the script again.
4. Set the venue Wi-Fi (and your home network) to **Private** in Windows
   settings, or the firewall rule does not apply.

## 2. Check the GPU from WSL

In the Ubuntu window:

```bash
nvidia-smi
```

It should list the RTX 3070. If it doesn't, update the Windows driver and run
`wsl --shutdown` in PowerShell.

## 3. Get the code inside WSL

Clone into the Linux file system, not `/mnt/c` (model loading is many times
slower across the Windows drive):

```bash
cd ~
git clone <this repository> Islamic_transcription
cd Islamic_transcription
git checkout codex/windows-cuda-port
```

For a private GitHub repository, sign in first, e.g. `gh auth login` or an
SSH key added to GitHub.

Optional: copy `data/references.sqlite` from the Mac into `data/` to skip
rebuilding the Islamic reference database (step 4 builds it otherwise).

## 4. Install

```bash
hf auth login            # once; the Cohere model is gated: accept its form on huggingface.co first
scripts/windows/install_wsl_runtime.sh --accept-hy-mt-license
```

It installs system packages, uv, Node.js and the Hugging Face CLI, the API
environment, the studio, llama.cpp, the Nemotron runtime (PyTorch + NeMo)
and the Cohere runtime (PyTorch + transformers), and downloads the models
(about 6 GB). Re-running skips finished steps. If it stops at the Hugging
Face sign-in, run `hf auth login` and re-run it.

Leave out `--accept-hy-mt-license` if you haven't reviewed the Hy-MT2
license; captions still translate with DeepL.

## 5. Settings

The installer creates `.env` from `.env.windows.example`. Fill in the same
secrets as on the Mac: `ADMIN_PASSWORD` (or `ADMIN_PASSWORD_HASH`),
`SESSION_SECRET` and `DEEPL_API_KEY`. The lines marked `PC:` are already set
for this machine.

## 6. Start, then record Cohere's device check once

```bash
scripts/windows/start_stack.sh
```

Keep that window open: it runs everything, and Ctrl+C stops it. From Windows,
the **Start Bayān** desktop shortcut (`scripts\windows\Start-Bayan.ps1`, made by
the setup script) does the same and opens the studio; **Stop Bayān**
(`Stop-Bayan.ps1`) ends every service and model. Linux may keep some memory
cached; `Stop-Bayan.ps1 -ShutdownLinux` frees it, but also closes anything else
running in that Ubuntu. Nothing starts with Windows.

The API only uses Cohere after a one-time speed check on this machine.
Leave the stack running and, in a second Ubuntu window, start Cohere and time
it on any 55–65 second Arabic recording (16 kHz mono WAV):

```bash
cd ~/Islamic_transcription
scripts/start_cohere_asr_server.sh &            # loads Cohere (~30 s)
ffmpeg -i khutbah.mp3 -ss 120 -t 60 -ar 16000 -ac 1 sample.wav
.venv/bin/python scripts/check_cohere_asr.py sample.wav
```

It writes `data/device-checks/cohere-asr.json`. It should pass with a real-time
factor well under 0.7. Stop that Cohere copy (`kill %1`); the API then starts
its own copy whenever a Verified session begins.

## 7. First test

1. `curl -s http://127.0.0.1:8780/api/v2/health/ready | python3 -m json.tool`:
   `nemotron_asr.available` should be true. `cohere_asr.configured` should be
   true once step 6 is done, and `server_available` turns true when a session
   starts.
2. Open http://localhost:8000, sign in, prepare a short session with the
   microphone or mixer input, and speak or play Arabic audio. Captions should
   appear within a second or two, and the first verified caption a few
   seconds later.
3. From a phone on the same network, open the LAN address that
   `start_stack.sh` prints. For a phone microphone, use the `https://…:8443`
   address and install `data/certs/venue-ca.crt` on the phone, as at the venue.

## 8. Measure it against the Mac (optional)

Copy `benchmarks/data` from the Mac (or fetch it as on the Mac, see
docs/evaluation.md), stop the live stack, then:

```bash
set -a && . ./.env && set +a
.venv/bin/python scripts/run_sermon_evaluation.py --split dev --mode adaptive \
  --caption-delivery verified --translation agreement \
  --ids sat_sermon_13_dev sat_sermon_17_dev sat_sermon_33_dev \
  --output benchmarks/results/sermon-v1/pc-sub.json
.venv/bin/python scripts/caption_report.py benchmarks/results/sermon-v1/pc-sub.json
```

The Mac scores about 5.5% on-air WER at 91% coverage on these three sermons.
Within a point or so is the same system. Much worse means something in the
port needs adjusting (below).

## If something doesn't work

- **Logs:** `data/logs/nemotron.log`, `edge-api.log`, `cohere-asr.log`,
  `hy-mt.log`, `lan-proxy.log`.
- **Nemotron fails to load or streams nothing.** The port relies on NeMo's
  `EncDecRNNTBPEModelWithPrompt` (installed from NeMo's main branch). If
  NeMo rejects the streaming settings, the log says so and falls back to the
  model's default. Try `NEMOTRON_ATT_CONTEXT=56,0` in `.env`, or pin a NeMo
  commit with `NEMO_PIP_SPEC=... scripts/install_nemotron_cuda.sh`.
- **Captions are garbled or not Arabic.** Check the log line "ar-AR prompt
  index" from the installer. The sidecar applies the language prompt as
  NeMo's `PromptStreamingMixin` does.
- **Cohere fails to load.** It needs a recent transformers (`>=4.57`). The
  runtime falls back to the model repository's own code if
  `CohereAsrForConditionalGeneration` is missing.
- **Out of GPU memory.** Close games and other GPU apps (readiness warns
  below 2.7 GB free before Cohere loads, 4.6 GB with spoken translation).
  Hy-MT should be on the CPU (`HY_MT_GPU_LAYERS=0`). Check the Cohere and
  TTS logs for the 8-bit and RAM-embedding lines above.
- **Phones can't connect.** Check that the network is Private, that
  `.wslconfig` has `networkingMode=mirrored` (then `wsl --shutdown`), and that
  `start_stack.sh` printed a LAN address. To force one:
  `VENUE_LAN_ADDRESS=192.168.x.y scripts/generate_lan_tls.sh`.
- **The stack stops when the window closes.** That's how WSL works: keep the
  `start_stack.sh` window open during the khutbah.
- **Windows sleeps mid-khutbah.** While audio is captured the API asks
  Windows to stay awake with the display on (through `powershell.exe`, WSL
  interop). Closing a laptop lid can still sleep it; on battery set sleep to
  "Never" for the event.
