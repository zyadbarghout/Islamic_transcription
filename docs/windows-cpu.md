# Native Windows rehearsal on CPU

For one laptop, run the studio at [127.0.0.1:8000](http://127.0.0.1:8000/).
Use the studio password in the sign-in form. The DeepL key belongs only in
the masked setup window. The two credentials have different purposes.

## Daily use

Double-click [Start-LocalAPI.cmd](../scripts/windows/Start-LocalAPI.cmd) to start and
[Stop-LocalAPI.cmd](../scripts/windows/Stop-LocalAPI.cmd) to stop. Alternatively,
from the repository root in PowerShell, start the API with

```powershell
.\.venv\Scripts\python.exe scripts/windows/local_api.py serve
```

Open the link above after startup. On this CPU installation the studio
selects **Whisper Small (CPU)** and **DeepL API** with the saved key.
Choose English and/or German and allow microphone access for a rehearsal.
The CPU profile starts with **Review every caption**. Check the Arabic and
translations before clicking Publish. To change the policy, open Advanced.
After pausing, a subtitle, text or ZIP download can wait up to 35 seconds
for the final speech and translation jobs. If it times out, retry the download.

API clients can create a session with just a title and speaker. The local
launcher enables CPU recognition, and a configured DeepL key selects DeepL
when cloud translation is allowed. Set `target_locales` to `["en","de"]`
for both translations. Explicit choices take precedence. Local-only mode
requires a separate local translator.

Use Ctrl+C in the server console or run the following in a second terminal
to stop the local server, including a background instance.

```powershell
.\.venv\Scripts\python.exe scripts/windows/local_api.py stop
```

To replace the key or password, stop the server, run `setup` below, check
the key, and start again. Blank fields retain the saved values. Enable
the Pro checkbox only with a DeepL API Pro subscription. To remove the
credentials, stop the server and delete `Bayan/LocalAPI/v1` under Windows
Credential Manager, Windows Credentials, Generic Credentials.

The launcher stores the key, an Argon2 password hash and a random session
secret in Windows Credential Manager for the signed-in user. Processes
running as that user may access those credentials. The server loads them
into its process environment. Keep keys out of Git, shell commands and chat.
The server listens on IPv4 loopback only. No LAN sharing is configured.

Audio is decoded locally with faster-whisper in INT8 mode. DeepL receives
text for translation and may charge for usage. Session text and revisions
persist under `data`. This profile produces captions after pauses or at
continuous speech boundaries, without interim words or an independent
speech check. Treat output as unverified. It does not install spoken
translation, the NVIDIA models, or a local translation fallback.

## Rebuild on a new Windows machine

Use Python 3.12 with Tk, uv, Node.js and npm. Run these once from the
repository root with the server stopped. Hadith import and indexing take
several minutes. The import uses pinned citations and skips the online
citation crawl.

```powershell
uv sync --locked --group cpu --group data
npm.cmd --prefix frontend-live ci
npm.cmd --prefix frontend-live run build
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-small',revision='536b0662742c02347bc0e980a01041f333bce120',local_dir='models/whisper-small-cpu',allow_patterns=['config.json','model.bin','tokenizer.json','vocabulary.txt'])"
New-Item -ItemType Directory -Force models/silero-vad
$vad = 'models/silero-vad/silero_vad.onnx'
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx' -OutFile "$vad.download"
if ((Get-FileHash "$vad.download").Hash -ne 'F6F4407B41E05E277E7F5CFD9B9AE957B1DFE763C6076A934734C0B448E09B31') { throw 'Check Silero model revision before continuing' }
Move-Item -LiteralPath "$vad.download" -Destination $vad -Force
.\.venv\Scripts\python.exe scripts/import_quranlab_hadith.py --skip-official-citations
.\.venv\Scripts\python.exe scripts/windows/local_api.py setup
.\.venv\Scripts\python.exe scripts/windows/local_api.py status
.\.venv\Scripts\python.exe scripts/windows/local_api.py check
```

`status` checks for stored settings. `check` calls the DeepL usage endpoint.
Neither prints credentials. Keep the CPU group enabled on future uv syncs.
For the NVIDIA installation see [Windows with WSL2](windows.md).
