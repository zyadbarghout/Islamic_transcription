# Venue-edge infrastructure

Production inference runs natively on Apple silicon. Docker remains a
development/CI compatibility target because a Linux container cannot use the
Mac's Core ML, Neural Engine, and Metal paths effectively.

The native stack is intentionally small:

- `com.iltp.nemotron`: Bayān's persistent FluidAudio/Core ML streaming edge,
  bound to `127.0.0.1:50062`. The 560 ms multilingual model consumes only new
  chunks and flushes its decoder cache at utterance finalization.
- WhisperKit recovery: an on-demand process bound to `127.0.0.1:50060`. It is
  not registered with launchd and starts only when Nemotron is unavailable or
  a stored legacy session requests it.
- Cohere adaptive finalizer: an optional on-demand MLX process bound to
  `127.0.0.1:50061`. It warms for Balanced sessions after the device gate,
  processes risky semantic units only, and unloads after the session/idle TTL.
- `com.iltp.hy-mt`: `llama.cpp`/Metal with Hy-MT2 1.8B Q4, bound to
  `127.0.0.1:8081`. This service is installed only after model-license
  acceptance is recorded.
- `com.iltp.edge-api`: one FastAPI process on loopback port 8780 with SQLite
  WAL storage.
- `com.iltp.lan-proxy`: a content-blind system-Python TCP forwarder on HTTP
  port 8000 and HTTPS port 8443. It carries HTTP(S) and WebSockets to the
  loopback API and allows full hotspot moderator access without exposing either
  inference server. A private venue CA and IP-specific server certificate are
  generated under ignored `data/certs/`.

Install the runtime with `scripts/install_edge_runtime.sh`, then install the
launch agents with `scripts/install_launchd_services.sh`. Logs are content-free
by policy and live under ignored `data/logs/`.

The proxy regenerates its leaf certificate whenever the active LAN/hotspot IP
changes. Restart the launch agents after changing networks. Phones first
download the CA profile from the HTTP onboarding QR, explicitly trust it, then
open the HTTPS studio; this is required for browser microphone permission.

Audience captions are served directly by the edge API over the venue LAN. No
public relay or cloud caption store is part of the live runtime.
