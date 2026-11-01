import { api, websocketUrl } from "./api";
import type { InputProfile } from "./types";

export interface AudioTelemetry {
  rms: number;
  peak: number;
  acknowledgedSeq: number;
  bufferedSeconds: number;
}

export interface LiveAudioCapture {
  stop: () => Promise<void>;
  sessionSeconds?: () => number;
}

export class CaptureInUseError extends Error {
  owner: string;

  constructor(owner: string, message: string) {
    super(message);
    this.name = "CaptureInUseError";
    this.owner = owner;
  }
}

export interface CaptureIdentity {
  id: string;
  label: string;
  takeover?: boolean;
}

interface WorkletAudioPacket {
  type?: "audio";
  pcm: ArrayBuffer;
  rms: number;
  peak: number;
}

interface WorkletFlushedPacket {
  type: "flushed";
  id: string;
}

type WorkletPacket = WorkletAudioPacket | WorkletFlushedPacket;

function requireMicrophoneApi(): MediaDevices {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      "Phone microphone access requires the secure HTTPS studio. Install the venue certificate, then reopen the HTTPS link.",
    );
  }
  return navigator.mediaDevices;
}

type AudioSocket = WebSocket & { __lastAcceptedAudioSeq?: number; __sampleCursor?: number };

function openSocket(url: string): Promise<AudioSocket> {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(url);
    const timer = window.setTimeout(() => {
      socket.close();
      reject(new Error("Timed out while acquiring audio capture"));
    }, 10_000);
    socket.binaryType = "arraybuffer";
    socket.onmessage = (message) => {
      const payload = JSON.parse(message.data as string) as {
        type: string;
        code?: string;
        detail?: string;
        owner?: string;
        payload?: { last_accepted_audio_seq?: number; audio_sample_cursor?: number };
      };
      if (payload.type === "capture.ready") {
        (socket as AudioSocket).__lastAcceptedAudioSeq =
          payload.payload?.last_accepted_audio_seq ?? -1;
        (socket as AudioSocket).__sampleCursor = payload.payload?.audio_sample_cursor ?? 0;
        window.clearTimeout(timer);
        socket.onmessage = null;
        socket.onerror = null;
        socket.onclose = null;
        resolve(socket as AudioSocket);
      } else if (payload.type === "error") {
        window.clearTimeout(timer);
        socket.close();
        if (payload.code === "capture_in_use") {
          reject(
            new CaptureInUseError(
              payload.owner ?? "another device",
              payload.detail ?? "Audio capture is already active",
            ),
          );
        } else {
          reject(new Error(payload.detail ?? "Could not open the audio stream"));
        }
      }
    };
    socket.onerror = () => {
      window.clearTimeout(timer);
      socket.close();
      reject(new Error("Could not open the edge audio stream"));
    };
    socket.onclose = () => {
      window.clearTimeout(timer);
      reject(new Error("The edge audio stream closed before capture was ready"));
    };
  });
}

export async function startAudioCapture(
  sessionId: string,
  deviceId: string,
  profile: InputProfile,
  onTelemetry: (telemetry: AudioTelemetry) => void,
  onStatus: (message: string) => void,
  identity: CaptureIdentity = {
    id: crypto.randomUUID(),
    label: "This device",
  },
): Promise<LiveAudioCapture> {
  const processing = profile === "microphone";
  const media = await requireMicrophoneApi().getUserMedia({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      echoCancellation: processing,
      noiseSuppression: processing,
      autoGainControl: processing,
    },
  });
  const context = new AudioContext({ latencyHint: "interactive" });
  const source = context.createMediaStreamSource(media);
  const track = media.getAudioTracks()[0];
  if (!track) {
    media.getTracks().forEach((item) => item.stop());
    await context.close();
    throw new Error("The browser did not provide a microphone audio track");
  }
  track.onmute = () => {
    onStatus("No microphone signal · choose another input or use Chrome/Safari");
  };
  track.onunmute = () => {
    onStatus("Live · microphone signal restored");
  };
  return startNodeAudioCapture({
    sessionId,
    context,
    source,
    onTelemetry,
    onStatus,
    identity,
    noSignalMessage: "No microphone signal · choose another input or use Chrome/Safari",
    restoredMessage: "Live · microphone signal restored",
    monitorAudio: false,
    cleanup: () => media.getTracks().forEach((item) => item.stop()),
  });
}

export async function startVideoElementCapture(
  sessionId: string,
  element: HTMLMediaElement,
  onTelemetry: (telemetry: AudioTelemetry) => void,
  onStatus: (message: string) => void,
  identity: CaptureIdentity = {
    id: crypto.randomUUID(),
    label: "Video test source",
  },
): Promise<LiveAudioCapture> {
  if (element.readyState < HTMLMediaElement.HAVE_METADATA) {
    throw new Error("Wait for the video to finish loading before going live");
  }
  const context = new AudioContext({ latencyHint: "interactive" });
  const source = context.createMediaElementSource(element);
  const capture = await startNodeAudioCapture({
    sessionId,
    context,
    source,
    onTelemetry,
    onStatus,
    identity,
    noSignalMessage: "The video is not producing audio",
    restoredMessage: "Live · video audio restored",
    monitorAudio: true,
    cleanup: () => element.pause(),
  });
  let epoch = crypto.randomUUID();
  let stopped = false;
  let saving: Promise<void> | null = null;
  const markers: string[] = [];
  const sourceId = `video:${element.dataset.sourceId ?? "internal"}`;
  const mark = () => {
    if (stopped || !capture.sessionSeconds || !Number.isFinite(element.currentTime)) return;
    // Snapshot the event clock now, not when the previous network request ends.
    // Never silently lose a seek/pause discontinuity behind an in-flight marker.
    if (markers.length >= 32) {
      onStatus("Recording sync marker could not be saved");
      return;
    }
    markers.push(JSON.stringify({
      session_seconds: capture.sessionSeconds(), media_seconds: element.currentTime,
      source_id: sourceId, epoch, kind: "video",
    }));
    if (!saving) saving = (async () => {
      while (markers.length) {
        const body = markers.shift()!;
        try { await api(`/api/v2/sessions/${sessionId}/sync`, { method: "POST", body, signal: AbortSignal.timeout(5000) }); }
        catch { onStatus("Recording sync marker could not be saved"); }
      }
    })().finally(() => { saving = null; });
  };
  const discontinuity = () => { epoch = crypto.randomUUID(); mark(); };
  ["play", "pause", "seeking", "seeked", "ratechange"].forEach((name) => element.addEventListener(name, discontinuity));
  const timer = window.setInterval(mark, 5000);
  mark();
  return {
    sessionSeconds: capture.sessionSeconds,
    stop: async () => {
      mark();
      stopped = true;
      window.clearInterval(timer);
      ["play", "pause", "seeking", "seeked", "ratechange"].forEach((name) => element.removeEventListener(name, discontinuity));
      await capture.stop();
      await Promise.race([saving, new Promise<void>((resolve) => window.setTimeout(resolve, 1500))]);
    },
  };
}

interface NodeCaptureOptions {
  sessionId: string;
  context: AudioContext;
  source: AudioNode;
  onTelemetry: (telemetry: AudioTelemetry) => void;
  onStatus: (message: string) => void;
  identity: CaptureIdentity;
  noSignalMessage: string;
  restoredMessage: string;
  monitorAudio: boolean;
  cleanup: () => void;
}

async function startNodeAudioCapture({
  sessionId,
  context,
  source,
  onTelemetry,
  onStatus,
  identity,
  noSignalMessage,
  restoredMessage,
  monitorAudio,
  cleanup,
}: NodeCaptureOptions): Promise<LiveAudioCapture> {
  const query = new URLSearchParams({
    capture_id: identity.id,
    owner: identity.label,
  });
  if (identity.takeover) query.set("takeover", "true");
  const socketUrl = websocketUrl(
    `/api/v2/sessions/${sessionId}/audio?${query}`,
  );
  let socket: AudioSocket;
  try {
    socket = await openSocket(socketUrl);
  } catch (caught) {
    source.disconnect();
    cleanup();
    await context.close();
    throw caught;
  }
  try {
    const workletUrl = new URL("/live-assets/audio-worklet.js", window.location.href);
    // The worklet lives outside Vite's hashed asset graph. Couple its cache
    // key to this bundle so a deployed capture fix cannot leave an older
    // processor running from the browser cache.
    workletUrl.searchParams.set("v", new URL(import.meta.url).pathname);
    await context.audioWorklet.addModule(workletUrl.toString());
  } catch (caught) {
    socket.close();
    source.disconnect();
    cleanup();
    await context.close();
    throw caught;
  }
  const worklet = new AudioWorkletNode(context, "iltp-pcm-processor", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
  });
  const mute = context.createGain();
  mute.gain.value = 0;
  source.connect(worklet).connect(mute).connect(context.destination);
  if (monitorAudio) source.connect(context.destination);

  // A fresh browser capture can rejoin a lease retained by the server.
  // Continue its sequence, otherwise new audio is rejected as replayed PCM.
  let seq = (socket.__lastAcceptedAudioSeq ?? -1) + 1;
  const sampleOrigin = socket.__sampleCursor ?? 0;
  let capturedSamples = 0;
  let acknowledgedSeq = -1;
  let bufferedSeconds = 0;
  let stopped = false;
  let stopping = false;
  let reconnectTimer = 0;
  let reconnectDelay = 500;
  let reconnectAttempt: Promise<AudioSocket> | null = null;
  let lastAckAt = performance.now();
  let gapPending = false;
  let silentPackets = 0;
  let noSignalWarned = false;
  let captureLost = false;
  let lastTelemetryAt = 0;
  let resolveStopped: (() => void) | null = null;
  let resolvePendingDrained: (() => void) | null = null;
  const pending = new Map<number, ArrayBuffer>();
  const sentOnSocket = new Set<number>();
  const maxPendingPackets = 1_200;
  const maxPacketsInFlight = 200;
  function sendPending() {
    if (socket.readyState !== WebSocket.OPEN) return;
    for (const [packetSeq, envelope] of pending) {
      if (sentOnSocket.size >= maxPacketsInFlight) break;
      if (sentOnSocket.has(packetSeq)) continue;
      socket.send(envelope);
      sentOnSocket.add(packetSeq);
    }
  }

  function handleSocketMessage(next: AudioSocket, message: MessageEvent) {
    if (next !== socket) return;
    const payload = JSON.parse(message.data as string) as {
      type: string;
      code?: string;
      detail?: string;
      payload?: { audio_seq?: number; buffered_seconds?: number };
    };
    if (payload.type === "audio.ack") {
      lastAckAt = performance.now();
      acknowledgedSeq = Math.max(
        acknowledgedSeq,
        payload.payload?.audio_seq ?? acknowledgedSeq,
      );
      bufferedSeconds =
        payload.payload?.buffered_seconds ??
        Math.max(0, (seq - acknowledgedSeq) / 10);
      for (const packetSeq of pending.keys()) {
        if (packetSeq <= acknowledgedSeq) {
          pending.delete(packetSeq);
          sentOnSocket.delete(packetSeq);
        }
      }
      sendPending();
      if (pending.size === 0) {
        resolvePendingDrained?.();
        resolvePendingDrained = null;
      }
    } else if (payload.type === "error") {
      onStatus(payload.detail ?? "The edge rejected an audio packet");
      if (payload.code === "capture_replaced") {
        captureLost = true;
        if (!stopping && !stopped) {
          worklet.port.onmessage = null;
          source.disconnect();
          worklet.disconnect();
          mute.disconnect();
          cleanup();
          void context.close();
        }
        next.close();
      }
    } else if (payload.type === "audio.stopped") {
      resolveStopped?.();
      resolveStopped = null;
    }
  }

  function attachSocket(next: AudioSocket) {
    if (stopping && !captureLost) {
      // A graceful stop may already be awaiting this reconnect so it can
      // deliver the buffered tail and explicit stop marker.
      socket = next;
      return;
    }
    if (stopped || stopping || captureLost) {
      next.close(1000, "operator stopped");
      return;
    }
    socket = next;
    const connected = () => {
      reconnectDelay = 500;
      lastAckAt = performance.now();
      sentOnSocket.clear();
      const committed = next.__lastAcceptedAudioSeq;
      if (typeof committed === "number") {
        acknowledgedSeq = Math.max(acknowledgedSeq, committed);
        for (const packetSeq of pending.keys()) {
          if (packetSeq <= committed) pending.delete(packetSeq);
        }
      }
      sendPending();
      onStatus("Live · audio reconnected");
    };
    if (next.readyState === WebSocket.OPEN) connected();
    else if (next.readyState === WebSocket.CONNECTING) next.onopen = connected;
    else {
      onStatus("Audio reconnecting · speech is buffered on this device");
      scheduleReconnect();
      return;
    }
    next.onmessage = (message) => handleSocketMessage(next, message);
    next.onerror = () => next.close();
    next.onclose = () => {
      if (next !== socket || stopped || captureLost) return;
      onStatus("Audio reconnecting · speech is buffered on this device");
      reconnectTimer = window.setTimeout(() => {
        void reconnectSocket()
          .then(attachSocket)
          .catch(() => scheduleReconnect());
      }, reconnectDelay);
      reconnectDelay = Math.min(4_000, reconnectDelay * 1.7);
    };
  }
  function reconnectSocket(): Promise<AudioSocket> {
    if (reconnectAttempt) return reconnectAttempt;
    const reconnectQuery = new URLSearchParams({
      capture_id: identity.id,
      owner: identity.label,
    });
    const attempt = openSocket(
      websocketUrl(`/api/v2/sessions/${sessionId}/audio?${reconnectQuery}`),
    );
    reconnectAttempt = attempt;
    void attempt.finally(() => {
      if (reconnectAttempt === attempt) reconnectAttempt = null;
    }).catch(() => undefined);
    return attempt;
  }
  function scheduleReconnect() {
    if (stopped || captureLost) return;
    reconnectTimer = window.setTimeout(() => {
      void reconnectSocket()
        .then(attachSocket)
        .catch(() => scheduleReconnect());
    }, reconnectDelay);
    // The server retains a disconnected capture for six seconds. Always retry
    // inside that lease so a network wobble cannot force an acoustic reset.
    reconnectDelay = Math.min(4_000, reconnectDelay * 1.7);
  }
  attachSocket(socket);

  worklet.port.onmessage = (message: MessageEvent<WorkletPacket>) => {
    if (stopped) return;
    if (message.data.type === "flushed") {
      // Ask the server to ACK the final sequence immediately. Normal capture
      // ACKs every fifth packet; without this marker Pause could wait the full
      // fallback timeout even though the last word was already delivered.
      const lastPending = Array.from(pending.entries()).at(-1);
      if (lastPending) {
        const [packetSeq, envelope] = lastPending;
        const tailView = new DataView(envelope);
        tailView.setUint8(12, tailView.getUint8(12) | 1);
        sentOnSocket.delete(packetSeq);
        sendPending();
      }
      return;
    }
    if (message.data.rms < 0.0005 && message.data.peak < 0.001) {
      silentPackets += 1;
      if (silentPackets >= 30 && !noSignalWarned) {
        noSignalWarned = true;
        onStatus(noSignalMessage);
      }
    } else {
      silentPackets = 0;
      if (noSignalWarned) {
        noSignalWarned = false;
        onStatus(restoredMessage);
      }
    }
    const pcm = new Uint8Array(message.data.pcm);
    const packetSamples = pcm.byteLength / 2;
    const packetStartSample = sampleOrigin + capturedSamples;
    capturedSamples += packetSamples;
    const envelope = new ArrayBuffer(13 + pcm.byteLength);
    const view = new DataView(envelope);
    view.setUint32(0, seq, true);
    // Bit 2 declares that this timestamp is the absolute session-audio clock,
    // rather than the historical page performance clock. The server can then
    // preserve real reconnect gaps instead of compressing them out of ASR and
    // subtitle timing.
    view.setFloat64(4, packetStartSample / 16, true);
    view.setUint8(12, (gapPending ? 2 : 0) | 4);
    gapPending = false;
    new Uint8Array(envelope, 13).set(pcm);
    pending.set(seq, envelope);
    if (pending.size > maxPendingPackets) {
      const oldest = pending.keys().next().value as number | undefined;
      if (oldest !== undefined) {
        pending.delete(oldest);
        sentOnSocket.delete(oldest);
      }
      gapPending = true;
      const firstRetained = pending.values().next().value as ArrayBuffer | undefined;
      if (firstRetained) {
        const retainedView = new DataView(firstRetained);
        retainedView.setUint8(12, retainedView.getUint8(12) | 2);
      }
      onStatus("Audio gap · the reconnect buffer overflowed");
    }
    if (socket.readyState === WebSocket.OPEN) {
      if (pending.size >= 80 && performance.now() - lastAckAt > 8_000) {
        // OPEN only means the browser has not observed a TCP close. If ACKs
        // stop, reconnect while the complete PCM replay is still in memory.
        socket.close(4000, "audio acknowledgement timeout");
      } else {
        sendPending();
      }
    }
    seq += 1;
    const telemetryAt = performance.now();
    if (telemetryAt - lastTelemetryAt >= 200) {
      lastTelemetryAt = telemetryAt;
      onTelemetry({
        rms: message.data.rms,
        peak: message.data.peak,
        acknowledgedSeq: Math.max(0, acknowledgedSeq),
        bufferedSeconds,
      });
    }
  };
  let resumeTimer = 0;
  try {
    await Promise.race([
      context.resume(),
      new Promise<never>((_, reject) => {
        resumeTimer = window.setTimeout(
          () => reject(new Error("Audio playback did not resume")),
          8_000,
        );
      }),
    ]);
  } catch {
    // Browsers may leave AudioContext.resume() pending until a new gesture.
    // Release the lease instead of trapping the studio in a busy state.
    stopped = true;
    window.clearTimeout(reconnectTimer);
    worklet.port.onmessage = null;
    source.disconnect();
    worklet.disconnect();
    mute.disconnect();
    cleanup();
    if (socket.readyState === WebSocket.OPEN) socket.send("stop");
    socket.close();
    await context.close().catch(() => undefined);
    throw new Error("Browser blocked automatic audio restart. Press Resume live to continue.");
  } finally {
    window.clearTimeout(resumeTimer);
  }

  return {
    sessionSeconds: () => (sampleOrigin + capturedSamples) / 16000,
    stop: async () => {
      if (stopped || stopping) return;
      stopping = true;
      window.clearTimeout(reconnectTimer);
      source.disconnect();
      // AudioWorklet emits 100 ms packets. Flush the final partial packet
      // before closing the websocket; otherwise every pause can cut as much
      // as the last 99 ms of the speaker's word.
      const flushId = crypto.randomUUID();
      await Promise.race([
        new Promise<void>((resolve) => {
          const receive = worklet.port.onmessage;
          worklet.port.onmessage = (message: MessageEvent<WorkletPacket>) => {
            receive?.call(worklet.port, message);
            if (message.data.type === "flushed" && message.data.id === flushId) {
              resolve();
            }
          };
          worklet.port.postMessage({ type: "flush", id: flushId });
        }),
        new Promise<void>((resolve) => window.setTimeout(resolve, 250)),
      ]);
      stopped = true;
      worklet.port.onmessage = null;
      worklet.disconnect();
      mute.disconnect();
      cleanup();

      let stopSocket = socket;
      if (stopSocket.readyState !== WebSocket.OPEN && !captureLost) {
        try {
          stopSocket = await (reconnectAttempt ?? reconnectSocket());
          socket = stopSocket;
          sentOnSocket.clear();
          const committed = stopSocket.__lastAcceptedAudioSeq;
          if (typeof committed === "number") {
            acknowledgedSeq = Math.max(acknowledgedSeq, committed);
            for (const packetSeq of pending.keys()) {
              if (packetSeq <= committed) pending.delete(packetSeq);
            }
          }
          stopSocket.onmessage = (message) =>
            handleSocketMessage(stopSocket, message);
          stopSocket.onerror = () => stopSocket.close();
          sendPending();
        } catch {
          // The server's retained stream will still finalize after its lease.
        }
      }
      if (stopSocket.readyState === WebSocket.OPEN) {
        if (pending.size > 0) {
          const pendingDrained = new Promise<void>((resolve) => {
            resolvePendingDrained = resolve;
          });
          sendPending();
          await Promise.race([
            pendingDrained,
            new Promise<void>((resolve) => window.setTimeout(resolve, 8_000)),
          ]);
          resolvePendingDrained = null;
          // Keep WebSocket ordering as a final fallback if ACK delivery was
          // interrupted after the server had already accepted the packets.
          for (const [packetSeq, envelope] of pending) {
            if (!sentOnSocket.has(packetSeq)) stopSocket.send(envelope);
          }
        }
        const acknowledgedStop = new Promise<void>((resolve) => {
          resolveStopped = resolve;
        });
        stopSocket.send("stop");
        await Promise.race([
          acknowledgedStop,
          new Promise<void>((resolve) => window.setTimeout(resolve, 25_000)),
        ]);
        stopSocket.close(1000, "operator stopped");
      }
      pending.clear();
      await context.close();
    },
  };
}

export async function listAudioInputs(
  requestPermission = false,
): Promise<MediaDeviceInfo[]> {
  if (!navigator.mediaDevices) {
    if (requestPermission) requireMicrophoneApi();
    return [];
  }
  let permissionStream: MediaStream | null = null;
  if (requestPermission) {
    permissionStream = await requireMicrophoneApi().getUserMedia({ audio: true });
  }
  const devices = await navigator.mediaDevices.enumerateDevices();
  permissionStream?.getTracks().forEach((track) => track.stop());
  return devices.filter((device) => device.kind === "audioinput");
}

export async function startInputMonitor(
  deviceId: string,
  profile: InputProfile,
  onTelemetry: (telemetry: AudioTelemetry) => void,
): Promise<LiveAudioCapture> {
  const processing = profile === "microphone";
  const media = await requireMicrophoneApi().getUserMedia({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      echoCancellation: processing,
      noiseSuppression: processing,
      autoGainControl: processing,
    },
  });
  const context = new AudioContext({ latencyHint: "interactive" });
  const source = context.createMediaStreamSource(media);
  const analyser = context.createAnalyser();
  analyser.fftSize = 1_024;
  source.connect(analyser);
  const samples = new Float32Array(analyser.fftSize);
  let stopped = false;
  let frame = 0;
  let lastTelemetryAt = 0;

  const read = (now = performance.now()) => {
    if (stopped) return;
    if (now - lastTelemetryAt >= 100) {
      lastTelemetryAt = now;
      analyser.getFloatTimeDomainData(samples);
      let energy = 0;
      let peak = 0;
      for (const sample of samples) {
        energy += sample * sample;
        peak = Math.max(peak, Math.abs(sample));
      }
      onTelemetry({
        rms: Math.sqrt(energy / samples.length),
        peak,
        acknowledgedSeq: 0,
        bufferedSeconds: 0,
      });
    }
    frame = window.requestAnimationFrame(read);
  };
  await context.resume();
  read();

  return {
    stop: async () => {
      stopped = true;
      window.cancelAnimationFrame(frame);
      source.disconnect();
      analyser.disconnect();
      media.getTracks().forEach((track) => track.stop());
      await context.close();
    },
  };
}

export interface VoiceSampleRecorder {
  seconds: () => number;
  stop: () => Promise<Blob>;
  cancel: () => Promise<void>;
}

export function pcm16Wav(chunks: Int16Array[], sampleRate: number): Blob {
  const samples = chunks.reduce((total, chunk) => total + chunk.length, 0);
  const header = new DataView(new ArrayBuffer(44));
  const text = (offset: number, value: string) =>
    [...value].forEach((char, index) => header.setUint8(offset + index, char.charCodeAt(0)));
  text(0, "RIFF");
  header.setUint32(4, 36 + samples * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, sampleRate, true);
  header.setUint32(28, sampleRate * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  text(36, "data");
  header.setUint32(40, samples * 2, true);
  return new Blob([header.buffer, ...chunks.map((chunk) => chunk.slice().buffer)], { type: "audio/wav" });
}

/** Record a consented voice sample (16 kHz mono WAV), unprocessed so the voice stays natural. */
export async function recordVoiceSample(
  deviceId: string,
  onLevel: (peak: number) => void,
): Promise<VoiceSampleRecorder> {
  const media = await requireMicrophoneApi().getUserMedia({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : undefined,
      channelCount: 1,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  const context = new AudioContext({ latencyHint: "interactive" });
  const source = context.createMediaStreamSource(media);
  const release = async () => {
    source.disconnect();
    media.getTracks().forEach((track) => track.stop());
    await context.close();
  };
  try {
    const workletUrl = new URL("/live-assets/audio-worklet.js", window.location.href);
    workletUrl.searchParams.set("v", new URL(import.meta.url).pathname);
    await context.audioWorklet.addModule(workletUrl.toString());
  } catch (caught) {
    await release();
    throw caught;
  }
  const worklet = new AudioWorkletNode(context, "iltp-pcm-processor", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [1],
  });
  const mute = context.createGain();
  mute.gain.value = 0;
  source.connect(worklet).connect(mute).connect(context.destination);
  const chunks: Int16Array[] = [];
  let samples = 0;
  worklet.port.onmessage = (message: MessageEvent<WorkletPacket>) => {
    if (message.data.type === "flushed") return;
    const chunk = new Int16Array(message.data.pcm);
    chunks.push(chunk);
    samples += chunk.length;
    onLevel(message.data.peak);
  };
  await context.resume();
  const finish = async () => {
    worklet.port.onmessage = null;
    worklet.disconnect();
    mute.disconnect();
    await release();
  };
  return {
    seconds: () => samples / 16_000,
    stop: async () => {
      await finish();
      return pcm16Wav(chunks, 16_000);
    },
    cancel: finish,
  };
}
