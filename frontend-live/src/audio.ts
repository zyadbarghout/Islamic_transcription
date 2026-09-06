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

interface WorkletPacket {
  pcm: ArrayBuffer;
  rms: number;
  peak: number;
}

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
      reject(new Error("Could not open the edge audio stream"));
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
  element: HTMLVideoElement,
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
    await context.audioWorklet.addModule("/live-assets/audio-worklet.js");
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

  let seq = 0;
  const sampleOrigin = socket.__sampleCursor ?? 0;
  let capturedSamples = 0;
  let acknowledgedSeq = -1;
  let bufferedSeconds = 0;
  let stopped = false;
  let reconnectTimer = 0;
  let reconnectDelay = 500;
  let gapPending = false;
  let silentPackets = 0;
  let noSignalWarned = false;
  let captureLost = false;
  let resolveStopped: (() => void) | null = null;
  const pending = new Map<number, ArrayBuffer>();
  function sendPending() {
    if (socket.readyState !== WebSocket.OPEN) return;
    for (const envelope of pending.values()) socket.send(envelope);
  }

  function attachSocket(next: AudioSocket) {
    socket = next;
    const connected = () => {
      reconnectDelay = 500;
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
    else next.onopen = connected;
    next.onmessage = (message) => {
      const payload = JSON.parse(message.data as string) as {
        type: string;
        detail?: string;
        payload?: { audio_seq?: number; buffered_seconds?: number };
      };
      if (payload.type === "audio.ack") {
        acknowledgedSeq = payload.payload?.audio_seq ?? acknowledgedSeq;
        bufferedSeconds =
          payload.payload?.buffered_seconds ??
          Math.max(0, (seq - acknowledgedSeq) / 10);
        for (const packetSeq of pending.keys()) {
          if (packetSeq <= acknowledgedSeq) pending.delete(packetSeq);
        }
      } else if (payload.type === "error") {
        onStatus(payload.detail ?? "The edge rejected an audio packet");
        if (
          (payload as { code?: string }).code === "capture_replaced"
        ) {
          captureLost = true;
          worklet.port.onmessage = null;
          source.disconnect();
          worklet.disconnect();
          mute.disconnect();
          cleanup();
          void context.close();
          next.close();
        }
      } else if (payload.type === "audio.stopped") {
        resolveStopped?.();
        resolveStopped = null;
      }
    };
    next.onerror = () => next.close();
    next.onclose = () => {
      if (stopped || captureLost) return;
      onStatus("Audio reconnecting · speech is buffered on this device");
      reconnectTimer = window.setTimeout(() => {
        const reconnectQuery = new URLSearchParams({
          capture_id: identity.id,
          owner: identity.label,
        });
        void openSocket(
          websocketUrl(`/api/v2/sessions/${sessionId}/audio?${reconnectQuery}`),
        )
          .then(attachSocket)
          .catch(() => scheduleReconnect());
      }, reconnectDelay);
      reconnectDelay = Math.min(10_000, reconnectDelay * 1.7);
    };
  }
  function scheduleReconnect() {
    if (stopped) return;
    reconnectTimer = window.setTimeout(() => {
      const reconnectQuery = new URLSearchParams({
        capture_id: identity.id,
        owner: identity.label,
      });
      void openSocket(
        websocketUrl(`/api/v2/sessions/${sessionId}/audio?${reconnectQuery}`),
      )
        .then(attachSocket)
        .catch(() => scheduleReconnect());
    }, reconnectDelay);
    reconnectDelay = Math.min(10_000, reconnectDelay * 1.7);
  }
  attachSocket(socket);

  worklet.port.onmessage = (message: MessageEvent<WorkletPacket>) => {
    if (stopped) return;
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
    if (pending.size > 300) {
      const oldest = pending.keys().next().value as number | undefined;
      if (oldest !== undefined) pending.delete(oldest);
      gapPending = true;
      const firstRetained = pending.values().next().value as ArrayBuffer | undefined;
      if (firstRetained) {
        const retainedView = new DataView(firstRetained);
        retainedView.setUint8(12, retainedView.getUint8(12) | 2);
      }
      onStatus("Audio gap · the reconnect buffer overflowed");
    }
    if (socket.readyState === WebSocket.OPEN) socket.send(envelope);
    seq += 1;
    onTelemetry({
      rms: message.data.rms,
      peak: message.data.peak,
      acknowledgedSeq: Math.max(0, acknowledgedSeq),
      bufferedSeconds,
    });
  };
  await context.resume();

  return {
    sessionSeconds: () => (sampleOrigin + capturedSamples) / 16000,
    stop: async () => {
      stopped = true;
      window.clearTimeout(reconnectTimer);
      worklet.port.onmessage = null;
      source.disconnect();
      worklet.disconnect();
      mute.disconnect();
      cleanup();
      if (socket.readyState === WebSocket.OPEN) {
        const acknowledgedStop = new Promise<void>((resolve) => {
          resolveStopped = resolve;
        });
        socket.send("stop");
        await Promise.race([
          acknowledgedStop,
          new Promise<void>((resolve) => window.setTimeout(resolve, 25_000)),
        ]);
        socket.close(1000, "operator stopped");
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

  const read = () => {
    if (stopped) return;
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
