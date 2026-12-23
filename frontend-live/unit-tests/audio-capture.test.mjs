import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import { stripTypeScriptTypes } from 'node:module';

function harness() {
  const sockets = [], worklets = [], timers = [];
  const intervals = new Set(), listeners = new Map();
  class Socket {
    static OPEN = 1;
    readyState = 1;
    sent = [];
    constructor() { sockets.push(this); }
    send(packet) {
      this.sent.push(packet);
      if (packet instanceof ArrayBuffer) {
        const view = new DataView(packet);
        const seq = view.getUint32(0, true);
        if (seq % 5 === 0 || view.getUint8(12) & 1) {
          queueMicrotask(() => this.onmessage?.({ data: JSON.stringify({ type: 'audio.ack', payload: { audio_seq: seq, buffered_seconds: 0 } }) }));
        }
      }
      if (packet === 'stop') queueMicrotask(() => this.onmessage?.({ data: JSON.stringify({ type: 'audio.stopped' }) }));
    }
    close() { this.readyState = 3; }
    ready(seq, cursor) { this.onmessage({ data: JSON.stringify({ type: 'capture.ready', payload: { last_accepted_audio_seq: seq, audio_sample_cursor: cursor } }) }); }
  }
  class Node {
    port = { postMessage: message => queueMicrotask(() => this.port.onmessage?.({ data: { type: 'flushed', id: message.id } })) };
    gain = {};
    connect() { return this; }
    disconnect() {}
  }
  class Context {
    audioWorklet = { addModule: async () => {} };
    destination = new Node();
    createMediaStreamSource() { return new Node(); }
    createGain() { return new Node(); }
    async resume() {}
    async close() {}
  }
  const source = readFileSync(new URL('../src/audio.ts', import.meta.url), 'utf8')
    .replace('import { api, websocketUrl } from "./api";', 'const api = async () => ({}); const websocketUrl = value => value;')
    .replaceAll('import.meta.url', '"http://localhost/assets/app.js"');
  const compiled = stripTypeScriptTypes(source).replaceAll('export ', '') + '\nexports.startAudioCapture = startAudioCapture;';
  const sandbox = {
    exports: {}, URL, URLSearchParams, ArrayBuffer, Uint8Array, DataView, performance, crypto: { randomUUID: () => 'capture' },
    WebSocket: Socket, AudioContext: Context,
    AudioWorkletNode: class extends Node { constructor() { super(); worklets.push(this); } },
    document: {
      addEventListener(name, fn) { listeners.set(name, fn); },
      removeEventListener(name, fn) { if (listeners.get(name) === fn) listeners.delete(name); },
    },
    window: {
      isSecureContext: true, location: { href: 'http://localhost/' },
      setTimeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; }, clearTimeout() {},
      setInterval(fn) { intervals.add(fn); return fn; },
      clearInterval(fn) { intervals.delete(fn); },
    },
    navigator: { mediaDevices: { getUserMedia: async () => ({ getAudioTracks: () => [{}], getTracks: () => [{ stop() {} }] }) } },
  };
  vm.runInNewContext(compiled, sandbox);
  return { ...sandbox.exports, sockets, worklets, timers, intervals, listeners };
}
const tick = () => new Promise(resolve => setImmediate(resolve));

test('fresh capture continues the retained server sequence and sample clock', async () => {
  const h = harness();
  const starting = h.startAudioCapture('session', '', 'line', () => {}, () => {});
  await tick();
  h.sockets[0].ready(120, 193600);
  const capture = await starting;
  h.worklets[0].port.onmessage({ data: { pcm: new ArrayBuffer(3200), rms: 0.1, peak: 0.2 } });
  const packet = new DataView(h.sockets[0].sent[0]);
  assert.equal(packet.getUint32(0, true), 121);
  assert.equal(packet.getFloat64(4, true), 12100);
  assert.equal(packet.getUint8(12), 4);
  assert.ok(h.listeners.has('visibilitychange'));
  assert.ok(h.intervals.size > 0);
  await capture.stop();
  assert.equal(h.listeners.size, 0);
  assert.equal(h.intervals.size, 0);
  assert.ok(h.sockets[0].sent.some(value => value instanceof ArrayBuffer && (new DataView(value).getUint8(12) & 1)));
});

test('a reconnect completing during stop sends only the stop marker', async () => {
  const h = harness();
  const starting = h.startAudioCapture('session', '', 'line', () => {}, () => {});
  await tick();
  h.sockets[0].ready(-1, 0);
  const capture = await starting;
  h.sockets[0].close();
  h.sockets[0].onclose();
  h.timers.find(timer => timer.ms === 500).fn();
  const stopping = capture.stop();
  await tick();
  h.sockets[1].ready(-1, 0);
  await stopping;
  await tick();
  assert.equal(h.sockets[1].readyState, 3);
  assert.deepEqual(h.sockets[1].sent, ['stop']);
});

test('capture rejects promptly when the server closes before ready', async () => {
  const h = harness();
  const starting = h.startAudioCapture('session', '', 'line', () => {}, () => {});
  await tick();
  h.sockets[0].close();
  h.sockets[0].onclose();
  await assert.rejects(starting, /closed before capture was ready/);
  assert.equal(h.worklets.length, 0);
});
