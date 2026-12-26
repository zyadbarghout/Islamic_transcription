import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../public/audio-worklet.js', import.meta.url), 'utf8');
function resample(rate, blockSize) {
  const packets = [];
  let Processor;
  vm.runInNewContext(source, {
    sampleRate: rate,
    AudioWorkletProcessor: class { port = { postMessage: packet => packets.push(...new Int16Array(packet.pcm)) }; },
    registerProcessor: (_name, processor) => { Processor = processor; },
  });
  const processor = new Processor();
  const samples = Float32Array.from({ length: rate }, (_, index) => Math.sin(index * 0.13) * 0.7);
  for (let index = 0; index < samples.length; index += blockSize) {
    processor.process([[samples.subarray(index, index + blockSize)]]);
  }
  return [...packets, ...processor.packet.subarray(0, processor.packetOffset)];
}
for (const rate of [44100, 48000]) {
  test(`resampling ${rate} Hz preserves the same clock across render blocks`, () => {
    const reference = resample(rate, rate);
    const streamed = resample(rate, 128);
    assert.equal(streamed.length, 16000);
    assert.equal(reference.length, streamed.length);
    assert.ok(streamed.every((sample, index) => Math.abs(sample - reference[index]) <= 1));
  });
}
