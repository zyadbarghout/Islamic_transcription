class IltpPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.step = sampleRate / this.targetRate;
    this.source = new Float32Array(4096);
    this.sourceLength = 0;
    this.cursor = 0;
    this.packet = new Int16Array(1600);
    this.packetOffset = 0;
    this.port.onmessage = (event) => {
      if (event.data?.type !== "flush") return;
      this.emitPacket(this.packetOffset);
      this.port.postMessage({ type: "flushed", id: event.data.id });
    };
  }

  emitPacket(length) {
    if (length <= 0) return;
    const payload = length === this.packet.length
      ? this.packet
      : this.packet.slice(0, length);
    let energy = 0;
    let peak = 0;
    for (let index = 0; index < payload.length; index += 1) {
      const normalized = payload[index] / 32768;
      energy += normalized * normalized;
      peak = Math.max(peak, Math.abs(normalized));
    }
    this.port.postMessage(
      {
        type: "audio",
        pcm: payload.buffer,
        rms: Math.sqrt(energy / payload.length),
        peak,
      },
      [payload.buffer],
    );
    this.packet = new Int16Array(1600);
    this.packetOffset = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel || channel.length === 0) return true;
    if (this.sourceLength + channel.length > this.source.length) {
      const expanded = new Float32Array(
        Math.max(this.source.length * 2, this.sourceLength + channel.length),
      );
      expanded.set(this.source.subarray(0, this.sourceLength));
      this.source = expanded;
    }
    this.source.set(channel, this.sourceLength);
    this.sourceLength += channel.length;
    while (this.cursor + 1 < this.sourceLength) {
      const left = Math.floor(this.cursor);
      const mix = this.cursor - left;
      const sample =
        this.source[left] * (1 - mix) + this.source[left + 1] * mix;
      const clipped = Math.max(-1, Math.min(1, sample));
      this.packet[this.packetOffset] =
        clipped < 0 ? clipped * 32768 : clipped * 32767;
      this.packetOffset += 1;
      this.cursor += this.step;
      if (this.packetOffset === this.packet.length) {
        this.emitPacket(this.packetOffset);
      }
    }
    // A resampling step can cross the end of this render quantum. Retain the
    // excess cursor offset for the next block instead of skipping source time.
    const consumed = Math.min(this.sourceLength, Math.floor(this.cursor));
    if (consumed > 0) {
      this.source.copyWithin(0, consumed, this.sourceLength);
      this.sourceLength -= consumed;
      this.cursor -= consumed;
    }
    return true;
  }
}

registerProcessor("iltp-pcm-processor", IltpPcmProcessor);
