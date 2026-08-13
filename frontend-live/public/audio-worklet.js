class IltpPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.step = sampleRate / this.targetRate;
    this.source = [];
    this.cursor = 0;
    this.packet = new Int16Array(1600);
    this.packetOffset = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel || channel.length === 0) return true;
    for (let index = 0; index < channel.length; index += 1) {
      this.source.push(channel[index]);
    }
    while (this.cursor + 1 < this.source.length) {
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
        let energy = 0;
        let peak = 0;
        for (let index = 0; index < this.packet.length; index += 1) {
          const normalized = this.packet[index] / 32768;
          energy += normalized * normalized;
          peak = Math.max(peak, Math.abs(normalized));
        }
        const payload = this.packet;
        this.port.postMessage(
          {
            pcm: payload.buffer,
            rms: Math.sqrt(energy / payload.length),
            peak,
          },
          [payload.buffer],
        );
        this.packet = new Int16Array(1600);
        this.packetOffset = 0;
      }
    }
    const consumed = Math.floor(this.cursor);
    if (consumed > 0) {
      this.source = this.source.slice(consumed);
      this.cursor -= consumed;
    }
    return true;
  }
}

registerProcessor("iltp-pcm-processor", IltpPcmProcessor);
