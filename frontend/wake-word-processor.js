class WakeWordProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.samples = new Int16Array(1280);
        this.position = 0;
        this.energy = 0;
    }

    process(inputs) {
        const channel = inputs[0]?.[0];
        if (!channel) return true;
        for (const sample of channel) {
            this.energy += sample * sample;
            this.samples[this.position++] = Math.round(Math.max(-1, Math.min(1, sample)) * 32767);
            if (this.position === this.samples.length) {
                this.port.postMessage({
                    pcm: this.samples.buffer,
                    level: Math.sqrt(this.energy / this.position),
                }, [this.samples.buffer]);
                this.samples = new Int16Array(1280);
                this.position = 0;
                this.energy = 0;
            }
        }
        return true;
    }
}

registerProcessor("monti-wake-word", WakeWordProcessor);
