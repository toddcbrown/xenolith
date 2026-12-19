/* XENOLITH Web Audio Polyphonic Engine
 * Zero audio files: 100% pure real-time synthesis.
 * Modes:
 *   - telemetry: harmonic drone + microtonal interval voice mapped to watts/CP + W'bal tension
 *   - sauna: warm low-pass pink noise + 6 Hz binaural theta carrier + periodic bowl chime
 *   - focus: pink noise wind bed + 14 Hz binaural beta focus carrier + subtle pulse
 */

window.XenolithSynth = (function () {
  let ctx = null;
  let master = null;
  let running = false;
  let mode = 'telemetry';
  let volume = 0.35;

  // Persistent nodes
  let oscA = null, oscB = null, oscSub = null, oscFifth = null;
  let filter = null;
  let noiseGain = null;
  let noiseSrc = null;
  let droneGain = null;
  let lfo = null, lfoGain = null;
  let chimeTimer = null;

  function createPinkNoiseBuffer(ac) {
    const len = ac.sampleRate * 4;
    const buf = ac.createBuffer(1, len, ac.sampleRate);
    const data = buf.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (let i = 0; i < len; i++) {
      const white = Math.random() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.96900 * b2 + white * 0.1538520;
      b3 = 0.86650 * b3 + white * 0.3104856;
      b4 = 0.55000 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.0168980;
      data[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.04;
      b6 = white * 0.115926;
    }
    return buf;
  }

  function buildGraph() {
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      ctx = new AC();
    }
    master = ctx.createGain();
    master.gain.value = 0.0001;
    master.connect(ctx.destination);

    // Stereo binaural pair
    const panL = ctx.createStereoPanner();
    const panR = ctx.createStereoPanner();
    panL.pan.value = -0.8;
    panR.pan.value = 0.8;
    panL.connect(master);
    panR.connect(master);

    oscA = ctx.createOscillator();
    oscB = ctx.createOscillator();
    oscA.type = 'sine';
    oscB.type = 'sine';
    const binGain = ctx.createGain();
    binGain.gain.value = 0.18;
    oscA.connect(binGain);
    oscB.connect(binGain);
    // Keep L/R separated for genuine binaural offset
    oscA.disconnect();
    oscB.disconnect();
    const gL = ctx.createGain(); gL.gain.value = 0.15;
    const gR = ctx.createGain(); gR.gain.value = 0.15;
    oscA.connect(gL); gL.connect(panL);
    oscB.connect(gR); gR.connect(panR);

    // Harmonic monolith drone
    filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 380;
    filter.Q.value = 2.2;

    droneGain = ctx.createGain();
    droneGain.gain.value = 0.22;
    filter.connect(droneGain);
    droneGain.connect(master);

    oscSub = ctx.createOscillator();
    oscSub.type = 'triangle';
    oscSub.frequency.value = 110;
    oscSub.connect(filter);

    oscFifth = ctx.createOscillator();
    oscFifth.type = 'sawtooth';
    oscFifth.frequency.value = 165;
    const fifthGain = ctx.createGain();
    fifthGain.gain.value = 0.18;
    oscFifth.connect(fifthGain);
    fifthGain.connect(filter);

    // Slow breathing LFO modulating filter cutoff
    lfo = ctx.createOscillator();
    lfo.type = 'sine';
    lfo.frequency.value = 0.1;
    lfoGain = ctx.createGain();
    lfoGain.gain.value = 90;
    lfo.connect(lfoGain);
    lfoGain.connect(filter.frequency);

    // Filtered pink noise bed (steam / road wind)
    noiseSrc = ctx.createBufferSource();
    noiseSrc.buffer = createPinkNoiseBuffer(ctx);
    noiseSrc.loop = true;
    const nFilt = ctx.createBiquadFilter();
    nFilt.type = 'lowpass';
    nFilt.frequency.value = 650;
    noiseGain = ctx.createGain();
    noiseGain.gain.value = 0.25;
    noiseSrc.connect(nFilt);
    nFilt.connect(noiseGain);
    noiseGain.connect(master);

    oscA.start();
    oscB.start();
    oscSub.start();
    oscFifth.start();
    lfo.start();
    noiseSrc.start();
  }

  function triggerChime(freq) {
    if (!ctx || !running || !master) return;
    const now = ctx.currentTime;
    const partials = [1, 2.756, 5.404];
    partials.forEach((mult, idx) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = 'sine';
      o.frequency.value = freq * mult;
      const peak = (0.14 / (idx + 1));
      g.gain.setValueAtTime(0.0001, now);
      g.gain.exponentialRampToValueAtTime(peak, now + 0.04);
      g.gain.exponentialRampToValueAtTime(0.0001, now + 4.8 / (idx + 1));
      o.connect(g);
      g.connect(master);
      o.start(now);
      o.stop(now + 5.2);
    });
  }

  function applyMode() {
    if (!ctx || !running) return;
    const now = ctx.currentTime;
    if (chimeTimer) { clearInterval(chimeTimer); chimeTimer = null; }
    if (mode === 'sauna') {
      // 136.1 Hz "Om" root with 6 Hz theta binaural beat
      oscA.frequency.setTargetAtTime(136.1, now, 0.35);
      oscB.frequency.setTargetAtTime(142.1, now, 0.35);
      oscSub.frequency.setTargetAtTime(68.05, now, 0.4);
      oscFifth.frequency.setTargetAtTime(102.1, now, 0.4);
      filter.frequency.setTargetAtTime(240, now, 0.5);
      noiseGain.gain.setTargetAtTime(0.42, now, 0.4);
      droneGain.gain.setTargetAtTime(0.18, now, 0.4);
      lfo.frequency.setTargetAtTime(0.08, now, 0.3);
      triggerChime(272.2);
      chimeTimer = setInterval(() => triggerChime(272.2), 30000);
    } else if (mode === 'focus') {
      // 180 Hz carrier with 14 Hz beta focus beat
      oscA.frequency.setTargetAtTime(180, now, 0.3);
      oscB.frequency.setTargetAtTime(194, now, 0.3);
      oscSub.frequency.setTargetAtTime(90, now, 0.3);
      oscFifth.frequency.setTargetAtTime(135, now, 0.3);
      filter.frequency.setTargetAtTime(340, now, 0.4);
      noiseGain.gain.setTargetAtTime(0.28, now, 0.4);
      droneGain.gain.setTargetAtTime(0.16, now, 0.4);
      lfo.frequency.setTargetAtTime(0.16, now, 0.3);
    } else {
      noiseGain.gain.setTargetAtTime(0.12, now, 0.3);
      droneGain.gain.setTargetAtTime(0.24, now, 0.3);
      lfo.frequency.setTargetAtTime(0.12, now, 0.3);
    }
  }

  return {
    start() {
      if (!ctx || !master) buildGraph();
      if (ctx.state === 'suspended') ctx.resume();
      running = true;
      master.gain.setTargetAtTime(volume * 0.65, ctx.currentTime, 0.18);
      applyMode();
      return true;
    },
    stop() {
      if (!ctx || !master) return false;
      running = false;
      if (chimeTimer) { clearInterval(chimeTimer); chimeTimer = null; }
      master.gain.setTargetAtTime(0.0001, ctx.currentTime, 0.18);
      return false;
    },
    toggle() {
      return running ? this.stop() : this.start();
    },
    isRunning() { return running; },
    setMode(m) {
      mode = m;
      applyMode();
    },
    setGain(frac) {
      volume = Math.max(0, Math.min(1, frac));
      if (running && ctx && master) {
        master.gain.setTargetAtTime(volume * 0.65, ctx.currentTime, 0.08);
      }
    },
    updateTelemetry(watts, cp, wbFrac) {
      if (!running || mode !== 'telemetry' || !ctx) return;
      const now = ctx.currentTime;
      const ratio = Math.max(0.2, Math.min(1.9, (watts || 0) / Math.max(80, cp || 250)));
      // Map effort to alien pentatonic-leaning continuous frequency
      const baseHz = 72 + Math.pow(ratio, 1.35) * 145;
      const tension = 1.0 - Math.max(0, Math.min(1, wbFrac == null ? 1 : wbFrac));
      const fifthRatio = 1.498 + tension * 0.085; // shifts slightly dissonant as W' empties
      oscSub.frequency.setTargetAtTime(baseHz, now, 0.08);
      oscFifth.frequency.setTargetAtTime(baseHz * fifthRatio, now, 0.08);
      oscA.frequency.setTargetAtTime(baseHz * 2.0, now, 0.08);
      oscB.frequency.setTargetAtTime(baseHz * 2.0 + 3.0 + tension * 8.0, now, 0.08);
      filter.frequency.setTargetAtTime(220 + ratio * 780 + tension * 600, now, 0.08);
      noiseGain.gain.setTargetAtTime(0.05 + ratio * 0.14, now, 0.1);
    },
    chime(freq = 272.2) { triggerChime(freq); },
  };
})();
