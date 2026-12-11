export type SoundEffect = 'place' | 'move' | 'capture' | 'win' | 'draw';

const SOUND_STORAGE_KEY = 'baghchal-sound';

let audioCtx: AudioContext | null = null;

function getAudioContext(): AudioContext | null {
  try {
    if (audioCtx) return audioCtx;
    const win = window as Window & { webkitAudioContext?: typeof AudioContext };
    const Ctor = window.AudioContext ?? win.webkitAudioContext;
    if (!Ctor) return null;
    audioCtx = new Ctor();
    return audioCtx;
  } catch {
    return null;
  }
}

function scheduleTone(
  ctx: AudioContext,
  options: {
    startOffset: number;
    duration: number;
    startFreq: number;
    endFreq: number;
    peakGain: number;
    type?: OscillatorType;
  },
): void {
  const start = ctx.currentTime + options.startOffset;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = options.type ?? 'triangle';
  osc.frequency.setValueAtTime(options.startFreq, start);
  osc.frequency.exponentialRampToValueAtTime(Math.max(20, options.endFreq), start + options.duration);

  gain.gain.setValueAtTime(0.0001, start);
  gain.gain.linearRampToValueAtTime(options.peakGain, start + 0.008);
  gain.gain.exponentialRampToValueAtTime(0.0001, start + options.duration);

  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(start);
  osc.stop(start + options.duration + 0.01);
}

/** Synthesize a subtle acoustic wooden board sound via Web Audio; safe no-op when unavailable. */
export function playSound(effect: SoundEffect): void {
  try {
    const ctx = getAudioContext();
    if (!ctx) return;
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }
    switch (effect) {
      case 'place':
        scheduleTone(ctx, { startOffset: 0, duration: 0.055, startFreq: 260, endFreq: 150, peakGain: 0.12 });
        break;
      case 'move':
        scheduleTone(ctx, { startOffset: 0, duration: 0.065, startFreq: 320, endFreq: 200, peakGain: 0.1 });
        break;
      case 'capture':
        scheduleTone(ctx, { startOffset: 0, duration: 0.05, startFreq: 220, endFreq: 110, peakGain: 0.12 });
        scheduleTone(ctx, { startOffset: 0.04, duration: 0.08, startFreq: 180, endFreq: 85, peakGain: 0.16 });
        break;
      case 'win':
        scheduleTone(ctx, {
          startOffset: 0,
          duration: 0.12,
          startFreq: 392,
          endFreq: 392,
          peakGain: 0.1,
          type: 'sine',
        });
        scheduleTone(ctx, {
          startOffset: 0.11,
          duration: 0.16,
          startFreq: 587,
          endFreq: 587,
          peakGain: 0.1,
          type: 'sine',
        });
        break;
      case 'draw':
        scheduleTone(ctx, {
          startOffset: 0,
          duration: 0.1,
          startFreq: 330,
          endFreq: 330,
          peakGain: 0.08,
          type: 'sine',
        });
        scheduleTone(ctx, {
          startOffset: 0.1,
          duration: 0.12,
          startFreq: 330,
          endFreq: 311,
          peakGain: 0.08,
          type: 'sine',
        });
        break;
    }
  } catch {
    // Ignore audio errors in environments without Web Audio support.
  }
}

export function loadSoundEnabled(): boolean {
  try {
    const raw = window.localStorage.getItem(SOUND_STORAGE_KEY);
    return raw === null ? true : raw !== 'false';
  } catch {
    return true;
  }
}

export function saveSoundEnabled(enabled: boolean): void {
  try {
    window.localStorage.setItem(SOUND_STORAGE_KEY, String(enabled));
  } catch {
    // Ignore storage errors (e.g., private browsing).
  }
}
