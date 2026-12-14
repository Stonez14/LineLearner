let worker = null, pending = null, queue = Promise.resolve();
const statusRef = { current: () => {} };

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL('./asr-worker.js', location.href), { type: 'module' });
    worker.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'dl') statusRef.current('Getting the speech model (first time only): ' + Math.round(m.got / 1048576) + ' of ' + Math.round(m.total / 1048576) + ' MB');
      else if (m.type === 'status') statusRef.current(m.text, m.working);
      else if ((m.type === 'done' || m.type === 'loaded') && pending) { pending.res(m); pending = null; }
      else if (m.type === 'error' && pending) { pending.rej(new Error(m.text)); pending = null; }
    };
    worker.onerror = (e) => { if (pending) { pending.rej(new Error(e.message || 'The speech model could not start')); pending = null; } };
  }
  return worker;
}

// One job at a time; each job can have its own status callback.
function job(msg, onStatus, transfer) {
  const run = () => new Promise((res, rej) => {
    statusRef.current = onStatus || (() => {});
    pending = { res, rej };
    getWorker().postMessage(msg, transfer || []);
  });
  const p = queue.then(run, run);
  queue = p.catch(() => {});
  return p;
}

function pad(pcm) {
  // pad with silence so the recogniser doesn't drop the first or last words
  const out = new Float32Array(pcm.length + 8000 + 24000);
  out.set(pcm, 8000);
  return out;
}

async function decode(file) {
  const ab = await file.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  let buf;
  try { buf = await ctx.decodeAudioData(ab); }
  catch (e) { throw new Error('Could not read the sound from that recording'); }
  finally { try { ctx.close(); } catch (e) {} }
  const len = Math.ceil(buf.duration * 16000);
  const off = new OfflineAudioContext(1, len, 16000);
  const src = off.createBufferSource();
  src.buffer = buf; src.connect(off.destination); src.start();
  const out = await off.startRendering();
  return pad(out.getChannelData(0));
}

export function preload(onStatus) { return job({ type: 'load' }, onStatus); }

export async function transcribe(file, onStatus) {
  onStatus('Reading your recording…');
  const audio = await decode(file);
  return job({ audio, words: true }, onStatus, [audio.buffer]);   // -> { text, words:[{text,s,e}] }
}

// pcm: Float32Array at 16 kHz
export function transcribePCM(pcm, onStatus) {
  const audio = pad(pcm);
  return job({ audio }, onStatus, [audio.buffer]).then(m => m.text || '');
}
