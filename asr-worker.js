import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js';

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
env.backends.onnx.wasm.numThreads = 1;

const post = (m) => self.postMessage(m);
const files = {};

let asr = null;
async function load() {
  if (asr) return asr;
  post({ type: 'status', text: 'Getting the speech model (first time only)…' });
  asr = await pipeline('automatic-speech-recognition', 'onnx-community/whisper-base.en_timestamped', {
    dtype: 'q8',
    device: 'wasm',
    progress_callback: (p) => {
      if (p.status === 'progress' && p.total) {
        files[p.file] = [p.loaded, p.total];
        let got = 0, total = 0;
        for (const k in files) { got += files[k][0]; total += files[k][1]; }
        post({ type: 'dl', got, total });
      }
    }
  });
  return asr;
}

self.onmessage = async (e) => {
  try {
    const p = await load();
    if (e.data.type === 'load') { post({ type: 'loaded' }); return; }
    post({ type: 'status', text: 'Listening to your recording…', working: true });
    const opts = { chunk_length_s: 30, stride_length_s: 5 };
    if (e.data.words) opts.return_timestamps = 'word';
    let r;
    try { r = await p(e.data.audio, opts); }
    catch (err) { if (!e.data.words) throw err; delete opts.return_timestamps; r = await p(e.data.audio, opts); }
    const words = (r && r.chunks) ? r.chunks.map(c => ({ text: c.text, s: c.timestamp[0], e: c.timestamp[1] })) : null;
    post({ type: 'done', text: (r && r.text) || '', words });
  } catch (err) {
    asr = null;
    post({ type: 'error', text: String((err && err.message) || err) });
  }
};
