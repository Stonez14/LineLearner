"""Records phrases in whole sentences so they run on naturally, then cuts them up.

Phrases recorded one at a time pick up stray pauses. Here neighbouring phrases are spoken
together, the model's own timings show where each word falls, and stray pauses are trimmed.
A "|" in the plan marks a place to breathe. The plan is private: see ll.py plan / plan-save.
"""
import os, re, subprocess
import numpy as np

SR = 24000
BREAK, STRAY, LEAD, TAIL, LIMIT = .23, .10, .025, .05, 300
BASE = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
PARTS = re.compile(r'[^,;:.!?\n]+[,;:.!?]*')
DUR = '/encoder/Clip_output_0'

def parts(t): return [x.strip() for x in PARTS.findall(t) if x.strip()]
def plain(t): return t.replace(' | ', ' ')

class Recorder:
    def __init__(self, folder, fixes=(), voice='bm_george', speed=.9):
        import onnx, onnxruntime as ort
        from kokoro_onnx.tokenizer import Tokenizer
        os.makedirs(folder, exist_ok=True)
        f = {n: os.path.join(folder, n) for n in ('kokoro-v1.0.onnx', 'voices-v1.0.bin', 'kokoro-dur.onnx')}
        for n in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
            if not os.path.exists(f[n]): subprocess.run(['curl', '-sfL', '-o', f[n], BASE + n], check=True)
        if not os.path.exists(f['kokoro-dur.onnx']):      # same model, also reporting its timings
            m = onnx.load(f['kokoro-v1.0.onnx'])
            m.graph.output.append(onnx.helper.make_tensor_value_info(DUR, onnx.TensorProto.FLOAT, None))
            onnx.save(m, f['kokoro-dur.onnx'])
        self.s = ort.InferenceSession(f['kokoro-dur.onnx'], providers=['CPUExecutionProvider'])
        self.style = np.load(f['voices-v1.0.bin'])[voice]
        self.t, self.fixes, self.speed = Tokenizer(), fixes, speed

    def phon(self, t):
        p = self.t.phonemize(re.sub(r'_+', '', t).replace(' ,', ','), 'en-gb')
        for a, b in self.fixes: p = p.replace(a, b)
        return ''.join(c for c in p.strip() if c in self.t.vocab)

    def run(self, ph):
        tok = self.t.tokenize(ph)
        a, d = self.s.run(None, {'tokens': [[0, *tok, 0]], 'speed': np.array([self.speed], np.float32),
                                 'style': self.style[len(tok)].reshape(1, -1).astype(np.float32)})
        a, d = np.asarray(a).ravel(), np.asarray(d).ravel()
        return a, np.concatenate([[0], np.cumsum(d * len(a) / d.sum())])[1:]

    def groups(self, line):
        out = [[]]
        for p in parts(line):
            if out[-1] and (out[-1][-1][-1] in '.!?' or
                            len(self.phon(' '.join(out[-1] + [p]).replace(' |', ','))) > LIMIT): out.append([])
            out[-1].append(p)
        return out

    def record(self, line):
        """{phrase: audio} for one section of plan text"""
        res = {}
        for g in self.groups(line): 
            for p, a in zip(g, self._group(g)): res.setdefault(plain(p), a)
        return res

    def _group(self, ps):
        segs = [(i, x.strip() + ('' if j == n else ',')) for i, p in enumerate(ps)
                for n in [p.count('|')] for j, x in enumerate(p.split('|'))]
        phs = [self.phon(x) for _, x in segs]
        a, st = self.run(' '.join(phs))
        pos, begin, out = 0, 0, [[] for _ in ps]
        lead, tail = int(LEAD * SR), int(.03 * SR)
        for s, ((i, _), p) in enumerate(zip(segs, phs)):
            c0, c = pos, pos + len(p); pos = c + 1
            if s < len(phs) - 1: q = quiet(a, st[c - 1] - .1 * SR, st[c + 1] + .12 * SR, True)
            else: q = (np.where(np.abs(a) > .01)[0][-1], len(a))
            stray = []
            for k in range(c0, c):
                if p[k - c0] != ' ': continue
                r = quiet(a, st[k] - .1 * SR, st[k + 1] + .1 * SR)
                r = (max(r[0], begin), min(r[1], q[0]))
                if r[1] - r[0] > (STRAY + .06) * SR and (not stray or r[0] >= stray[-1][1]): stray.append(r)
            half = (q[1] - q[0]) // 2
            x, bits = begin, []
            for r in stray:
                bits.append(a[x:r[0] + int(STRAY * SR / 2)]); x = r[1] - int(STRAY * SR / 2)
            bits.append(a[x:q[0] + min(tail, half)])
            if out[i]: out[i].append(np.zeros(int(BREAK * SR) - lead - tail, np.float32))
            out[i].append(fade(np.concatenate(bits)))
            begin = max(q[0], q[1] - min(lead, half))
        return [np.concatenate(o + [np.zeros(int(TAIL * SR) - tail, np.float32)]) for o in out]

def quiet(a, lo, hi, strict=False, h=120):
    """the longest quiet stretch between two samples (or, if strict, at least the quietest point)"""
    lo, hi = max(0, int(lo)), int(hi)
    x = [np.abs(a[z:z + h]).max() < .012 for z in range(lo, min(hi, len(a)), h)]
    best, s = (0, 0), None
    for i, v in enumerate(x + [False]):
        if v and s is None: s = i
        if not v and s is not None:
            if i - s > best[1] - best[0]: best = (s, i)
            s = None
    if best == (0, 0) and strict:
        i = min(range(lo, hi - 240, 60), key=lambda z: np.abs(a[z:z + 240]).max()) + 120
        return i, i
    lo, hi = lo + best[0] * h, lo + best[1] * h
    if hi > lo:      # the window may only show part of a longer silence
        while lo >= h and np.abs(a[lo - h:lo]).max() < .012: lo -= h
        while hi + h <= len(a) and np.abs(a[hi:hi + h]).max() < .012: hi += h
    return lo, hi

def fade(x, n=72):
    x = x.copy(); r = np.linspace(0, 1, n, dtype=np.float32); x[:n] *= r; x[-n:] *= r[::-1]; return x

def mp3(audio):
    import base64
    r = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-', '-b:a', '64k',
                        '-f', 'mp3', '-'], input=audio.astype(np.float32).tobytes(), capture_output=True, check=True)
    return base64.b64encode(r.stdout).decode()
