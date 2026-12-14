"""Sing words to a melody with the natural voice (used by ll.py for passages that have a "tune").

A tune is {"bpm": n, "melody": [[beats, midi], ...] one note per syllable of a verse,
"notes": [[start_beat, end_beat, midi], ...] the full harmony for a soft organ}.
Each word is spoken on its own, split into syllables, then re-pitched and stretched to its
note with the WORLD vocoder; long notes get a little vibrato. Needs pyworld."""
import re, numpy as np

FP = 5.0  # analysis frame, ms

def syllables(word, fixes):
    w = re.sub(r"[^a-z']", '', word.lower())
    if w in fixes: return fixes[w]
    n = len(re.findall(r'[aeiouy]+', w)) or 1
    if n > 1 and w.endswith('e') and not w.endswith(('ee', 'le')): n -= 1
    return n

def _split(word, n):
    g = re.findall(r'[aeiouy]+[^aeiouy]*', word.lower())
    if len(g) != n: return np.linspace(0, 1, n + 1)
    w = np.array([max(1, len(x)) for x in g], float)
    return np.cumsum(np.r_[0, w]) / w.sum()

def sing_verse(K, lines, tune, fixes, voice='bm_george', transpose=-12):
    import pyworld as pw
    spb = 60.0 / tune['bpm']; mel = tune['melody']; sr = 24000
    words = [w for ln in lines for w in re.findall(r"[A-Za-z']+", ln)]
    counts = [syllables(w, fixes) for w in words]
    if sum(counts) != len(mel):
        raise SystemExit(f'Syllables ({sum(counts)}) don\'t match the tune ({len(mel)}) in: {" / ".join(lines)}'
                         f'\n  counts: {list(zip(words, counts))}  — add a fix to "syllables"')
    pieces, spans, pos = [], [], 0.0
    for w, n in zip(words, counts):
        a, sr = K.create(w, voice=voice, speed=0.85, lang='en-gb'); a = a.astype(np.float64)
        i = np.where(np.abs(a) > 0.012)[0]
        if len(i): a = a[max(0, i[0] - int(0.01 * sr)): i[-1] + int(0.03 * sr)]
        c = _split(w, n); L = len(a) / sr
        spans += [(pos + L * c[k], pos + L * c[k + 1]) for k in range(n)]
        pieces.append(a); pos += L
    audio = np.concatenate(pieces)
    f0, t = pw.harvest(audio, sr, frame_period=FP, f0_floor=60, f0_ceil=400)
    sp = pw.cheaptrick(audio, f0, t, sr); ap = pw.d4c(audio, f0, t, sr)
    F, S, A, prev, nf = [], [], [], None, len(f0)
    for (s, e), (beats, midi) in zip(spans, mel):
        a = int(s * 1000 / FP); b = min(nf, max(a + 2, int(e * 1000 / FP)))
        src = np.arange(a, b); tgt = max(2, int(beats * spb * 1000 / FP))
        keep = min(len(src) // 3, int(80 / FP))
        rest = src[keep:] if len(src) > keep else src[-1:]
        idx = np.r_[src[:keep], rest[np.minimum((np.linspace(0, 1, tgt - keep, endpoint=False) * len(rest)).astype(int), len(rest) - 1)]] if tgt > keep else src[:tgt]
        hz = 440 * 2 ** ((midi + transpose - 69) / 12)
        tt = np.arange(len(idx)) * FP / 1000
        ff = hz * 2 ** ((0.25 * np.sin(2 * np.pi * 5.2 * tt) * np.clip((tt - 0.35) / 0.3, 0, 1)) / 12)
        if prev: g = min(len(ff), int(40 / FP)); ff[:g] = np.geomspace(prev, hz, g)
        voiced = f0[idx] > 0; voiced[keep:] = True
        F.append(np.where(voiced, ff, 0)); S.append(sp[idx]); A.append(ap[idx]); prev = hz
    y = pw.synthesize(np.concatenate(F), np.ascontiguousarray(np.concatenate(S)), np.ascontiguousarray(np.concatenate(A)), sr, FP)
    # soft organ from the full harmony
    total = len(y) / sr; o = np.zeros(len(y) + sr)
    for s0, e0, n in tune['notes']:
        t0 = s0 * spb; d = (e0 - s0) * spb; N = int(d * sr); tt = np.arange(N) / sr; f = 440 * 2 ** ((n - 69) / 12)
        tone = sum(am * np.sin(2 * np.pi * f * h * tt) for h, am in ((1, 1), (2, .5), (3, .25), (4, .12)))
        env = np.clip(np.minimum(tt / 0.04, (d - tt) / 0.08), 0, 1); i0 = int(t0 * sr)
        if i0 < len(o): o[i0:i0 + N] += (tone * env * 0.035)[:len(o) - i0]
    mix = y / max(1e-9, np.max(np.abs(y))) * 0.8 + o[:len(y)]
    return (mix / max(1, np.max(np.abs(mix)) / 0.95)).astype(np.float32), sr
