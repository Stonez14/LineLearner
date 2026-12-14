#!/usr/bin/env python3
"""Maintenance tool for this site. Everything private is encrypted with the site password.

  python3 tools/ll.py notes        PASSWORD            # print the maintainer notes
  python3 tools/ll.py notes-save   PASSWORD notes.md   # re-encrypt edited notes
  python3 tools/ll.py export  PASSWORD out.json [PASSWORD2]   # decrypt built-in passages to a local file (don't commit it)
  python3 tools/ll.py build   PASSWORD in.json  [PASSWORD2]   # re-encrypt passages + regenerate the voice from in.json

Passages with "folder": "f2" or "f3" are locked with PASSWORD2 (stored as SEALED2 /
voice2.bin); everything else uses PASSWORD (SEALED / voice.bin).

Needs: pip install cryptography kokoro-onnx soundfile numpy ; ffmpeg on PATH.
"""
import sys, os, re, json, base64, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
INDEX = os.path.join(ROOT, 'index.html')
VOICE = os.path.join(ROOT, 'voice.bin')
NOTES = os.path.join(ROOT, 'docs', 'notes.enc')
ITER = 600000

def norm_pw(p): return re.sub(r'\s+', ' ', p.strip().lower())

def kdf(pw, salt):
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    from cryptography.hazmat.primitives import hashes
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(norm_pw(pw).encode())

def aes():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    return AESGCM

HIGH = ('f2', 'f3')
VOICE2 = os.path.join(ROOT, 'voice2.bin')

def sealed_get(name='SEALED'):
    s = open(INDEX).read()
    m = re.search(r"const %s = (null|\{.*?\});" % name, s)
    return s, (json.loads(m.group(1)) if m and m.group(1) != 'null' else None)

def unseal(j, pw):
    d = lambda x: base64.b64decode(x)
    return json.loads(aes()(kdf(pw, d(j['s']))).decrypt(d(j['i']), d(j['c']), None))

def export(pw, out, pw2=None):
    _, j = sealed_get()
    pieces = unseal(j, pw)
    _, j2 = sealed_get('SEALED2')
    if j2 and pw2: pieces += unseal(j2, pw2)
    elif j2: print('note: folder 2/3 passages not exported (no second password given)')
    json.dump(pieces, open(out, 'w'), indent=1, ensure_ascii=False)
    print(f'wrote {len(pieces)} passage(s) to {out}')

PARTS = re.compile(r'[^,;:.!?\n]+[,;:.!?]*')   # must match partsOf() in index.html
def nk(t): return re.sub(r'\s+', ' ', t.strip().lower())

def section_texts(text, lines=False):
    out = []
    for b in re.split(r'\n\s*\n', text.strip()):
        b = b.strip()
        if not b: continue
        m = re.match(r'^##\s*(.+)\n([\s\S]*)$', b)
        t = m.group(2) if m else b
        out.append(re.sub(r'\s*\n\s*', '\n', re.sub(r'[ \t]+', ' ', t)).strip() if lines else re.sub(r'\s+', ' ', t).strip())
    return out

# Things the app says itself in "Recite after me" (must match the page's raAsk/raSay text).
PROMPTS = [(t, 'bm_george') for t in ('Do you want to repeat that section?', 'Move on to the next section, or stop?',
                                      'That’s the end of the passage.', 'Do you want to go through it again?')]

VOICES = ['bm_george', 'bm_lewis', 'bm_daniel', 'bm_fable']

def spoken(pc):
    """(text, voice) for everything read aloud. Script passages (kind "script", roles {code: name})
    give each part its own voice and skip stage directions; must match scriptLines() in index.html."""
    if pc.get('kind') == 'script' and pc.get('roles'):
        keys = sorted(pc['roles'], key=len, reverse=True)
        rx = re.compile(r'^(' + '|'.join(map(re.escape, keys)) + r')\b([^:]*):\s*(.+)$')
        order = list(pc['roles'])
        out = []
        for line in pc['text'].split('\n'):
            m = rx.match(line.strip())
            if m: out.append((m.group(3).strip(), VOICES[order.index(m.group(1)) % len(VOICES)]))
        return out
    return [(t, 'bm_george') for t in section_texts(pc.get('text', ''), lines=pc.get('kind') == 'ode')]

def old_clips(path, key):
    """The clips already published, so unchanged phrases aren't recorded again."""
    try:
        raw = open(path, 'rb').read()
        return json.loads(aes()(key).decrypt(raw[:12], raw[12:], None))
    except Exception:
        return {}

def make_voice(pieces, tmp, reuse=None):
    import numpy as np, soundfile as sf
    reuse = reuse or {}
    k = None
    def model():
        from kokoro_onnx import Kokoro
        mdl = os.path.join(tmp, 'kokoro-v1.0.onnx'); vb = os.path.join(tmp, 'voices-v1.0.bin')
        base = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/'
        for f, p in ((mdl, 'kokoro-v1.0.onnx'), (vb, 'voices-v1.0.bin')):
            if not os.path.exists(f): subprocess.run(['curl', '-sfL', '-o', f, base + p], check=True)
        return Kokoro(mdl, vb)
    clips = {}; made = 0
    for pc in pieces + [{'kind': 'prompts'}]:
        for sec, voice in (PROMPTS if pc.get('kind') == 'prompts' else spoken(pc)):
            for part in PARTS.findall(sec):
                part = part.strip()
                if not part or nk(part) in clips: continue
                if nk(part) in reuse:                     # already recorded: keep it
                    clips[nk(part)] = reuse[nk(part)]; continue
                k = k or model()
                say = re.sub(r'_+', ' ', part).strip()   # a blank for a name is just skipped
                audio, sr = k.create(say or part, voice=voice, speed=0.9, lang='en-gb')
                idx = np.where(np.abs(audio) > 0.01)[0]
                if len(idx): audio = audio[max(0, idx[0] - int(0.03 * sr)): idx[-1] + int(0.08 * sr)]
                wav = os.path.join(tmp, f'{len(clips)}.wav'); mp3 = wav[:-4] + '.mp3'
                sf.write(wav, audio, sr)
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-ac', '1', '-b:a', '64k', mp3], check=True)
                clips[nk(part)] = base64.b64encode(open(mp3, 'rb').read()).decode()
                made += 1
                print(f'  new voice clip {made}: {part[:50]}', flush=True)
    # Odes: each verse is also sung to its tune (key "sung:<verse>"), reused when unchanged.
    for pc in pieces:
        if pc.get('kind') != 'ode' or not pc.get('tune'): continue
        for verse in section_texts(pc['text'], lines=True):
            key = 'sung:' + nk(verse)
            if key in clips: continue
            if key in reuse: clips[key] = reuse[key]; continue
            from sing import sing_verse
            k = k or model()
            y, sr = sing_verse(k, verse.split('\n'), pc['tune'], pc.get('syllables', {}))
            wav = os.path.join(tmp, 'sung.wav'); mp3 = wav[:-4] + '.mp3'
            sf.write(wav, y, sr)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-ac', '1', '-b:a', '80k', mp3], check=True)
            clips[key] = base64.b64encode(open(mp3, 'rb').read()).decode(); made += 1
            print(f'  sung verse: {verse.splitlines()[0][:40]}', flush=True)
    print(f'  {len(clips)} clips ({made} newly recorded, {len(clips) - made} reused)')
    return clips

def seal(pieces, pw, old):
    # Keep the same salt when the password hasn't changed, so phones that are
    # already unlocked keep working and just pick up the new passages.
    salt = None
    if old:
        try: unseal(old, pw); salt = base64.b64decode(old['s'])
        except Exception: print('password changed: phones will need to unlock again')
    salt = salt or os.urandom(16)
    iv, key = os.urandom(12), kdf(pw, salt)
    b = lambda x: base64.b64encode(x).decode()
    return json.dumps({'s': b(salt), 'i': b(iv), 'c': b(aes()(key).encrypt(iv, json.dumps(pieces).encode(), None))}), key

def write_voice(path, key, clips):
    viv = os.urandom(12)
    open(path, 'wb').write(viv + aes()(key).encrypt(viv, json.dumps(clips).encode(), None))

def build(pw, src, pw2=None):
    pieces = json.load(open(src))
    low = [p for p in pieces if p.get('folder') not in HIGH]
    high = [p for p in pieces if p.get('folder') in HIGH]
    if high and not pw2: sys.exit('Folder 2/3 passages need the second password as the last argument.')
    s, old = sealed_get()
    _, old2 = sealed_get('SEALED2')
    cache = os.path.expanduser('~/.ll-cache')
    with tempfile.TemporaryDirectory() as tmp:
        work = cache if os.path.isdir(cache) else tmp
        sealed, key = seal(low, pw, old)
        s = re.sub(r"const SEALED = \{.*?\};", lambda m: 'const SEALED = %s;' % sealed, s, count=1)
        write_voice(VOICE, key, make_voice(low, work, old_clips(VOICE, key)))
        if high:
            sealed2, key2 = seal(high, pw2, old2)
            s = re.sub(r"const SEALED2 = (null|\{.*?\});", lambda m: 'const SEALED2 = %s;' % sealed2, s, count=1)
            write_voice(VOICE2, key2, make_voice(high, work, old_clips(VOICE2, key2)))
    open(INDEX, 'w').write(s)
    print(f'built {len(low)} + {len(high)} locked passage(s). Commit index.html, voice.bin' + (' and voice2.bin.' if high else '.'))

def notes(pw):
    raw = open(NOTES, 'rb').read()
    print(aes()(kdf(pw, raw[:16])).decrypt(raw[16:28], raw[28:], None).decode())

def notes_save(pw, md):
    salt, iv = os.urandom(16), os.urandom(12)
    os.makedirs(os.path.dirname(NOTES), exist_ok=True)
    open(NOTES, 'wb').write(salt + iv + aes()(kdf(pw, salt)).encrypt(iv, open(md, 'rb').read(), None))
    print('saved', NOTES)

if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit()
    {'notes': lambda: notes(a[1]), 'notes-save': lambda: notes_save(a[1], a[2]),
     'export': lambda: export(a[1], a[2], a[3] if len(a) > 3 else None),
     'build': lambda: build(a[1], a[2], a[3] if len(a) > 3 else None)}[a[0]]()
