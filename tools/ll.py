#!/usr/bin/env python3
"""Maintenance tool for this site. Everything private is encrypted with the site password.

  python3 tools/ll.py notes        PASSWORD            # print the maintainer notes
  python3 tools/ll.py notes-save   PASSWORD notes.md   # re-encrypt edited notes
  python3 tools/ll.py export  PASSWORD out.json [PASSWORD2]   # decrypt built-in passages to a local file (don't commit it)
  python3 tools/ll.py build   PASSWORD in.json  [PASSWORD2]   # re-encrypt passages + regenerate the voice from in.json

  python3 tools/ll.py plan       PASSWORD plan.json   # decrypt the recording plan to a local file (don't commit it)
  python3 tools/ll.py plan-save  PASSWORD plan.json   # re-encrypt it
  python3 tools/ll.py record     PASSWORD passage-id [section numbers]   # re-record just those sections
  python3 tools/ll.py pauses     PASSWORD passage-id   # list the pauses inside each phrase

Passages with "folder": "f2" or "f3" are locked with PASSWORD2 (stored as SEALED2 /
voice2.bin); everything else uses PASSWORD (SEALED / voice.bin).

Needs: pip install cryptography kokoro-onnx onnx soundfile numpy ; ffmpeg on PATH.
"""
import sys, os, re, json, base64, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
INDEX = os.path.join(ROOT, 'index.html')
VOICE = os.path.join(ROOT, 'voice.bin')
NOTES = os.path.join(ROOT, 'docs', 'notes.enc')
PLAN = os.path.join(ROOT, 'docs', 'plan.enc')
CACHE = os.path.expanduser('~/.ll-cache')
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

def make_voice(pieces, tmp, reuse=None, plan=None):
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
    plan = plan or {'lines': {}, 'fixes': []}
    rec = None
    reuse = dict(reuse)
    for pc in pieces:      # new phrases in ordinary passages are recorded in whole sentences
        if pc.get('kind') or not pc.get('text'): continue
        import voice
        secs = section_texts(pc['text'])
        marked = {voice.plain(l): l for l in plan['lines'].get(pc['id'], [])}
        for sec in secs:
            if all(nk(p) in reuse for p in voice.parts(sec)): continue
            rec = rec or voice.Recorder(CACHE, plan['fixes'])
            for part, audio in rec.record(marked.get(sec, sec)).items():
                if nk(part) not in reuse: reuse[nk(part)] = voice.mp3(audio); print('  new voice clip:', part[:50], flush=True)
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
        write_voice(VOICE, key, make_voice(low, work, old_clips(VOICE, key), load_plan(pw)))
        if high:
            sealed2, key2 = seal(high, pw2, old2)
            s = re.sub(r"const SEALED2 = (null|\{.*?\});", lambda m: 'const SEALED2 = %s;' % sealed2, s, count=1)
            write_voice(VOICE2, key2, make_voice(high, work, old_clips(VOICE2, key2), load_plan(pw)))
    open(INDEX, 'w').write(s)
    print(f'built {len(low)} + {len(high)} locked passage(s). Commit index.html, voice.bin' + (' and voice2.bin.' if high else '.'))

def unlock_file(pw, path):
    raw = open(path, 'rb').read()
    return aes()(kdf(pw, raw[:16])).decrypt(raw[16:28], raw[28:], None).decode()

def notes(pw): print(unlock_file(pw, NOTES))

def load_plan(pw): return json.loads(unlock_file(pw, PLAN)) if os.path.exists(PLAN) else {'lines': {}, 'fixes': [], 'keep': []}

def pauses(pw, pid):
    """List the pauses (seconds) inside each phrase of a passage: anything much over 0.25 will sound halting."""
    import numpy as np, voice
    _, j = sealed_get()
    pc = next(p for p in unseal(j, pw) if p['id'] == pid)
    clips = old_clips(VOICE, kdf(pw, base64.b64decode(j['s'])))
    for n, sec in enumerate(section_texts(pc['text']), 1):
        for part in voice.parts(sec):
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-f', 'f32le', '-ac', '1', '-ar', '24000', '-'],
                                 input=base64.b64decode(clips[nk(part)]), capture_output=True).stdout
            a = np.frombuffer(raw, np.float32)
            loud = np.where(np.abs(a) > .012)[0]
            gaps = [round(float(g) / 24000, 2) for g in np.diff(loud) if g > .15 * 24000]
            if gaps: print(n, part[:60], gaps)

def record(pw, pid, nums=()):
    """Re-record sections of one passage in whole sentences. Every other clip is left as it is."""
    import voice
    plan = load_plan(pw)
    _, j = sealed_get()
    pc = next(p for p in unseal(j, pw) if p['id'] == pid)
    if pc.get('kind') == 'script': sys.exit('Not for passages with several voices.')
    secs = section_texts(pc['text'], lines=pc.get('kind') == 'ode')
    lines = plan['lines'].get(pid, secs)
    if [voice.plain(l) for l in lines] != secs: sys.exit('The plan wording no longer matches the passage: update the plan first.')
    key = kdf(pw, base64.b64decode(j['s']))
    clips = old_clips(VOICE, key)
    if not clips: sys.exit('Could not read the existing clips.')
    rec, done = voice.Recorder(CACHE, plan['fixes']), set()
    for i, line in enumerate(lines, 1):
        wanted = not nums or i in nums
        fresh = rec.record(line) if wanted else dict.fromkeys(voice.parts(voice.plain(line)))
        for part, audio in fresh.items():      # a phrase used twice keeps its first recording
            k = nk(part)
            if k in done or k in plan['keep']: continue
            done.add(k)
            if wanted: clips[k] = voice.mp3(audio)
    write_voice(VOICE, key, clips)
    print('recorded. Commit voice.bin.')

def notes_save(pw, md, dest=None):
    dest = dest or NOTES
    salt, iv = os.urandom(16), os.urandom(12)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    open(dest, 'wb').write(salt + iv + aes()(kdf(pw, salt)).encrypt(iv, open(md, 'rb').read(), None))
    print('saved', dest)

if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: print(__doc__); sys.exit()
    {'notes': lambda: notes(a[1]), 'notes-save': lambda: notes_save(a[1], a[2]),
     'plan': lambda: json.dump(load_plan(a[1]), open(a[2], 'w'), indent=1, ensure_ascii=False),
     'plan-save': lambda: notes_save(a[1], a[2], PLAN),
     'pauses': lambda: pauses(a[1], a[2]),
     'record': lambda: record(a[1], a[2], [int(x) for x in a[3:]]),
     'export': lambda: export(a[1], a[2], a[3] if len(a) > 3 else None),
     'build': lambda: build(a[1], a[2], a[3] if len(a) > 3 else None)}[a[0]]()
