"""Stage C step 1.0: what each part of Multi-Sudut v2 (tex 'hair_multi_view') does to the hair silhouettes, at HEAD.
The option runs three parts on side / back photos:
  A  the fade read from the side photos (hairsculpt._detect_photo_skin_fade, extra_photos)
  B  "Pillar 3": hair pushed outward in 3D from the side photos (hairsculpt.sculpt_to_photo, extra_photos)
  C  the back hair lengthened or shortened from the back photo (fit.sculpt_back_hair_180)
Each is turned on alone by monkeypatching inside a child process: no app file changes. 'all' is the app itself with the
option on (no patch), 'ABC' the same through the patches (must match 'all': that checks the patching), 'off2' a repeat of
'off' (the noise). Kualitas tinggi (hair_rb=1) is run off and all, end to end (its donor may change, so the gate does not
use it).
Scores, as the app's own judge: front = rakit.judge_compare(...)[0] (seg_front), side/back = mean rakit.view_scores.
Gate (locked in ROADMAP_V1_2_PROGRESS.md, C0), on the Non-Rakit builds: stop unless some part raises side/back by >= 0.02
on at least 2 faces, with at least one of those gains not lowering the front by more than 0.01.

usage: .venv\\Scripts\\python.exe dev\\mv_ablation.py run <out root> <4-side sheet>...   (prep, generate, all variants)
       .venv\\Scripts\\python.exe dev\\mv_ablation.py report <out root>
Builds use player ID 99999 and stay under <out root> (keep it off the project drive: it needs some GB)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PID = '99999'
NONRAKIT = ('off', 'off2', 'A', 'B', 'C', 'ABC', 'all')
HQ = ('hq_off', 'hq_all')
GAIN, DROP = 0.02, 0.01


def sh(args, log):
    """Runs a child Python of this environment in the project folder; its output goes to log. -> exit code."""
    with open(log, 'w', encoding='utf-8') as f:
        return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                              env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}).returncode


def generate(sheet, face_root):
    """The 4-side sheet split by fit.py prep, then one full generate (Non-Rakit, option off) with the front photo and
    the other three as --extra. -> the generate folder, holding prehair_99999.pkl."""
    gen = face_root / 'gen'
    if (gen / f'prehair_{PID}.pkl').exists():
        return gen
    fotos = face_root / 'foto'
    assert sh([ROOT / 'fit.py', 'prep', fotos, sheet], face_root / 'prep.log') == 0, 'prep failed'
    rows = json.loads(next(x for x in (face_root / 'prep.log').read_text(encoding='utf-8').splitlines()
                           if x.startswith('PREP_JSON '))[10:])
    fronts = sorted((r for r in rows if r['kind'] == 'front'), key=lambda r: r['off_front'])
    assert fronts and len(rows) == 4, rows
    front, extra = fronts[0]['path'], [r['path'] for r in rows if r['path'] != fronts[0]['path']]
    (face_root / 'tex.json').write_text(json.dumps({'hair_gen': 2, 'hair_rb': 0, 'hair_multi_view': 0}))
    args = [ROOT / 'fit.py', 'auto', front, gen, PID, ROOT / 'library', 'auto', '--beard', 'auto',
            '--tex', face_root / 'tex.json']
    for e in extra:
        args += ['--extra', e]
    t = time.time()
    assert sh(args, face_root / 'gen.log') == 0, f'generate failed, see {face_root / "gen.log"}'
    print(f'  generated in {time.time() - t:.0f} s: front {Path(front).name}, kinds {[r["kind"] for r in rows]}', flush=True)
    return gen


def child(vdir, variant):
    """In a child process: patch, rebuild the hair of vdir's prehair state, score it. Prints one RESULT_JSON line."""
    import pickle
    sys.path.insert(0, str(ROOT))
    import fit
    import hairsculpt
    import portrait
    import rakit
    import texproj
    pieces = {'A': 'A', 'B': 'B', 'C': 'C', 'ABC': 'ABC'}.get(variant)
    if pieces is not None:
        sculpt, fade, back = hairsculpt.sculpt_to_photo, hairsculpt._detect_photo_skin_fade, fit.sculpt_back_hair_180
        stash = []

        def sculpt_p(*a, extra_photos=(), **kw):   # B sees the side photos only when on; A gets them through stash
            stash[:] = list(extra_photos or ())
            try:
                return sculpt(*a, extra_photos=extra_photos if 'B' in pieces else (), **kw)
            finally:
                stash.clear()

        def fade_p(*a, extra_photos=(), **kw):
            if stash:   # called from sculpt_to_photo; elsewhere (the picker) it is left as it is
                extra_photos = stash if 'A' in pieces else ()
            return fade(*a, extra_photos=extra_photos, **kw)
        hairsculpt.sculpt_to_photo, hairsculpt._detect_photo_skin_fade = sculpt_p, fade_p
        if 'C' not in pieces:
            fit.sculpt_back_hair_180 = lambda *a, **k: None
    with open(vdir / f'prehair_{PID}.pkl', 'rb') as f:   # our own file: written by this script's generate (fit.py)
        st = pickle.load(f)
    on = variant not in ('off', 'off2', 'hq_off')
    tex = {'hair_gen': 2, 'hair_rb': int(variant.startswith('hq')), 'hair_multi_view': int(on)}
    tex = {**st['tex_opts'], **tex}
    t = time.time()
    fit.finish_hair_best(st, 'auto', str(ROOT / 'library'), tex, None, str(vdir), PID)
    took = time.time() - t
    rgb = st.get('rgb_raw', st['rgb'])
    pf = rakit.judge_features(rgb, st['fit'].get('lm_photo'))
    views = list(st.get('side_photos') or []) + list(st.get('back_photos') or [])
    faces = {'active': vdir / PID}
    snap = vdir / f'_variants_{PID}' / 'nonrakit' / PID
    if variant.startswith('hq') and snap.exists():
        faces['nonrakit'] = snap
    out = {'variant': variant, 'seconds': round(took, 1), 'pick': (st.get('optb_pick') or {}).get('pid'),
           'n_side': len(st.get('side_photos') or []), 'n_back': len(st.get('back_photos') or [])}
    for tag, face in faces.items():
        parts = portrait.load_scene(str(face))
        rf = rakit.judge_features(portrait.as_photo(str(face), size=384, parts=parts))
        vs = rakit.view_scores(face, views, parts=parts) if views else []
        out[tag] = {'front': round(float(rakit.judge_compare(pf, rf)[0]), 4),
                    'views': [round(float(v), 4) for v in vs], 'side_back': round(float(sum(vs) / len(vs)), 4) if vs else None}
    print('RESULT_JSON ' + json.dumps(out), flush=True)


def run(out_root, sheets):
    out_root = Path(out_root)
    for sheet in map(Path, sheets):
        face_root = out_root / sheet.stem
        face_root.mkdir(parents=True, exist_ok=True)
        print(f'== {sheet.stem}', flush=True)
        gen = generate(sheet, face_root)
        for variant in NONRAKIT + HQ:
            vdir = face_root / variant
            res = face_root / f'{variant}.json'
            if res.exists():
                continue
            if vdir.exists():
                shutil.rmtree(vdir)
            shutil.copytree(gen, vdir)
            log = face_root / f'{variant}.log'
            code = sh([Path(__file__), 'child', vdir, variant], log)
            line = next((x for x in log.read_text(encoding='utf-8', errors='replace').splitlines()
                         if x.startswith('RESULT_JSON ')), None)
            if code or line is None:
                print(f'  {variant}: FAILED (exit {code}), see {log}', flush=True)
                continue
            res.write_text(line[12:], encoding='utf-8')
            r = json.loads(line[12:])
            print(f'  {variant:7s} {r["seconds"]:6.0f} s  pick {r["pick"]}  front {r["active"]["front"]:.4f}  '
                  f'side/back {r["active"]["side_back"]}', flush=True)
    report(out_root)


def report(out_root):
    out_root = Path(out_root)
    rows = {}
    for f in sorted(out_root.glob('*/*.json')):
        if f.stem in NONRAKIT + HQ:
            rows.setdefault(f.parent.name, {})[f.stem] = json.loads(f.read_text(encoding='utf-8'))
    print(f'\nNon-Rakit, same donor; d = variant - off   (side/back: mean of {GAIN:.2f} gain, front: {DROP:.2f} drop)')
    gains = {p: [] for p in ('A', 'B', 'C', 'all')}
    for face, r in rows.items():
        if 'off' not in r:
            continue
        f0, v0 = r['off']['active']['front'], r['off']['active']['side_back']
        print(f'{face}: off front {f0:.4f} side/back {v0}  (views {r["off"]["active"]["views"]}, pick {r["off"]["pick"]})')
        for v in NONRAKIT[1:]:
            if v not in r:
                print(f'  {v:5s} missing')
                continue
            a = r[v]['active']
            df, dv = a['front'] - f0, (a['side_back'] - v0) if v0 is not None else None
            print(f'  {v:5s} front {df:+.4f}  side/back {"-" if dv is None else f"{dv:+.4f}"}  pick {r[v]["pick"]}')
            if v in gains and dv is not None:
                gains[v].append((face, dv, df))
        if 'ABC' in r and 'all' in r:
            same = all(abs(r['ABC']['active'][k] - r['all']['active'][k]) < 1e-9 for k in ('front', 'side_back'))
            print(f'  patch check (ABC == all): {"same" if same else "DIFFERENT"}')
        for v in HQ:
            if v in r:
                print(f'  {v:6s} pick {r[v]["pick"]}  ' + '  '.join(
                    f'{t}: front {x["front"]:.4f} side/back {x["side_back"]}' for t, x in r[v].items() if isinstance(x, dict)))
    print('\nGate 1.0 (locked):')
    go = False
    for p in ('A', 'B', 'C'):
        up = [(f, dv, df) for f, dv, df in gains[p] if dv >= GAIN]
        kept = [x for x in up if x[2] >= -DROP]
        ok = len(up) >= 2 and len(kept) >= 1
        go |= ok
        print(f'  {p}: side/back +{GAIN} on {len(up)} faces {[(f, round(dv, 3), round(df, 3)) for f, dv, df in up]}; '
              f'of those, front within -{DROP}: {len(kept)} -> {"passes" if ok else "no"}')
    print('GATE 1.0:', 'GO (fix only the parts that pass)' if go else 'STOP (Target 1 ends here; the option stays off)')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'run' and len(sys.argv) > 3:
        run(sys.argv[2], sys.argv[3:])
    elif cmd == 'report' and len(sys.argv) == 3:
        report(sys.argv[2])
    elif cmd == 'child' and len(sys.argv) == 4:
        child(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(__doc__)
