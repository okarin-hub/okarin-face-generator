"""Benchmark on the test set (dev/testset/daftar.csv): how well the automatic choices match the human ones.

Hair: where the first acceptable donor (donor_rambut_ok) lands in hairmatch.rank -> hit@1 / @3 / @10 and the mean
reciprocal rank. Beard: what beard.photo_beard reads (beard / moustache / goatee) next to the human label.
--render: also a full automatic generate per photo (scratch folder, ID 99999) and a contact sheet of the previews,
with every WARNING line (texture_ok rejections) listed. Results go to dev/testset/hasil/ (not versioned), one JSON
per run, so a change is judged by comparing two runs, not by looking at one photo.
--hints: as if Jenis / Panjang rambut (tab 02) were set from each photo's human label.

usage: .venv\\Scripts\\python.exe dev\\benchmark.py [library dir] [--render] [--hints] [--only <name part>]
"""
import csv
import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TESTSET = ROOT / 'dev' / 'testset'
OUT = TESTSET / 'hasil'


def rows(only=None):
    with open(TESTSET / 'daftar.csv', encoding='utf-8-sig') as f:
        out = [{k.strip(): (v or '').strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return [r for r in out if not only or only.lower() in r['foto'].lower()]


def hints(label):
    """(hair type, hair length) a user would pick in tab 02 for the human label of daftar.csv, or None each."""
    t = label.lower()
    kind = 'curly' if any(w in t for w in ('keriting', 'gimbal', 'kepang', 'twist', 'afro')) else         ('straight' if any(w in t for w in ('lurus', 'bergelombang')) else None)
    length = 'long' if 'panjang' in t else ('medium' if 'sedang' in t else
                                           ('short' if any(w in t for w in ('pendek', 'cepak', 'bota')) else None))
    return kind, length


def hair_scores(lib, items, use_hints=False):
    import hairmatch
    import landmarks
    res = []
    for r in items:
        if use_hints:  # as if the user set Jenis / Panjang rambut in tab 02 from the label
            hairmatch.HAIR_TYPE, hairmatch.HAIR_LEN = hints(r['rambut'])
        ok = [x for x in r['donor_rambut_ok'].split(';') if x]
        rgb = np.asarray(Image.open(TESTSET / r['foto']).convert('RGB'))
        lm = landmarks.detect(rgb)
        ranked, _ = hairmatch.rank(lib, rgb, lm, top=40)
        ids = [x['id'] for x in ranked]
        pos = next((i + 1 for i, x in enumerate(ids) if x in ok), None)
        res.append({'foto': r['foto'], 'ok': ok, 'top5': ids[:5], 'rank_of_ok': pos,
                    'straightness': hairmatch.photo_straightness(rgb, lm)})
    scored = [x for x in res if x['ok']]
    hit = lambda k: sum(1 for x in scored if x['rank_of_ok'] and x['rank_of_ok'] <= k)  # noqa: E731
    summary = {'n': len(scored), 'hit1': hit(1), 'hit3': hit(3), 'hit10': hit(10),
               'mrr': round(float(np.mean([1 / x['rank_of_ok'] if x['rank_of_ok'] else 0 for x in scored])), 3)
               if scored else 0.0}
    return summary, res


def beard_reads(items):
    import beard
    import landmarks
    res = []
    for r in items:
        rgb = np.asarray(Image.open(TESTSET / r['foto']).convert('RGB'))
        _, st, *_ = beard.photo_beard(rgb, landmarks.detect(rgb))
        has_b = max(st['chin'], st['jaw']) > beard.BEARD_MIN
        goatee = has_b and st['jaw'] < 0.3 and st['jaw'] < 0.75 * st['chin']   # as beard.paint
        read = 'kambing' if goatee else ('jenggot' if has_b else ('kumis' if st['moustache'] > beard.MOUSTACHE_MIN
                                                                    else 'klimis'))
        res.append({'foto': r['foto'], 'label': r['jenggot'], 'read': read,
                    **{k: round(float(v), 3) for k, v in st.items()}})
    return res


def render(lib, items, stamp):
    """Full automatic generate per photo (scratch folder) -> contact sheet + WARNING lines."""
    py = ROOT / '.venv' / 'Scripts' / 'python.exe'
    tiles, warnings = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for r in items:
            out = Path(tmp) / Path(r['foto']).stem[:24]
            out.mkdir()
            log = subprocess.run([str(py), 'fit.py', 'auto', str(TESTSET / r['foto']), str(out), '99999', lib, 'auto'],
                                 cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
            lines = (log.stdout + log.stderr).splitlines()
            warnings[r['foto']] = [x for x in lines if 'WARNING texture stage' in x or 'Traceback' in x]
            picked = [x for x in lines if x.startswith(('base ', 'hair from', 'beard preset'))]
            prev = out / 'prev.png'
            subprocess.run([str(py), 'portrait.py', str(out / '99999'), str(prev), str(out / 'm.png')], cwd=ROOT,
                           capture_output=True)
            photo = Image.open(TESTSET / r['foto']).convert('RGB')
            photo.thumbnail((260, 260))
            tile = Image.new('RGB', (260 + 600, 280), (30, 31, 36))
            tile.paste(photo, (0, 0))
            if prev.exists():
                pv = Image.open(prev).convert('RGB')
                pv.thumbnail((600, 260))
                tile.paste(pv, (260, 0))
            from PIL import ImageDraw
            ImageDraw.Draw(tile).text((4, 262), f"{r['foto'][:28]}  |  " + '  '.join(picked)[:110], fill=(255, 220, 90))
            tiles.append(np.asarray(tile))
            print('rendered', r['foto'], 'exit', log.returncode, 'warnings', len(warnings[r['foto']]))
    if tiles:
        Image.fromarray(np.vstack(tiles)).save(OUT / f'lembar_{stamp}.jpg', quality=88)
    return warnings


def main():
    args = sys.argv[1:]
    only = args[args.index('--only') + 1] if '--only' in args else None
    lib = next((a for a in args if not a.startswith('--') and a != only), str(ROOT / 'library'))
    items = rows(only)
    OUT.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    summary, hair = hair_scores(lib, items, '--hints' in args)
    beards = beard_reads(items)
    result = {'stamp': stamp, 'hair_summary': summary, 'hair': hair, 'beard': beards}
    if '--render' in args:
        result['warnings'] = render(lib, items, stamp)
    (OUT / f'benchmark_{stamp}.json').write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f"\nRAMBUT  hit@1 {summary['hit1']}/{summary['n']}  hit@3 {summary['hit3']}/{summary['n']}  "
          f"hit@10 {summary['hit10']}/{summary['n']}  MRR {summary['mrr']}")
    for x in hair:
        sv = x['straightness'] or 0
        st = 'lurus' if sv > 0.75 else ('keriting' if sv < 0.55 else 'tidak pasti')
        print(f"  {x['foto'][:34]:34s} posisi donor benar: {x['rank_of_ok'] or '-':>3}   foto terbaca {st} "
              f"({x['straightness'] and round(x['straightness'], 2)})   top5 {' '.join(x['top5'])}")
    print('\nJENGGOT (label manusia -> terbaca)')
    for x in beards:
        print(f"  {x['foto'][:34]:34s} {x['label'][:26]:26s} -> {x['read']:8s} "
              f"(kumis {x['moustache']}, dagu {x['chin']}, rahang {x['jaw']})")
    print(f'\nhasil: {OUT / ("benchmark_" + stamp + ".json")}')


if __name__ == '__main__':
    main()
