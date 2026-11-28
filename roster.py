"""Player lists & PES 2021 Player.bin reader: CSV / TXT (comma, semicolon or tab; Garuda's "ID Players.txt" too),
.xlsx (first sheet, stdlib only), or PES 2021 Player.bin (WESYS zlib-compressed or uncompressed 312-byte records).
Used both for optional automatic Player ID lookup in Tab 01 and for batch generate in Tab 02.
"""
import csv
import re
import struct
import unicodedata
import zipfile
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

_BIN_CACHE = {}  # (resolved_path, mtime_ns, size) -> list[{'id', 'name', 'shirt'}]
_SEARCH_CACHE = {}  # id(players) -> list[(pid, nm_l, sh_l, nm_norm)]
_BIN_STRIDE = 312  # PES 2021 Player.bin fixed record size (ID uint32 @ +8, Name @ +68..129, Shirt @ +129..190)


def _norm_fast(s):
    if s.isascii():
        return ''.join(ch for ch in s.lower() if ch.isalnum())
    return norm(s)


def _search_index(players):
    key = (id(players), len(players))
    idx = _SEARCH_CACHE.get(key)
    if idx is not None:
        return idx
    idx = [(pl['id'], pl['name'].lower(), pl.get('shirt', '').lower(), _norm_fast(pl['name'])) for pl in players]
    _SEARCH_CACHE.clear()
    _SEARCH_CACHE[key] = idx
    return idx


def read_player_bin(path):
    """Read players from a PES 2021 Player.bin (WESYS zlib-compressed or raw uncompressed 312-byte records).
    Returns [{'id': str, 'name': str, 'shirt': str}], cached in memory by (path, mtime, size)."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    cached = _BIN_CACHE.get(key)
    if cached is not None:
        return cached
    raw = p.read_bytes()
    dec = None
    if len(raw) >= 18 and (raw[3:8] == b'WESYS' or raw[:8] == b'\x00\x01\x01WESYS'):
        try:
            dec = zlib.decompress(raw[16:])
        except zlib.error as e:
            raise ValueError(f'File WESYS tidak bisa didekompresi: {e}') from e
    elif len(raw) >= 2 and raw[0] == 0x78 and raw[1] in (0x01, 0x5E, 0x9C, 0xDA):
        try:
            dec = zlib.decompress(raw)
        except zlib.error as e:
            raise ValueError(f'File zlib tidak bisa didekompresi: {e}') from e
    else:
        dec = raw
    if not dec or len(dec) < _BIN_STRIDE or len(dec) % _BIN_STRIDE != 0:
        raise ValueError(f'Format Player.bin tidak dikenali (ukuran data {len(dec)} byte, bukan kelipatan {_BIN_STRIDE}).')
    n = len(dec) // _BIN_STRIDE
    mv = memoryview(dec)
    out = []
    unpack_id = struct.Struct('<I').unpack_from
    for k in range(n):
        off = k * _BIN_STRIDE
        pid = unpack_id(dec, off + 8)[0]
        if not pid:
            continue
        nm_raw = bytes(mv[off + 68:off + 129]).split(b'\x00', 1)[0]
        if not nm_raw:
            continue
        name = nm_raw.decode('utf-8', 'replace').strip()
        if not name:
            continue
        sh_raw = bytes(mv[off + 129:off + 190]).split(b'\x00', 1)[0]
        shirt = sh_raw.decode('utf-8', 'replace').strip() if sh_raw else ''
        out.append({'id': str(pid), 'name': name, 'shirt': shirt})
    if not out:
        raise ValueError('Tidak ada data pemain yang ditemukan di dalam Player.bin.')
    _BIN_CACHE.clear()
    _BIN_CACHE[key] = out
    _search_index(out)
    return out


def search(players, query, limit=100):
    """Fast case/accent-insensitive search over players by Player ID, Name, or Shirt Name (~15 ms on 135k rows)."""
    q_raw = (query or '').strip()
    if not q_raw:
        return players[:limit]
    q_low = q_raw.lower()
    q_norm = _norm_fast(q_raw)
    is_num = q_raw.isdigit()
    idx = _search_index(players)
    exact, prefix, contains = [], [], []
    for pl, (pid, nm_l, sh_l, nm_n) in zip(players, idx):
        if is_num:
            if pid == q_raw:
                exact.append(pl)
                continue
            if pid.startswith(q_raw):
                prefix.append(pl)
                continue
        if nm_l == q_low or (sh_l and sh_l == q_low) or (q_norm and nm_n == q_norm):
            exact.append(pl)
        elif nm_l.startswith(q_low) or (sh_l and sh_l.startswith(q_low)) or (q_norm and nm_n.startswith(q_norm)):
            prefix.append(pl)
        elif q_low in nm_l or (sh_l and q_low in sh_l) or (q_norm and q_norm in nm_n):
            contains.append(pl)
    return (exact + prefix + contains)[:limit]


def best_match_one(players, photo_path):
    """Find a high-confidence player match from a photo filename (exact normalized name or numeric ID only,
    so unrelated filenames like 'IMG_2026.jpg' or 'front.png' never trigger false auto-fills!)."""
    stem = norm(Path(photo_path).stem)
    if not stem or len(stem) < 4:
        return None
    idx = _search_index(players)
    exact = []
    for pl, (pid, _nm_l, _sh_l, nm_n) in zip(players, idx):
        if stem == pid or (nm_n and stem == nm_n):
            exact.append(pl)
    return exact[0] if len(exact) == 1 else None


def _xml(data):
    """An xlsx part parsed; a DOCTYPE (never in Excel's own files: entity tricks) is refused."""
    if b'<!DOCTYPE' in data[:2048].upper() or b'<!ENTITY' in data.upper():
        raise ValueError('xlsx part with a DOCTYPE / ENTITY: not read')
    return ET.fromstring(data)


def _rows_xlsx(path):
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in _xml(z.read('xl/sharedStrings.xml')).findall('s:si', ns):
                shared.append(''.join(t.text or '' for t in si.iter(f'{{{ns["s"]}}}t')))
        sheet = sorted(n for n in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.xml', n))[0]
        rows = []
        for r in _xml(z.read(sheet)).iter(f'{{{ns["s"]}}}row'):
            cells = {}
            for c in r.findall('s:c', ns):
                col = re.match(r'[A-Z]+', c.get('r', 'A')).group()
                idx = 0
                for ch in col:
                    idx = idx * 26 + ord(ch) - 64
                v = c.find('s:v', ns)
                if c.get('t') == 's' and v is not None:
                    val = shared[int(v.text)]
                elif c.get('t') == 'inlineStr':
                    val = ''.join(t.text or '' for t in c.iter(f'{{{ns["s"]}}}t'))
                else:
                    val = v.text if v is not None else ''
                cells[idx - 1] = (val or '').strip()
            if cells:
                rows.append([cells.get(i, '') for i in range(max(cells) + 1)])
    return rows


def _rows_text(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:  # Windows lists (Garuda's ID Players.txt): ANSI
        text = raw.decode('cp1252', 'replace')
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=',;\t')
    except csv.Error:
        dialect = csv.excel_tab if '\t' in text else csv.excel
    return [[c.strip() for c in r] for r in csv.reader(text.splitlines(), dialect)]


def read(path):
    """[{'name', 'id'}] from a player list (.bin / .xlsx / .csv / .txt); the ID / name columns found by their header
    (id, face id, player id; name, nama, pemain), else the first column of digits and the first one of text."""
    low = str(path).lower()
    if low.endswith('.bin'):
        return read_player_bin(path)
    rows = _rows_xlsx(path) if low.endswith('.xlsx') else _rows_text(path)
    rows = [r for r in rows if any(r) and not set(''.join(r)) <= set('=-_ ')]
    if not rows:
        return []
    head = [h.lower() for h in rows[0]]
    id_col = next((i for i, h in enumerate(head) if re.search(r'\bid\b|face ?id|player ?id', h)), None)
    name_col = next((i for i, h in enumerate(head) if re.search(r'name|nama|pemain|player', h) and i != id_col), None)
    body = rows[1:] if id_col is not None or name_col is not None else rows
    if id_col is None or name_col is None:  # no usable header: guess from the values
        width = max(len(r) for r in body)
        digits = [sum(1 for r in body if i < len(r) and r[i].isdigit()) for i in range(width)]
        id_col = id_col if id_col is not None else max(range(width), key=lambda i: digits[i])
        name_col = name_col if name_col is not None else next(
            (i for i in range(width) if i != id_col and digits[i] < len(body) / 2), None)
    out = []
    for r in body:
        pid = r[id_col] if id_col < len(r) else ''
        name = r[name_col] if name_col is not None and name_col < len(r) else ''
        if re.fullmatch(r'\d{1,10}', pid):
            out.append({'name': name, 'id': pid})
    return out


def norm(s):
    """Lower case letters and digits only, accents dropped, a trailing '_ref' / ' ref' too."""
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'[\s_-]*ref$', '', s.strip())
    return re.sub(r'[^a-z0-9]', '', s)


def match(players, photos):
    """{photo path: player} for photos whose file name (or folder name) is a player's name or ID (exact after norm();
    else the longest name contained in the file name, at least 4 letters). Each player is used once.
    Uses the pre-normalized search index so matching against 135k+ Player.bin rows finishes in milliseconds."""
    idx = _search_index(players)
    by_id, by_name = {}, {}
    for i, (pid, _nm_l, _sh_l, nm_n) in enumerate(idx):
        by_id.setdefault(pid, []).append(i)
        if nm_n:
            by_name.setdefault(nm_n, []).append(i)
    out, used = {}, set()
    for p in photos:
        stem = norm(Path(p).stem)
        if not stem:
            continue
        hit = None
        for i in by_id.get(stem, ()):
            if i not in used:
                hit = i
                break
        if hit is None:
            for i in by_name.get(stem, ()):
                if i not in used:
                    hit = i
                    break
        if hit is None and len(stem) >= 4:
            best = None
            for i, (_pid, _nm_l, _sh_l, n) in enumerate(idx):
                if i in used or len(n) < 4:
                    continue
                if (n in stem or stem in n) and (best is None or len(n) > best[0]):
                    best = (len(n), i)
            if best is not None:
                hit = best[1]
        if hit is not None:
            used.add(hit)
            out[p] = players[hit]
    return out


if __name__ == '__main__':  # self-check: python roster.py
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / 'a.csv').write_text('Nama,Face ID\nVítor Rosa Nascimento,180096\nBrenner,180117\n', encoding='utf-8')
    (d / 'b.txt').write_text('Id\tName\n============================\n91\tHong Myung-Bo\n', encoding='utf-8')
    with zipfile.ZipFile(d / 'c.xlsx', 'w') as z:
        z.writestr('xl/sharedStrings.xml', '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                   '<si><t>Player</t></si><si><t>ID</t></si><si><t>Chinh Dang Nguyen</t></si></sst>')
        z.writestr('xl/worksheets/sheet1.xml', '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                   '<sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
                   '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>180111</v></c></row></sheetData></worksheet>')
    a, b, c = read(d / 'a.csv'), read(d / 'b.txt'), read(d / 'c.xlsx')
    assert a == [{'name': 'Vítor Rosa Nascimento', 'id': '180096'}, {'name': 'Brenner', 'id': '180117'}], a
    assert b == [{'name': 'Hong Myung-Bo', 'id': '91'}], b
    assert c == [{'name': 'Chinh Dang Nguyen', 'id': '180111'}], c
    m = match(a + c, ['x/Vitor Rosa Nascimento_ref.png', 'x/Brenner_ref.png', 'x/180111.jpg', 'x/unknown.png'])
    assert [v['id'] for v in m.values()] == ['180096', '180117', '180111'] and 'x/unknown.png' not in m, m
    print('roster self-check ok')
