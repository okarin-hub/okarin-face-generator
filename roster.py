"""Player lists for batch generate: a CSV / TXT (comma, semicolon or tab; Garuda's "ID Players.txt" too) or an .xlsx
(first sheet, read with the standard library: no openpyxl) with a name and a Face / Player ID column, matched to photo
file names ("Brenner_ref.png" -> "Brenner").
"""
import csv
import re
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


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
    """[{'name', 'id'}] from a player list; the ID / name columns found by their header (id, face id, player id;
    name, nama, pemain), else the first column of digits and the first one of text."""
    rows = _rows_xlsx(path) if str(path).lower().endswith('.xlsx') else _rows_text(path)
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
    """{photo path: player} for photos whose file name is a player's name or ID (exact after norm(); else the
    longest name contained in the file name, at least 4 letters). Each player is used once."""
    out, used = {}, set()
    for p in photos:
        stem = norm(Path(p).stem)
        best = None
        for i, pl in enumerate(players):
            if i in used:
                continue
            n = norm(pl['name'])
            if stem in (n, pl['id']):
                best = (10 ** 6, i)
                break
            if len(n) >= 4 and (n in stem or stem in n) and (best is None or len(n) > best[0]):
                best = (len(n), i)
        if best is not None:
            used.add(best[1])
            out[p] = players[best[1]]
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
