"""Load a PES face folder (the one holding #Win/ and sourceimages/) as numpy skin geometry."""
from pathlib import Path
import numpy as np
from PIL import Image
from fmdl import Fmdl
import fpk
import ftex


def load(face_dir):
    face_dir = Path(face_dir)
    fm = Fmdl(fpk.files((face_dir / '#Win' / 'face.fpk').read_bytes())['face_high.fmdl'])
    tex_raw = (face_dir / 'sourceimages' / '#windx11' / 'face_bsm_alp.ftex').read_bytes()
    tex = np.asarray(ftex.to_image(tex_raw).convert('RGBA'))
    verts, uvs, tris, owner = [], [], [], []
    for m in fm.meshes:
        if m['material'] != 'fox_skin_mat':  # skin meshes share face_bsm_alp
            continue
        base = len(verts)
        verts += fm.positions(m)
        uvs += fm.uvs(m)
        tris += [(a + base, b + base, c + base) for a, b, c in fm.faces(m)]
        owner += [(m['index'], i) for i in range(m['vcount'])]
    return {'fmdl': fm, 'tex': tex, 'tex_raw': tex_raw, 'verts': np.array(verts), 'uvs': np.array(uvs),
            'tris': np.array(tris), 'owner': owner}


if __name__ == '__main__':
    import sys
    import raster
    b = load(sys.argv[1])
    r = raster.render(b['verts'], b['uvs'], b['tris'], b['tex'])
    Image.fromarray(r['img']).save(sys.argv[2])
    print('verts', len(b['verts']), 'tris', len(b['tris']), 'covered px', int((r['tri_id'] >= 0).sum()))
