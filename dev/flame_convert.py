"""FLAME 2023 Open (CC-BY-4.0, flame.is.tue.mpg.de; downloaded by the user, it needs an account) -> models/flame/flame.npz.
The model ships as a Python pickle; it is read with an unpickler that allows only the three classes the file uses
(numpy buffer + dtype, and scipy's sparse matrix as a plain stand-in: scipy is not installed), so it runs no code.

usage: .venv/Scripts/python.exe dev/flame_convert.py path/to/FLAME2023Open.zip
"""
import io
import pickle
import sys
import zipfile
from pathlib import Path
import numpy as np
import numpy.core.numeric as _nn

OUT = Path(__file__).resolve().parents[1] / 'models' / 'flame' / 'flame.npz'


class _Csc:
    """scipy.sparse.csc_matrix stand-in: keeps the pickled state (data, indices, indptr, _shape)."""
    def __setstate__(self, s):
        self.__dict__.update(s)

    def dense(self):
        out = np.zeros(self._shape)
        for c in range(self._shape[1]):
            s, e = self.indptr[c], self.indptr[c + 1]
            out[self.indices[s:e], c] = self.data[s:e]
        return out


_ALLOWED = {('numpy.core.numeric', '_frombuffer'): _nn._frombuffer, ('numpy', 'dtype'): np.dtype,
            ('scipy.sparse._csc', 'csc_matrix'): _Csc}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f'FLAME file refers to {module}.{name}: not a plain model file, refused')
        return _ALLOWED[(module, name)]


def main(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith('.pkl') and not n.startswith('__MACOSX'))
        d = _Unpickler(io.BytesIO(z.read(name)), encoding='latin1').load()
    sd = d['shapedirs']
    assert d['v_template'].shape == (5023, 3) and sd.shape == (5023, 3, 400), 'unexpected FLAME layout'
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, v=d['v_template'].astype(np.float32), f=d['f'].astype(np.int32),
                        shape=sd[:, :, :300].astype(np.float32), expr=sd[:, :, 300:].astype(np.float32),
                        J_regressor=d['J_regressor'].dense().astype(np.float32), weights=d['weights'].astype(np.float32),
                        kintree=d['kintree_table'])
    (OUT.parent / 'LICENSE.txt').write_text(
        'FLAME 2023 Open - Max Planck Institute for Intelligent Systems, https://flame.is.tue.mpg.de\n'
        'Creative Commons Attribution 4.0 International (CC-BY-4.0): https://flame.is.tue.mpg.de/modellicense.html\n'
        'T. Li, T. Bolkart, M. J. Black, H. Li and J. Romero, Learning a model of facial shape and expression from 4D '
        'scans, ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 2017.\n'
        'Converted from the original pickle to numpy arrays (dev/flame_convert.py); values unchanged.\n', encoding='utf-8')
    print(f'{OUT}: {OUT.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    main(sys.argv[1])
