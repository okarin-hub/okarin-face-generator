"""Universal ONNX Runtime GPU (DirectML) / CPU device helper for Okarin Face Generator.

Design goals:
  - Zero heavy top-level imports (pure stdlib) so `gui.py` can import it safely on any Python.
  - Works across NVIDIA, AMD Radeon, and Intel GPUs on Windows via `DmlExecutionProvider`,
    with automatic zero-crash fallback to `CPUExecutionProvider` (both at session init and
    during inference if a GPU driver ever fails / TDR-resets).
  - Explicitly keeps dynamic-INT8 quantized models (e.g. `dinov2_small_q.onnx`) on CPU via
    `allow_gpu=False` so DirectML never hits native `0xC0000005` on unsupported int8 ops.
  - Serializes `.run()` on GPU sessions with a per-session lock so `rakit.py` ThreadPoolExecutor
    calls remain 100% thread-safe on DirectML.

Controlled by environment variable `OKARIN_GPU`:
  - `auto` (default): use DirectML when installed & `allow_gpu=True`, else CPU.
  - `cpu` / `0` / `off`: force CPU for all ONNX models.
  - `gpu` / `dml` / `1` / `on`: prefer DirectML (still falls back to CPU if unavailable).
"""
import os
from pathlib import Path
import sys
import threading

ENV_KEY = 'OKARIN_GPU'
_VIRTUAL_HINTS = ('virtual', 'basic display', 'remote', 'parsec', 'spacedesk', 'citrix', 'indirect', 'mirror')
_PROV_LOCK = threading.Lock()
_DML_LOCK = threading.Lock()  # DirectML shares a single D3D12 command queue per process; serialize all GPU init/run!
_DML_BROKEN = False
_CACHED_PROVS = None
_LOGGED_MODELS = set()


def get_mode(override=None) -> str:
    """Return normalized device mode: 'cpu' or 'auto'."""
    raw = (override if override is not None else os.environ.get(ENV_KEY, 'auto')).strip().lower()
    if raw in ('cpu', '0', 'off', 'false', 'no', 'none'):
        return 'cpu'
    return 'auto'


def wants_gpu(override=None) -> bool:
    return get_mode(override) != 'cpu'


def available_providers() -> list[str]:
    """Return available ONNX Runtime execution providers (lazily imported, cached)."""
    global _CACHED_PROVS
    with _PROV_LOCK:
        if _CACHED_PROVS is None:
            try:
                import onnxruntime as ort
                _CACHED_PROVS = list(ort.get_available_providers())
            except Exception:  # noqa: BLE001
                _CACHED_PROVS = []
        return list(_CACHED_PROVS)


def dml_available() -> bool:
    return 'DmlExecutionProvider' in available_providers()


def detect_gpus() -> list[dict]:
    """Zero-latency (< 1 ms) Windows GPU adapter enumeration via winreg (NVIDIA / AMD / Intel)."""
    if sys.platform != 'win32':
        return []
    try:
        import winreg
    except ImportError:
        return []
    key_path = r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    out = []
    seen = set()
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as k:
            for i in range(32):
                try:
                    sub = winreg.EnumKey(k, i)
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(k, sub) as sk:
                        desc, _ = winreg.QueryValueEx(sk, 'DriverDesc')
                        name = str(desc).strip()
                        if not name:
                            continue
                        vram_b = 0
                        for val_name in ('HardwareInformation.qwMemorySize', 'HardwareInformation.MemorySize'):
                            try:
                                v, _ = winreg.QueryValueEx(sk, val_name)
                                if isinstance(v, int) and v > 0:
                                    vram_b = v
                                    break
                                if isinstance(v, (bytes, bytearray)) and len(v) in (4, 8):
                                    vram_b = int.from_bytes(v, 'little', signed=False)
                                    break
                            except OSError:
                                pass
                        low = name.lower()
                        is_virt = any(h in low for h in _VIRTUAL_HINTS)
                        vram_gb = round(vram_b / (1024 ** 3), 1) if vram_b > 0 else 0.0
                        sig = (name, vram_gb)
                        if sig not in seen:
                            seen.add(sig)
                            out.append({'name': name, 'vram_gb': vram_gb, 'virtual': is_virt})
                except OSError:
                    continue
    except OSError:
        return []
    # Real physical GPUs first, highest VRAM first
    out.sort(key=lambda g: (g['virtual'], -g['vram_gb'], g['name']))
    return out


def primary_gpu() -> dict | None:
    """Return the strongest non-virtual physical GPU dict, or None."""
    gpus = [g for g in detect_gpus() if not g['virtual']]
    return gpus[0] if gpus else None


def worker_has_dml(worker_py=None, frozen: bool = False, exe_dir=None) -> bool:
    """Fast filesystem check for DirectML.dll in the active pipeline environment (no heavy imports)."""
    candidates = []
    if frozen and exe_dir:
        ed = Path(exe_dir)
        candidates += [
            ed / '_internal' / 'onnxruntime' / 'capi' / 'DirectML.dll',
            ed / '_internal' / 'DirectML.dll',
            ed / 'DirectML.dll',
        ]
    elif worker_py:
        wp = Path(worker_py)
        # <venv>/Scripts/python.exe -> <venv>/Lib/site-packages/onnxruntime/capi/DirectML.dll
        venv_root = wp.parent.parent if wp.parent.name.lower() in ('scripts', 'bin') else wp.parent
        candidates += [
            venv_root / 'Lib' / 'site-packages' / 'onnxruntime' / 'capi' / 'DirectML.dll',
            wp.parent / 'Lib' / 'site-packages' / 'onnxruntime' / 'capi' / 'DirectML.dll',
        ]
    for c in candidates:
        try:
            if c.is_file():
                return True
        except OSError:
            pass
    if not candidates:
        return dml_available()
    return False


def _make_cpu_session(ort, model_path: str, intra_threads=None):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_threads is not None:
        so.intra_op_num_threads = max(1, int(intra_threads))
    else:
        env_t = os.environ.get('OKARIN_ORT_THREADS', '').strip()
        if env_t.isdigit():
            so.intra_op_num_threads = max(1, int(env_t))
        else:
            so.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 4) // 2))
    so.inter_op_num_threads = 1
    return ort.InferenceSession(model_path, sess_options=so, providers=['CPUExecutionProvider'])


def _make_dml_session(ort, model_path: str):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Official ONNX Runtime DirectML requirements for stability & low VRAM churn
    so.enable_mem_pattern = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model_path, sess_options=so,
                                providers=['DmlExecutionProvider', 'CPUExecutionProvider'])


class SafeSession:
    """Thread-safe ONNX Runtime session wrapper with automatic GPU -> CPU runtime fallback."""

    def __init__(self, sess, model_path: str, name: str, intra_threads=None):
        self._sess = sess
        self._model_path = str(model_path)
        self._name = name
        self._intra_threads = intra_threads
        provs = sess.get_providers() if sess is not None else []
        self.provider = provs[0] if provs else 'CPUExecutionProvider'
        self.is_gpu = (self.provider == 'DmlExecutionProvider')

    def get_providers(self):
        return self._sess.get_providers()

    def get_inputs(self):
        return self._sess.get_inputs()

    def get_outputs(self):
        return self._sess.get_outputs()

    def _switch_to_cpu(self):
        import onnxruntime as ort
        self._sess = _make_cpu_session(ort, self._model_path, self._intra_threads)
        self.provider = 'CPUExecutionProvider'
        self.is_gpu = False

    def run(self, output_names, input_feed, run_options=None):
        global _DML_BROKEN
        if not self.is_gpu:
            return self._sess.run(output_names, input_feed, run_options)
        with _DML_LOCK:
            if not self.is_gpu:
                return self._sess.run(output_names, input_feed, run_options)
            if _DML_BROKEN:
                self._switch_to_cpu()
                return self._sess.run(output_names, input_feed, run_options)
            try:
                return self._sess.run(output_names, input_feed, run_options)
            except Exception as e:  # noqa: BLE001
                # Transparent recovery if DirectML hits driver TDR / unsupported operator at runtime
                msg = str(e)
                if any(code in msg for code in ('887A0005', '887A0006', '887A0007', 'DEVICE_REMOVED', 'DEVICE_HUNG')):
                    _DML_BROKEN = True
                print(f'ai_device: {self._name} DirectML runtime error ({type(e).__name__}: {msg[:120]}), '
                      f'falling back to CPU', flush=True)
                self._switch_to_cpu()
                return self._sess.run(output_names, input_feed, run_options)


def create_session(model_path, allow_gpu: bool = True, intra_threads=None, name: str | None = None,
                   mode_override=None) -> SafeSession:
    """Create an ONNX Runtime session using DirectML when enabled/supported, else CPU.

    Parameters
    ----------
    model_path : str | Path
        Path to `.onnx` model file.
    allow_gpu : bool
        Set False for dynamic-INT8 quantized models (e.g. `dinov2_small_q.onnx`) that crash
        natively on DirectML; FP32/FP16 models default to True.
    intra_threads : int | None
        Optional CPU thread count override.
    name : str | None
        Short diagnostic label for logs (defaults to filename stem).
    mode_override : str | None
        Optional `'auto'` / `'cpu'` override (defaults to `OKARIN_GPU` env var).
    """
    import onnxruntime as ort
    p = str(model_path)
    label = name or Path(p).stem
    use_gpu = bool(allow_gpu) and (not _DML_BROKEN) and wants_gpu(mode_override) and dml_available()
    sess = None
    if use_gpu:
        try:
            with _DML_LOCK:
                if not _DML_BROKEN:
                    sess = _make_dml_session(ort, p)
        except Exception as e:  # noqa: BLE001
            print(f'ai_device: {label} DirectML init failed ({type(e).__name__}: {str(e)[:120]}), using CPU',
                  flush=True)
            sess = None
    if sess is None:
        sess = _make_cpu_session(ort, p, intra_threads=intra_threads)
    wrapped = SafeSession(sess, p, label, intra_threads=intra_threads)
    log_key = (label, wrapped.provider)
    if log_key not in _LOGGED_MODELS:
        _LOGGED_MODELS.add(log_key)
        print(f'ai_device: {label} -> {wrapped.provider}', flush=True)
    return wrapped


if __name__ == '__main__':
    g = primary_gpu()
    print(f"mode={get_mode()} dml={dml_available()} providers={available_providers()} gpu={g}")
