"""Long-lived pipeline worker daemon (keeps MediaPipe, ONNX models, FLAME, hair bank & library hot in RAM).

Launched once by gui.py or batch.py (dev: `.venv\\Scripts\\python.exe worker_daemon.py`,
packaged: `OkarinFaceGeneratorWorker.exe --run worker_daemon.py`).

Protocol (UTF-8 line-buffered stdin/stdout):
  -> stdin : {"id": 1, "args": ["fit.py", "auto", ...]}  |  {"cmd": "quit"}
  <- stdout: normal pipeline stdout lines (flushed immediately)
             __OKARIN_DONE__ <id> <exit_code>
"""
import json
import os
import runpy
import sys
import traceback
from pathlib import Path

SENTINEL = '__OKARIN_DONE__'
HANDLED = {'fit', 'portrait', 'export', 'texedit'}


def _configure_threads():
    """Keep BLAS/OMP single-threaded per worker thread (prevents Windows 0xC0000005 crashes under
    rakit.build_candidates ThreadPoolExecutor) and respect optional OKARIN_WORKER_THREADS cap."""
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(k, '1')
    raw = os.environ.get('OKARIN_WORKER_THREADS', '').strip()
    if not raw.isdigit():
        return
    n = max(1, int(raw))
    try:
        import cv2
        cv2.setNumThreads(n)
    except Exception:
        pass


def _dispatch(args):
    if not args:
        return 0
    script = str(args[0])
    stem = Path(script).stem
    rest = [str(a) for a in args[1:]]
    if stem == 'fit':
        import fit
        fit.run_cli(rest)
    elif stem == 'portrait':
        import portrait
        portrait.run_cli(rest)
    elif stem == 'export':
        import export
        export.run_cli(rest)
    elif stem == 'texedit':
        import texedit
        texedit.run_cli(rest)
    else:
        old_argv = sys.argv
        try:
            sys.argv = [script] + rest
            runpy.run_module(stem, run_name='__main__', alter_sys=True)
        finally:
            sys.argv = old_argv
    return 0


def main():
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    if sys.stdin is not None:
        sys.stdin.reconfigure(encoding='utf-8', errors='replace')
    _configure_threads()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            print(f'worker_daemon: bad request: {e}', flush=True)
            continue
        if req.get('cmd') == 'quit':
            break
        req_id = req.get('id', 0)
        args = req.get('args') or []
        code = 0
        try:
            code = int(_dispatch(args) or 0)
        except SystemExit as e:
            c = e.code
            code = 0 if c is None else (int(c) if isinstance(c, int) else 1)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            code = 1
        sys.stdout.flush()
        print(f'{SENTINEL} {req_id} {code}', flush=True)


if __name__ == '__main__':
    main()
