"""Entry point of the packaged app (PyInstaller, see packaging/).

OkarinFaceGenerator.exe          -> the GUI
OkarinFaceGeneratorWorker.exe --run <script.py> [args]
                         -> one pipeline step (fit.py, portrait.py, export.py, library.py, ...),
                            run as that module's __main__; the GUI starts it with QProcess.
In the dev tree run_gui.bat / gui.py are used instead and steps run as plain scripts.
"""
import multiprocessing
import sys


def main():
    multiprocessing.freeze_support()  # library indexing uses process pools
    if len(sys.argv) > 2 and sys.argv[1] == '--run':
        import runpy
        from pathlib import Path
        if sys.stdout is not None:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)  # the GUI decodes utf-8
        script = sys.argv[2]
        sys.argv = [script] + sys.argv[3:]
        runpy.run_module(Path(script).stem, run_name='__main__', alter_sys=True)
    else:
        import gui
        gui.main()


if __name__ == '__main__':
    main()
