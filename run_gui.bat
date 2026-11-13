@echo off
rem Okarin Face Generator: GUI runs on the global Python (PySide6); the pipeline uses .venv (MediaPipe).
cd /d "%~dp0"
where pythonw >nul 2>nul && (start "" pythonw gui.py) || (start "" python gui.py)
