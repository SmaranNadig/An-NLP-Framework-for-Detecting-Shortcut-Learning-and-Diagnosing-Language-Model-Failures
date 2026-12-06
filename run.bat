@echo off
REM Benchmark Forensics - start the dashboard.
REM Double-click this file, then use the browser tab it opens (http://127.0.0.1:8000).
REM Close this window (or press Ctrl+C) to stop the server.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating Python environment and installing packages - first run only, takes a few minutes...
  py -3.11 -m venv .venv || goto :fail
  ".venv\Scripts\python.exe" -m pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cu126 || goto :fail
  ".venv\Scripts\python.exe" -m pip install -e ".[dev]" || goto :fail
  ".venv\Scripts\python.exe" -m spacy download en_core_web_sm || goto :fail
  echo [setup] Note: the Playground needs the models - run "python scripts\download_models.py" once (about 11 GB).
)

if not exist "frontend\dist\index.html" (
  echo [setup] Building the website - first run only...
  pushd frontend
  call npm install || goto :fail
  call npm run build || goto :fail
  popd
)

echo Starting Benchmark Forensics on http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
".venv\Scripts\python.exe" -m uvicorn backend.app.main:app --port 8000
goto :eof

:fail
echo.
echo Setup failed. Check that Python 3.11 and Node.js are installed, then try again.
pause
