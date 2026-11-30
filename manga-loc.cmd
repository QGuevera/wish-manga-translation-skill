@echo off
setlocal
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set "SKILL_DIR=%~dp0"
set "CLI_PY="

if defined MANGA_LOC_PYTHON (
    if exist "%MANGA_LOC_PYTHON%" set "CLI_PY=%MANGA_LOC_PYTHON%"
)
if not defined CLI_PY (
    if exist "%SKILL_DIR%.venv\Scripts\python.exe" set "CLI_PY=%SKILL_DIR%.venv\Scripts\python.exe"
)
if not defined CLI_PY (
    if exist "%SKILL_DIR%.python_path" (
        set /p CLI_PY=<"%SKILL_DIR%.python_path"
    )
)
if defined CLI_PY (
    if not exist "%CLI_PY%" set "CLI_PY="
)

if defined CLI_PY goto :run_custom

where python >nul 2>nul
if %ERRORLEVEL%==0 goto :run_python

where py >nul 2>nul
if %ERRORLEVEL%==0 goto :run_py

echo [manga-loc] Python 3.10+ not found. Set MANGA_LOC_PYTHON or run `python scripts/manga_loc_cli.py setup`. >&2
exit /b 1

:run_custom
"%CLI_PY%" "%SKILL_DIR%scripts\manga_loc_cli.py" %*
exit /b %ERRORLEVEL%

:run_python
python "%SKILL_DIR%scripts\manga_loc_cli.py" %*
exit /b %ERRORLEVEL%

:run_py
py -3 "%SKILL_DIR%scripts\manga_loc_cli.py" %*
exit /b %ERRORLEVEL%
