@echo off
REM ===========================================================================
REM  run_all.bat -- One-click verification for Windows
REM ===========================================================================
REM
REM  WHAT THIS DOES
REM    1. Locates a usable Python 3 interpreter (py launcher, python, python3).
REM    2. Runs run_all.py, which executes all eight verification checks and
REM       writes logs\verification_log.txt and logs\summary.json.
REM    3. Prints a clear PASS/FAIL banner.
REM    4. Offers to open the log and the visual dashboard.
REM
REM  HOW TO USE
REM    Double-click this file in Explorer, or run it from a terminal:
REM        run_all.bat            normal run, pauses at the end
REM        run_all.bat --quiet    no prompts, no pause (for CI / scripting)
REM
REM  REQUIREMENTS
REM    Python 3.8 or newer. No third-party packages.
REM
REM  EXIT CODES
REM    0  all checks passed
REM    1  at least one check failed
REM    2  no Python interpreter found
REM ===========================================================================

setlocal enabledelayedexpansion
chcp 65001 >nul 2>&1

REM --- Always work from the directory containing this script -----------------
cd /d "%~dp0"

REM --- Detect the --quiet flag ----------------------------------------------
set "QUIET=0"
if /i "%~1"=="--quiet" set "QUIET=1"
if /i "%~1"=="-q"      set "QUIET=1"

echo.
echo  ==========================================================================
echo   TRIPLICITY -- Exact Verification Suite
echo   A homogeneity obstruction to deriving the number of fermion generations
echo  ==========================================================================
echo.

REM ---------------------------------------------------------------------------
REM  Step 1: find Python
REM ---------------------------------------------------------------------------
set "PYEXE="

REM The Windows launcher is the most reliable option when several versions
REM are installed; -3 forces Python 3.
py -3 -c "import sys" >nul 2>&1
if !errorlevel! equ 0 (
    set "PYEXE=py -3"
    goto :found_python
)

python -c "import sys" >nul 2>&1
if !errorlevel! equ 0 (
    set "PYEXE=python"
    goto :found_python
)

python3 -c "import sys" >nul 2>&1
if !errorlevel! equ 0 (
    set "PYEXE=python3"
    goto :found_python
)

echo  [ERROR] No Python 3 interpreter was found on this system.
echo.
echo  Please install Python 3.8 or newer from https://www.python.org/downloads/
echo  and make sure "Add Python to PATH" is ticked during installation.
echo.
if "%QUIET%"=="0" pause
exit /b 2

:found_python
echo  Interpreter : %PYEXE%
for /f "delims=" %%v in ('%PYEXE% -c "import sys;print(sys.version.split()[0])"') do set "PYVER=%%v"
echo  Version     : %PYVER%
echo  Arithmetic  : exact integer / rational only (no floating point)
echo  Dependencies: Python standard library only
echo.
echo  --------------------------------------------------------------------------
echo.

REM ---------------------------------------------------------------------------
REM  Step 2: run the verification suite
REM ---------------------------------------------------------------------------
%PYEXE% run_all.py
set "RC=%errorlevel%"

echo.
echo  --------------------------------------------------------------------------
echo.

REM ---------------------------------------------------------------------------
REM  Step 3: banner reflecting the real exit code
REM ---------------------------------------------------------------------------
if "%RC%"=="0" (
    echo   ######   #####   ######   ######
    echo   ##   ## ##   ## ##   ## ##   ##
    echo   ######  ####### ######  ######
    echo   ##      ##   ## ##   ## ##   ##
    echo   ##      ##   ## ######   ######
    echo.
    echo   ALL 8 CHECKS PASSED -- every quantitative claim reproduced exactly.
) else (
    echo   #######  #####   ###### ##
    echo   ##      ##   ##    ##   ##
    echo   #####   #######    ##   ##
    echo   ##      ##   ##    ##   ##
    echo   ##      ##   ##  ###### ######
    echo.
    echo   ONE OR MORE CHECKS FAILED -- see the log for details.
)

echo.
echo   Full log : %CD%\logs\verification_log.txt
echo   Summary  : %CD%\logs\summary.json
echo   Dashboard: %CD%\dashboard.html
echo.

REM ---------------------------------------------------------------------------
REM  Step 4: optional opening of artefacts (skipped in quiet mode)
REM ---------------------------------------------------------------------------
if "%QUIET%"=="1" goto :finish

if exist "logs\verification_log.txt" (
    set /p "OPENLOG= Open the verification log now? [Y/N] "
    if /i "!OPENLOG!"=="Y" start "" notepad "logs\verification_log.txt"
)

if exist "dashboard.html" (
    set /p "OPENDASH= Open the visual dashboard in your browser? [Y/N] "
    if /i "!OPENDASH!"=="Y" start "" "dashboard.html"
)

:finish
echo.
if "%QUIET%"=="0" (
    echo  Press any key to close this window.
    pause >nul
)

endlocal & exit /b %RC%
