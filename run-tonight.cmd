@echo off
setlocal
cd /d "%~dp0"

set "TSUKI_EXE=%~dp0target\release\tsuki.exe"
if not exist "%TSUKI_EXE%" set "TSUKI_EXE=%~dp0tsuki.exe"
if not exist "%TSUKI_EXE%" (
    echo [tsuki] ERROR: tsuki.exe not found at %~dp0target\release\tsuki.exe or %~dp0tsuki.exe
    echo [tsuki] Run .\install.ps1 first to build Tsuki.
    exit /b 1
)

if not exist "reports" mkdir "reports"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmmss"') do set "STAMP=%%i"
set "LOGFILE=reports\sleep_%STAMP%.log"

echo [tsuki] Starting Pure-Rust Qwen4 overnight dream cycle (%STAMP%)
echo [tsuki] Logging to %LOGFILE%
powershell -NoProfile -Command "& '%TSUKI_EXE%' sleep --opsd --auto-promote --consolidate-skills %* 2>&1 | Tee-Object -FilePath '%LOGFILE%'; exit $LASTEXITCODE"
set "RC=%ERRORLEVEL%"
echo [tsuki] Sleep cycle exited with code %RC%. See %LOGFILE% and reports\
exit /b %RC%
