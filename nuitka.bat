@echo off
SETLOCAL EnableDelayedExpansion

:: --- CONFIGURATION ---
:: Release / publish build: single onefile exe with splash screen.
:: Day-to-day iteration: use nuitka-dev.bat (standalone, no onefile packing).
:: Incremental RELEASE still takes ~10+ min for this app because of --onefile;
:: that is expected. Keep dist\main.build; only run nuitka-clean.bat after
:: major dependency changes if incremental builds misbehave.
::
:: Windows speed tips (often the largest free win):
:: - Exclude this repo's dist\ folder (or the whole repo) from Defender realtime scan.
:: - Build on a local SSD; avoid OneDrive-synced trees for dist\.
:: - Optional later: install ccache and point Nuitka at it for cold/partial rebuilds.
SET ENTRYSCRIPT=main.py
SET APPNAME=ComputerAgent
@REM SET MODEL_DIR=models
SET OUTPUT_DIR=dist
SET BUILD_LOG=build.log
SET BUILD_KIND=RELEASE

:: --- VERSION (bump persisted only after a successful build) ---
if not exist VERSION (
    echo 1.0.0.0> VERSION
)
set /p LAST_VERSION=<VERSION
set "LAST_VERSION=!LAST_VERSION: =!"
if "!LAST_VERSION!"=="" set "LAST_VERSION=1.0.0.0"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$v='!LAST_VERSION!'.Trim(); $p=$v.Split('.'); if($p.Length -lt 4){ $p=@('1','0','0','0') }; $p[3]=[string]([int]$p[3]+1); $p -join '.'"`) do set "APP_VERSION=%%I"
echo Last released version: !LAST_VERSION!
echo Building as version: !APP_VERSION!

:: --- CLEANUP ---
echo Stopping any running %APPNAME%.exe (required to replace dist\%APPNAME%.exe)...
taskkill /F /IM %APPNAME%.exe >nul 2>&1
timeout /t 1 /nobreak <nul >nul 2>&1

:: Keep %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build% (Nuitka cache under --output-dir).
echo Cleaning previous packaged output (keeping %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build%)...
if not exist %OUTPUT_DIR% mkdir %OUTPUT_DIR%
:: Archive previous exe as old version instead of deleting it.
if exist %OUTPUT_DIR%\%APPNAME%.exe (
    for /f %%I in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyyMMdd_HHmmss')"') do set "EXE_BACKUP_STAMP=%%I"
    set "EXE_BACKUP=%OUTPUT_DIR%\%APPNAME%_v!LAST_VERSION!_!EXE_BACKUP_STAMP!.exe"
    echo Keeping previous build as !EXE_BACKUP!
    move /Y "%OUTPUT_DIR%\%APPNAME%.exe" "!EXE_BACKUP!" >nul
)
if exist %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.dist% rd /s /q %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.dist%
if exist %OUTPUT_DIR%\%APPNAME%.dist rd /s /q %OUTPUT_DIR%\%APPNAME%.dist
if exist %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.onefile-build% rd /s /q %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.onefile-build%
if exist %OUTPUT_DIR%\%APPNAME%.onefile-build rd /s /q %OUTPUT_DIR%\%APPNAME%.onefile-build

:: --- RUN NUITKA ---
echo Starting Nuitka RELEASE build for %APPNAME%...
echo First/cold builds are still slow; later runs reuse %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build% when kept.

for /f %%I in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyy-MM-dd HH:mm:ss')"') do set "BUILD_START_WALL=%%I"
for /f %%I in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set "BUILD_START_EPOCH=%%I"

python -m nuitka ^
    --standalone ^
    --onefile ^
    --jobs=0 ^
    --lto=no ^
    --assume-yes-for-downloads ^
    --nofollow-import-to=pytest ^
    --nofollow-import-to=pytest.* ^
    --show-progress ^
    --output-dir=%OUTPUT_DIR% ^
    --output-filename=%APPNAME% ^
    --company-name=MySolopreneurLLC ^
    --product-name=%APPNAME% ^
    --file-version=%APP_VERSION% ^
    --product-version=%APP_VERSION% ^
    --windows-icon-from-ico=icon.ico ^
    --onefile-windows-splash-screen-image=splash.png ^
    --include-data-files=cua_mcp/read_screen_text/char_dict.json=cua_mcp/read_screen_text/char_dict.json ^
    --include-data-files=cua_mcp/read_screen_text/char_decode_dict.json=cua_mcp/read_screen_text/char_decode_dict.json ^
    --include-data-files=cua_mcp/read_screen_text/model_config.json=cua_mcp/read_screen_text/model_config.json ^
    --include-data-files=cua_mcp/read_screen_text/icon_map.json=cua_mcp/read_screen_text/icon_map.json ^
    --include-package-data=customtkinter ^
    --enable-plugin=tk-inter ^
    --windows-console-mode=disable ^
    %ENTRYSCRIPT%
set "BUILD_EXIT=!ERRORLEVEL!"

for /f %%I in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set "BUILD_END_EPOCH=%%I"
set /a BUILD_ELAPSED=!BUILD_END_EPOCH!-!BUILD_START_EPOCH!
if !BUILD_ELAPSED! LSS 0 set /a BUILD_ELAPSED=0
set /a BUILD_H=!BUILD_ELAPSED!/3600
set /a BUILD_M=(!BUILD_ELAPSED!%%3600)/60
set /a BUILD_S=!BUILD_ELAPSED!%%60
if !BUILD_H! LSS 10 set "BUILD_H=0!BUILD_H!"
if !BUILD_M! LSS 10 set "BUILD_M=0!BUILD_M!"
if !BUILD_S! LSS 10 set "BUILD_S=0!BUILD_S!"
set "BUILD_ELAPSED_FMT=!BUILD_H!:!BUILD_M!:!BUILD_S!"
if !BUILD_EXIT! EQU 0 (set "BUILD_STATUS=success") else (set "BUILD_STATUS=failed")
>>"%BUILD_LOG%" echo !BUILD_START_WALL!  %BUILD_KIND%  !BUILD_STATUS!  elapsed=!BUILD_ELAPSED_FMT! (!BUILD_ELAPSED!s)  exit=!BUILD_EXIT!  version=!APP_VERSION!
echo Elapsed: !BUILD_ELAPSED_FMT!  (appended to %BUILD_LOG%)

:: --- CHECK RESULT ---
if !BUILD_EXIT! EQU 0 (
    echo.
    echo ========================================
    echo Build Successful!
    echo Your executable is in: %OUTPUT_DIR%\%APPNAME%.exe
    echo Writing version log for !APP_VERSION!...
    python scripts/release_version_log.py --version !APP_VERSION!
    if errorlevel 1 (
        echo Warning: release_version_log.py failed; VERSION was not advanced.
        set "NOTIFY_MSG=Build succeeded but VERSION was not advanced.`nElapsed: !BUILD_ELAPSED_FMT!`nOutput: %OUTPUT_DIR%\%APPNAME%.exe"
        set "NOTIFY_ICON=Warning"
        set "NOTIFY_TITLE=%APPNAME% build - warning"
    ) else (
        echo Released version: !APP_VERSION!
        set "NOTIFY_MSG=Build Successful!`nVersion: !APP_VERSION!`nElapsed: !BUILD_ELAPSED_FMT!`nOutput: %OUTPUT_DIR%\%APPNAME%.exe"
        set "NOTIFY_ICON=Information"
        set "NOTIFY_TITLE=%APPNAME% build - done"
    )
    echo ========================================
) else (
    echo.
    echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    echo Build Failed with error code !BUILD_EXIT!
    echo VERSION left at !LAST_VERSION! ^(not advanced^)
    echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    set "NOTIFY_MSG=Build Failed with error code !BUILD_EXIT!`nVERSION left at !LAST_VERSION!`nElapsed: !BUILD_ELAPSED_FMT!"
    set "NOTIFY_ICON=Error"
    set "NOTIFY_TITLE=%APPNAME% build - failed"
)

:: Popup so you notice when a long RELEASE build finishes (even if the console is buried).
powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [void][System.Windows.Forms.MessageBox]::Show(\"!NOTIFY_MSG!\", \"!NOTIFY_TITLE!\", 'OK', '!NOTIFY_ICON!')"

pause
