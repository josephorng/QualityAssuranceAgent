@echo off
SETLOCAL EnableDelayedExpansion

:: --- CONFIGURATION ---
:: Release / publish build: single onefile exe with splash screen.
:: Output name: ComputerAgent_v{version}_{yyyyMMdd_HHmmss}.exe
:: Day-to-day iteration: use nuitka-dev.bat (standalone, no onefile packing).
:: RELEASE always wipes dist\main.build and passes --remove-output.
:: Stale/parallel C trees cause AssertionError on module.*.c (Nuitka refuses
:: to overwrite). Expect a cold compile each RELEASE (~10+ min).
::
:: Windows speed tips:
:: - Exclude this repo's dist\ folder from Defender realtime scan.
:: - Build on a local SSD; avoid OneDrive-synced trees for dist\.
:: - ONLY one nuitka.bat at a time (atomic lock dir below).
SET ENTRYSCRIPT=main.py
SET APPNAME=ComputerAgent
@REM SET MODEL_DIR=models
SET OUTPUT_DIR=dist
SET BUILD_LOG=build.log
SET BUILD_KIND=RELEASE
SET "NUITKA_LOCK_DIR=%OUTPUT_DIR%\.nuitka_release.lock.dir"

:: --- VERSION (bump persisted only after a successful build) ---
if not exist VERSION (
    echo 1.0.0.0> VERSION
)
set /p LAST_VERSION=<VERSION
set "LAST_VERSION=!LAST_VERSION: =!"
if "!LAST_VERSION!"=="" set "LAST_VERSION=1.0.0.0"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$v='!LAST_VERSION!'.Trim(); $p=$v.Split('.'); if($p.Length -lt 4){ $p=@('1','0','0','0') }; $p[3]=[string]([int]$p[3]+1); $p -join '.'"`) do set "APP_VERSION=%%I"
for /f %%I in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyyMMdd_HHmmss')"') do set "BUILD_EXE_STAMP=%%I"
set "OUTPUT_EXE_STEM=%APPNAME%_v!APP_VERSION!_!BUILD_EXE_STAMP!"
set "OUTPUT_EXE=!OUTPUT_EXE_STEM!.exe"
set "LATEST_EXE_NAME="
set "LATEST_EXE_VERSION="
for /f "usebackq tokens=1* delims=|" %%A in (`powershell -NoProfile -Command "$exes=@(Get-ChildItem -LiteralPath '%OUTPUT_DIR%' -Filter '%APPNAME%*.exe' -File -ErrorAction SilentlyContinue | Where-Object { $_.Name -eq '%APPNAME%.exe' -or $_.Name -like '%APPNAME%_v*.exe' } | Sort-Object LastWriteTime -Descending); if($exes.Count -eq 0){ return }; $exe=$exes[0]; $v=[Diagnostics.FileVersionInfo]::GetVersionInfo($exe.FullName).FileVersion; if([string]::IsNullOrWhiteSpace($v)){ $v='' } else { $v=$v.Trim() }; Write-Output ($exe.Name + '|' + $v)"`) do (
    set "LATEST_EXE_NAME=%%A"
    set "LATEST_EXE_VERSION=%%B"
)
echo Last released version: !LAST_VERSION!
if "!LATEST_EXE_NAME!"=="" (
    echo Latest build exe: ^(none^)
    echo Latest build exe version: ^(none^)
) else (
    echo Latest build exe: %OUTPUT_DIR%\!LATEST_EXE_NAME!
    if "!LATEST_EXE_VERSION!"=="" (
        echo Latest build exe version: ^(unknown^)
    ) else (
        echo Latest build exe version: !LATEST_EXE_VERSION!
    )
)
echo Building as version: !APP_VERSION!
echo Building exe as: %OUTPUT_DIR%\!OUTPUT_EXE!

if not exist %OUTPUT_DIR% mkdir %OUTPUT_DIR%

:: Atomic lock: mkdir fails if another RELEASE holds the lock dir.
:: Stale lock (dir left behind after a killed bat) is cleared when no Nuitka is alive.
mkdir "%NUITKA_LOCK_DIR%" 2>nul
if errorlevel 1 (
    set "NUITKA_RUNNING=0"
    for /f %%I in ('powershell -NoProfile -Command "$n=@(Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.CommandLine -match 'nuitka|scons\.py' }).Count; Write-Output $n"') do set "NUITKA_RUNNING=%%I"
    if not "!NUITKA_RUNNING!"=="0" (
        echo.
        echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        echo Another Nuitka RELEASE holds the lock and is running.
        echo Do not start a second nuitka.bat.
        echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        set "NOTIFY_MSG=Nuitka already running — refused second build."
        set "NOTIFY_ICON=Warning"
        set "NOTIFY_TITLE=%APPNAME% build - refused"
        powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [void][System.Windows.Forms.MessageBox]::Show(\"!NOTIFY_MSG!\", \"!NOTIFY_TITLE!\", 'OK', '!NOTIFY_ICON!')"
        pause
        exit /b 1
    )
    echo Removing stale lock dir ^(no Nuitka process running^)...
    rd /s /q "%NUITKA_LOCK_DIR%" >nul 2>&1
    mkdir "%NUITKA_LOCK_DIR%" 2>nul
    if errorlevel 1 (
        echo Failed to recreate lock dir %NUITKA_LOCK_DIR%
        pause
        exit /b 1
    )
)

:: --- CLEANUP ---
echo Stopping any running %APPNAME% processes...
powershell -NoProfile -Command "Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -eq '%APPNAME%' -or $_.ProcessName -like '%APPNAME%_v*' } | Stop-Process -Force -ErrorAction SilentlyContinue"

echo Stopping leftover Nuitka/scons/cl workers from prior failed builds...
powershell -NoProfile -Command "Get-Process cl -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.CommandLine -match 'nuitka|scons\\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Start-Sleep -Seconds 2"
timeout /t 1 /nobreak <nul >nul 2>&1

:: Give a leftover generic ComputerAgent.exe a versioned name.
if exist "%OUTPUT_DIR%\%APPNAME%.exe" (
    set "EXE_BACKUP_VERSION=!LAST_VERSION!"
    if not "!LATEST_EXE_VERSION!"=="" if /I "!LATEST_EXE_NAME!"=="%APPNAME%.exe" set "EXE_BACKUP_VERSION=!LATEST_EXE_VERSION!"
    set "EXE_BACKUP=%OUTPUT_DIR%\%APPNAME%_v!EXE_BACKUP_VERSION!_!BUILD_EXE_STAMP!.exe"
    if exist "!EXE_BACKUP!" (
        for /f %%I in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyyMMdd_HHmmss')"') do set "EXE_BACKUP_STAMP=%%I"
        set "EXE_BACKUP=%OUTPUT_DIR%\%APPNAME%_v!EXE_BACKUP_VERSION!_!EXE_BACKUP_STAMP!.exe"
    )
    echo Keeping previous build as !EXE_BACKUP!
    move /Y "%OUTPUT_DIR%\%APPNAME%.exe" "!EXE_BACKUP!" >nul
)

echo Wiping prior Nuitka output trees...
if exist %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build% rd /s /q %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build%
if exist %OUTPUT_DIR%\%APPNAME%.build rd /s /q %OUTPUT_DIR%\%APPNAME%.build
if exist %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.dist% rd /s /q %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.dist%
if exist %OUTPUT_DIR%\%APPNAME%.dist rd /s /q %OUTPUT_DIR%\%APPNAME%.dist
if exist %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.onefile-build% rd /s /q %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.onefile-build%
if exist %OUTPUT_DIR%\%APPNAME%.onefile-build rd /s /q %OUTPUT_DIR%\%APPNAME%.onefile-build
if exist %OUTPUT_DIR%\.nuitka_release.lock del /F /Q %OUTPUT_DIR%\.nuitka_release.lock >nul 2>&1

if exist %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build% (
    echo Failed to remove %OUTPUT_DIR%\%ENTRYSCRIPT:.py=.build% — close Explorer/AV locks and retry.
    rd /s /q "%NUITKA_LOCK_DIR%" >nul 2>&1
    pause
    exit /b 1
)

:: --- RUN NUITKA ---
echo Starting Nuitka RELEASE build for !OUTPUT_EXE!...
echo Cold compile with --remove-output; expect a long run.
echo ONLY run one nuitka.bat at a time.

for /f %%I in ('powershell -NoProfile -Command "(Get-Date).ToString('yyyy-MM-dd HH:mm:ss')"') do set "BUILD_START_WALL=%%I"
for /f %%I in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set "BUILD_START_EPOCH=%%I"

python -m nuitka ^
    --standalone ^
    --onefile ^
    --remove-output ^
    --jobs=0 ^
    --lto=no ^
    --assume-yes-for-downloads ^
    --nofollow-import-to=pytest ^
    --nofollow-import-to=pytest.* ^
    --show-progress ^
    --output-dir=%OUTPUT_DIR% ^
    --output-filename=!OUTPUT_EXE_STEM! ^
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
>>"%BUILD_LOG%" echo !BUILD_START_WALL!  %BUILD_KIND%  !BUILD_STATUS!  elapsed=!BUILD_ELAPSED_FMT! (!BUILD_ELAPSED!s)  exit=!BUILD_EXIT!  version=!APP_VERSION!  exe=!OUTPUT_EXE!
echo Elapsed: !BUILD_ELAPSED_FMT!  (appended to %BUILD_LOG%)

:: --- CHECK RESULT ---
if !BUILD_EXIT! EQU 0 (
    set "BUILT_EXE_VERSION="
    if exist "%OUTPUT_DIR%\!OUTPUT_EXE!" (
        for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "$p = (Resolve-Path -LiteralPath '%OUTPUT_DIR%\!OUTPUT_EXE!').Path; $v = [Diagnostics.FileVersionInfo]::GetVersionInfo($p).FileVersion; if ([string]::IsNullOrWhiteSpace($v)) { '' } else { $v.Trim() }"`) do set "BUILT_EXE_VERSION=%%I"
    )
    if "!BUILT_EXE_VERSION!"=="" set "BUILT_EXE_VERSION=!APP_VERSION!"
    echo.
    echo ========================================
    echo Build Successful!
    echo Your executable is in: %OUTPUT_DIR%\!OUTPUT_EXE!
    echo Latest build exe version: !BUILT_EXE_VERSION!
    echo Writing version log for !APP_VERSION!...
    python scripts/release_version_log.py --version !APP_VERSION!
    if errorlevel 1 (
        echo Warning: release_version_log.py failed; VERSION was not advanced.
        set "NOTIFY_MSG=Build succeeded but VERSION was not advanced.`nLatest build exe version: !BUILT_EXE_VERSION!`nElapsed: !BUILD_ELAPSED_FMT!`nOutput: %OUTPUT_DIR%\!OUTPUT_EXE!"
        set "NOTIFY_ICON=Warning"
        set "NOTIFY_TITLE=%APPNAME% build - warning"
    ) else (
        echo Released version: !APP_VERSION!
        set "NOTIFY_MSG=Build Successful!`nVersion: !APP_VERSION!`nLatest build exe version: !BUILT_EXE_VERSION!`nElapsed: !BUILD_ELAPSED_FMT!`nOutput: %OUTPUT_DIR%\!OUTPUT_EXE!"
        set "NOTIFY_ICON=Information"
        set "NOTIFY_TITLE=%APPNAME% build - done"
    )
    echo ========================================
) else (
    if exist "%OUTPUT_DIR%\!OUTPUT_EXE!" del /F /Q "%OUTPUT_DIR%\!OUTPUT_EXE!" >nul 2>&1
    echo.
    echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    echo Build Failed with error code !BUILD_EXIT!
    echo VERSION left at !LAST_VERSION! ^(not advanced^)
    if not "!LATEST_EXE_VERSION!"=="" echo Latest build exe version: !LATEST_EXE_VERSION!
    echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    set "NOTIFY_MSG=Build Failed with error code !BUILD_EXIT!`nVERSION left at !LAST_VERSION!"
    if not "!LATEST_EXE_VERSION!"=="" set "NOTIFY_MSG=!NOTIFY_MSG!`nLatest build exe version: !LATEST_EXE_VERSION!"
    set "NOTIFY_MSG=!NOTIFY_MSG!`nElapsed: !BUILD_ELAPSED_FMT!"
    set "NOTIFY_ICON=Error"
    set "NOTIFY_TITLE=%APPNAME% build - failed"
)

rd /s /q "%NUITKA_LOCK_DIR%" >nul 2>&1

powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [void][System.Windows.Forms.MessageBox]::Show(\"!NOTIFY_MSG!\", \"!NOTIFY_TITLE!\", 'OK', '!NOTIFY_ICON!')"

pause
