@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Synthetic drone clip generator

rem ---- checks: python + packages -------------------------------------------
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer. Then double-click this file again.
  goto :end
)
python -c "import cv2, numpy, yaml" >nul 2>nul
if errorlevel 1 (
  echo Some Python packages are missing. Run this once, then start again:
  echo.
  echo     pip install opencv-python numpy pyyaml
  goto :end
)

rem ---- settings (remembered paths) -----------------------------------------
set "SETTINGS=synth\local_settings.txt"
set "ASSETS=datasets\synth_assets"
set "PRACTICE="
set "IMAGES="
set "LASTOUT="
set "PYCUDA="
set "WEIGHTS="
if exist "%SETTINGS%" (
  for /f "usebackq tokens=1,* delims==" %%A in ("%SETTINGS%") do (
    if /i "%%A"=="ASSETS" set "ASSETS=%%B"
    if /i "%%A"=="PRACTICE" set "PRACTICE=%%B"
    if /i "%%A"=="IMAGES" set "IMAGES=%%B"
    if /i "%%A"=="LASTOUT" set "LASTOUT=%%B"
    if /i "%%A"=="PYCUDA" set "PYCUDA=%%B"
    if /i "%%A"=="WEIGHTS" set "WEIGHTS=%%B"
  )
)

set /a BAD=0
set /a WORKERS=%NUMBER_OF_PROCESSORS%-1
if %WORKERS% GTR 4 set WORKERS=4
if %WORKERS% LSS 1 set WORKERS=1

:menu
echo.
echo ================ Synthetic drone clips ================
echo   1) Make clips
echo   2) Make demo clips (8 clips, forest/city/mountains, shaky camera)
echo   3) Preview one clip live (window)
echo   4) Check labels of the last output
echo   5) Grade clips (score how good the last output is)
echo   6) Build assets (do this once)
echo   7) Download free background photos (once)
echo   8) Quit
echo.
set "CHOICE="
set /p "CHOICE=Choose 1-8: "
if "%CHOICE%"=="1" goto :make
if "%CHOICE%"=="2" goto :demo
if "%CHOICE%"=="3" goto :preview
if "%CHOICE%"=="4" goto :check
if "%CHOICE%"=="5" goto :grade
if "%CHOICE%"=="6" goto :assets
if "%CHOICE%"=="7" goto :photos
if "%CHOICE%"=="8" goto :end
set /a BAD+=1
if %BAD% GEQ 5 goto :end
echo Please type a number from 1 to 8.
goto :menu

:need_assets
if exist "%ASSETS%\crops.json" exit /b 0
echo.
echo No assets found in "%ASSETS%".
echo The generator needs cut-outs and backgrounds built from the practice clips first.
echo Choose 6 in the menu (only needed once), then try again.
exit /b 1

:make
call :need_assets
if errorlevel 1 goto :menu
set "PRESET="
set /p "PRESET=Preset (fara_like, moving_camera, demo, stress, n_drones) [fara_like]: "
if "%PRESET%"=="" set "PRESET=fara_like"
set "NCLIPS="
set /p "NCLIPS=Number of clips [5]: "
if "%NCLIPS%"=="" set "NCLIPS=5"
set "NDR="
set /p "NDR=How many drones? [preset default]: "
set "SETARGS="
if not "%NDR%"=="" set "SETARGS=--set n_drones=%NDR%"
call :stamp
set "OUT=runs\synth\%PRESET%_%STAMP%"
echo.
echo Making %NCLIPS% clip(s) with %WORKERS% worker(s) into %OUT% ...
python -m synth.generate --assets "%ASSETS%" --out "%OUT%" --preset "%PRESET%" --clips %NCLIPS% --workers %WORKERS% --seed 1 %SETARGS%
if errorlevel 1 (
  echo.
  echo Something went wrong, see the message above. See synth\README.md, section "Common errors".
  goto :menu
)
set "LASTOUT=%OUT%"
call :save
echo.
echo Finished. Open "%OUT%\clips\" and look into a clip's preview folder.
echo Tip: choose 4 to check the labels.
goto :menu

:demo
call :need_assets
if errorlevel 1 goto :menu
call :stamp
set "OUT=runs\synth\demo_%STAMP%"
echo.
echo Making 8 demo clips with %WORKERS% worker(s) into %OUT% ...
python -m synth.generate --assets "%ASSETS%" --out "%OUT%" --preset demo --clips 8 --workers %WORKERS% --seed 1
if errorlevel 1 (
  echo.
  echo Something went wrong, see the message above. See synth\README.md, section "Common errors".
  goto :menu
)
set "LASTOUT=%OUT%"
call :save
echo.
echo Checking the labels ...
python -m synth.check_labels "%OUT%"
if not errorlevel 1 echo All good. Contact sheet: %OUT%\labels_contact_sheet.jpg
echo Finished. Open "%OUT%\clips\".
goto :menu

:photos
echo.
echo Downloading free (CC0) background photos from Wikimedia Commons into "%ASSETS%\bg_photo" ...
python -m synth.fetch_backgrounds --out "%ASSETS%\bg_photo" --per-category 5
if errorlevel 1 (
  echo Download failed, see the message above. If it says 429, wait a minute and choose 7 again.
) else (
  echo Photos are ready. Licences and links: "%ASSETS%\bg_photo\SOURCES.md"
)
goto :menu

:preview
call :need_assets
if errorlevel 1 goto :menu
call :stamp
set "OUT=runs\synth\preview_%STAMP%"
echo.
echo A window opens. Keys: space = pause, n = step, q = quit.
python -m synth.generate --assets "%ASSETS%" --out "%OUT%" --preset fara_like --clips 1 --workers 1 --seed 1 --preview
set "LASTOUT=%OUT%"
call :save
goto :menu

:check
if "%LASTOUT%"=="" (
  echo No output yet. Choose 1 or 2 first.
  goto :menu
)
if not exist "%LASTOUT%\clips" (
  echo The last output "%LASTOUT%" was not found. Choose 1 first.
  goto :menu
)
python -m synth.check_labels "%LASTOUT%"
if not errorlevel 1 echo All good. Contact sheet: %LASTOUT%\labels_contact_sheet.jpg
goto :menu

:grade
if "%LASTOUT%"=="" (
  echo No output yet. Choose 1 or 2 first.
  goto :menu
)
if not exist "%LASTOUT%\clips" (
  echo The last output "%LASTOUT%" was not found. Choose 1 first.
  goto :menu
)
if "%PRACTICE%"=="" (
  set /p "PRACTICE=Folder with the practice clips (each sub-folder has video.mp4 and gt\gt.txt): "
  if not defined PRACTICE (
    echo No folder given. Nothing done.
    goto :menu
  )
  set "PRACTICE=!PRACTICE:"=!"
  if "!PRACTICE:~-1!"=="\" set "PRACTICE=!PRACTICE:~0,-1!"
  if not exist "!PRACTICE!\" (
    echo Folder "!PRACTICE!" does not exist. Nothing done.
    set "PRACTICE="
    goto :menu
  )
  call :save
)
rem a path ending in \ would swallow the closing quote and the next option
if "%PRACTICE:~-1%"=="\" set "PRACTICE=%PRACTICE:~0,-1%"
if "%PYCUDA%"=="" (
  echo The detector score needs a Python with torch + ultralytics installed.
  set /p "PYCUDA=Full path to that python.exe (Enter = skip the detector score): "
  if "!PYCUDA!"=="" set "PYCUDA=-"
  set "PYCUDA=!PYCUDA:"=!"
  call :save
)
set "GPY=python"
set "GARGS="
if not "%PYCUDA%"=="-" if exist "%PYCUDA%" (
  set "GPY=%PYCUDA%"
  if "%WEIGHTS%"=="" (
    set /p "WEIGHTS=Detector weights file (.pt, Enter = skip the detector score): "
    if "!WEIGHTS!"=="" set "WEIGHTS=-"
    set "WEIGHTS=!WEIGHTS:"=!"
    call :save
  )
  if not "!WEIGHTS!"=="-" if exist "!WEIGHTS!" set GARGS=--weights "!WEIGHTS!"
)
if "!GARGS!"=="" echo Detector score skipped (no Python with ultralytics or no weights).
echo.
echo Grading "%LASTOUT%" ... (about 10 seconds per clip)
"!GPY!" -m synth.grade_clips "%LASTOUT%" --real "%PRACTICE%" !GARGS! --out "%LASTOUT%\grades"
if errorlevel 1 (
  echo.
  echo Grading failed, see the message above. See synth\README.md, section "Grade your clips".
  goto :menu
)
echo.
echo Opening the report: "%LASTOUT%\grades\report.html"
start "" "%LASTOUT%\grades\report.html"
goto :menu

:assets
echo.
echo Building assets: cut-outs + backgrounds from the practice clips (takes several minutes).
if "%PRACTICE%"=="" (
  set /p "PRACTICE=Folder with the practice clips (each sub-folder has video.mp4 and gt\gt.txt): "
) else (
  set "TMP_IN="
  set /p "TMP_IN=Practice clips folder [%PRACTICE%]: "
  if not "!TMP_IN!"=="" set "PRACTICE=!TMP_IN!"
)
set "PRACTICE=%PRACTICE:"=%"
if not exist "%PRACTICE%" (
  echo Folder "%PRACTICE%" does not exist. Nothing done.
  set "PRACTICE="
  goto :menu
)
if "%IMAGES%"=="" (
  set /p "IMAGES=Folder with the fara training images (Enter = skip): "
) else (
  set "TMP_IN="
  set /p "TMP_IN=Fara images folder [%IMAGES%] (type - to skip): "
  if not "!TMP_IN!"=="" set "IMAGES=!TMP_IN!"
  if "!IMAGES!"=="-" set "IMAGES="
)
set "IMAGES=%IMAGES:"=%"
call :save
set "CLIPARGS="
if exist "%PRACTICE%\video.mp4" (
  set CLIPARGS="%PRACTICE%"
) else (
  for /d %%D in ("%PRACTICE%\*") do if exist "%%D\video.mp4" set CLIPARGS=!CLIPARGS! "%%D"
)
if "!CLIPARGS!"=="" (
  echo No practice clip with a video.mp4 found in "%PRACTICE%". Nothing done.
  goto :menu
)
set "IMGARGS="
if not "%IMAGES%"=="" (
  if exist "%IMAGES%\..\.images_cache.json" (
    set IMGARGS=--images "%IMAGES%" --cache "%IMAGES%\..\.images_cache.json"
  ) else (
    echo Note: "%IMAGES%\..\.images_cache.json" not found, so the fara images are skipped.
  )
)
python -m synth.prepare_assets --clips !CLIPARGS! !IMGARGS! --out "%ASSETS%"
if errorlevel 1 (
  echo Building assets failed, see the message above.
) else (
  echo Assets are ready in "%ASSETS%". You can now choose 1 or 2.
)
goto :menu

:stamp
for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%T"
if "%STAMP%"=="" set "STAMP=%RANDOM%"
exit /b 0

:save
rem delayed expansion below: a closing bracket in a path, e.g. "clips (1)", must not end the block
(
  echo ASSETS=!ASSETS!
  echo PRACTICE=!PRACTICE!
  echo IMAGES=!IMAGES!
  echo LASTOUT=!LASTOUT!
  echo PYCUDA=!PYCUDA!
  echo WEIGHTS=!WEIGHTS!
) > "%SETTINGS%"
exit /b 0

:end
echo.
pause
endlocal
