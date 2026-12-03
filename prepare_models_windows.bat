@echo off
setlocal
title Offline FaceSwap - Prepare local AI models

REM Run this file from the app repository on Windows.
REM Model files are downloaded to a local folder and are never uploaded by this script.

set "ROOT=%~dp0"
set "MODELS=%ROOT%model-files"
set "REPO=%MODELS%\ReSwapper"

where curl.exe >nul 2>nul
if errorlevel 1 (
  echo ERROR: Windows curl.exe was not found.
  pause
  exit /b 1
)

where py.exe >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python Launcher was not found. Install Python 3.11 first.
  pause
  exit /b 1
)

where git.exe >nul 2>nul
if errorlevel 1 (
  echo ERROR: Git was not found. Install Git for Windows first.
  pause
  exit /b 1
)

if not exist "%MODELS%" mkdir "%MODELS%"
cd /d "%MODELS%"

echo.
echo This downloads approximately 730 MB of model files.
echo The model repository is labelled AGPL-3.0. Review its terms before redistribution.
echo Your personal photos and videos are NOT used by this preparation script.
echo.

if not exist "reswapper-1019500.onnx" (
  echo Downloading face-swap generator (about 554 MB)...
  curl.exe -fL --retry 3 --retry-delay 3 -o "reswapper-1019500.onnx" "https://huggingface.co/somanchiu/reswapper/resolve/main/reswapper-1019500.onnx"
  if errorlevel 1 goto :download_error
) else (
  echo Generator file already exists; skipping.
)

if not exist "arcface_w600k_r50.pth" (
  echo Downloading ArcFace checkpoint (about 175 MB)...
  curl.exe -fL --retry 3 --retry-delay 3 -o "arcface_w600k_r50.pth" "https://huggingface.co/somanchiu/reswapper/resolve/main/arcface_w600k_r50.pth"
  if errorlevel 1 goto :download_error
) else (
  echo ArcFace checkpoint already exists; skipping.
)

if not exist "emap.npy" (
  echo Downloading matching EMAP matrix...
  curl.exe -fL --retry 3 --retry-delay 3 -o "emap.npy" "https://raw.githubusercontent.com/somanchiu/ReSwapper/main/emap.npy"
  if errorlevel 1 goto :download_error
) else (
  echo EMAP file already exists; skipping.
)

if not exist "%REPO%\iresnet.py" (
  echo Downloading official ReSwapper source...
  git clone --depth 1 "https://github.com/somanchiu/ReSwapper.git" "%REPO%"
  if errorlevel 1 goto :download_error
) else (
  echo ReSwapper source already exists; skipping.
)

if not exist "%MODELS%\venv\Scripts\python.exe" (
  echo Creating Python 3.11 environment...
  py -3.11 -m venv "%MODELS%\venv"
  if errorlevel 1 (
    echo ERROR: Python 3.11 is required. Install Python 3.11 and run this file again.
    pause
    exit /b 1
  )
)

echo.
echo Installing CPU conversion tools. This can take several minutes...
"%MODELS%\venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :python_error
"%MODELS%\venv\Scripts\python.exe" -m pip install "torch==2.5.1" "onnx==1.17.0"
if errorlevel 1 goto :python_error

echo.
echo Converting ArcFace checkpoint to ONNX...
"%MODELS%\venv\Scripts\python.exe" "%ROOT%tools\export_arcface_onnx.py" "%MODELS%\arcface_w600k_r50.pth" "%MODELS%\arcface.onnx" --source-root "%REPO%"
if errorlevel 1 goto :python_error

echo.
echo Checking required files...
if not exist "%MODELS%\reswapper-1019500.onnx" goto :missing_error
if not exist "%MODELS%\arcface.onnx" goto :missing_error
if not exist "%MODELS%\emap.npy" goto :missing_error

echo.
echo SUCCESS: The three files needed by the Android app are ready:
echo   %MODELS%\reswapper-1019500.onnx
echo   %MODELS%\arcface.onnx
echo   %MODELS%\emap.npy
echo.
echo Next: transfer these three files to your phone and import them in Offline FaceSwap.
echo Do not transfer the .pth checkpoint; the app needs arcface.onnx.
pause
exit /b 0

:download_error
echo.
echo ERROR: A download or Git operation failed. Check your internet connection and free disk space, then run this file again.
pause
exit /b 1

:python_error
echo.
echo ERROR: Python setup or ArcFace conversion failed. Keep the error message and report it before continuing.
pause
exit /b 1

:missing_error
echo.
echo ERROR: One or more required output files are missing.
pause
exit /b 1
