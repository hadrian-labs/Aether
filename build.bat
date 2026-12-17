@echo off
setlocal EnableExtensions

rem --- 1. Locate MSVC x64 toolchain (skip if already in a VS x64 prompt) ---
where cl >nul 2>&1
if not errorlevel 1 goto :msvc_ok

set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq delims=" %%I in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        if exist "%%I\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%I\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if "%VCVARS%"=="" (
    for %%P in (
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    ) do (
        if exist %%P (
            set "VCVARS=%%~P"
            goto :found_vs
        )
    )
)
if "%VCVARS%"=="" (
    echo [Aether] ERROR: Visual Studio C++ x64 Build Tools ^(vcvars64.bat^) not found.
    echo [Aether] Install Visual Studio 2022+ with "Desktop development with C++".
    exit /b 1
)
:found_vs
call "%VCVARS%"
if errorlevel 1 exit /b %errorlevel%
:msvc_ok

rem --- 2. Locate CUDA Toolkit 13.x (prefer bin\x64 ahead of bin) ---
set "CUDA_BIN_X64="
if defined CUDA_PATH (
    if exist "%CUDA_PATH%\bin\x64\nvcc.exe" (
        set "CUDA_BIN_X64=%CUDA_PATH%\bin\x64"
        set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
    ) else if exist "%CUDA_PATH%\bin\nvcc.exe" (
        set "CUDA_BIN_X64=%CUDA_PATH%\bin"
        set "PATH=%CUDA_PATH%\bin;%PATH%"
    )
)
where nvcc >nul 2>&1
if errorlevel 1 (
    for %%C in ("13.9" "13.8" "13.7" "13.6" "13.5" "13.4" "13.3" "13.2" "13.1" "13.0") do (
        if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin\x64\nvcc.exe" (
            set "CUDA_BIN_X64=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin\x64"
            set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin;%PATH%"
            goto :cuda_ok
        ) else if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin\nvcc.exe" (
            set "CUDA_BIN_X64=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin"
            set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%%~C\bin;%PATH%"
            goto :cuda_ok
        )
    )
)
:cuda_ok

rem --- 3. Tool preflight checks ---
where nvcc >nul 2>&1
if errorlevel 1 (
    echo [Aether] ERROR: nvcc not found. Install NVIDIA CUDA Toolkit 13.0+ ^(Blackwell sm_120^).
    exit /b 1
)
where cmake >nul 2>&1
if errorlevel 1 (
    echo [Aether] ERROR: cmake not found on PATH. Install CMake 3.24+ or enable the VS CMake component.
    exit /b 1
)
where ninja >nul 2>&1
if errorlevel 1 (
    if defined VSINSTALLDIR (
        if exist "%VSINSTALLDIR%Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" (
            set "PATH=%VSINSTALLDIR%Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
        )
    )
)
where ninja >nul 2>&1
if errorlevel 1 (
    echo [Aether] ERROR: ninja not found on PATH. Install Ninja ^(winget install Ninja-build.Ninja^) or enable VS CMake tools.
    exit /b 1
)

rem --- 4. Configure (re-run CMake whenever build is fresh or AETHER_MODELS changed) ---
set "MODELS=%AETHER_MODELS%"
if "%MODELS%"=="" set "MODELS=qwen4exp;inkling2;deepseek41"

set "NEED_CFG=0"
if not exist "%~dp0build\build.ninja" set "NEED_CFG=1"
if defined AETHER_MODELS set "NEED_CFG=1"

if "%NEED_CFG%"=="1" (
    cmake -S "%~dp0." -B "%~dp0build" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_CUDA_ARCHITECTURES=120 ^
      -DAETHER_MODELS="%MODELS%" ^
      -DBUILD_TESTING=OFF
    if errorlevel 1 exit /b %errorlevel%
)

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=aether"

cmake --build "%~dp0build" --target %TARGET% -j
if errorlevel 1 exit /b %errorlevel%

if /I "%TARGET%"=="aether" (
    if exist "%~dp0bin\aether.exe" (
        echo [Aether] Build complete: %~dp0bin\aether.exe
        "%~dp0bin\aether.exe" --version
        if errorlevel 1 (
            echo [Aether] WARNING: bin\aether.exe failed to start; ensure "%CUDA_BIN_X64%" is on your system PATH.
        )
    )
) else (
    echo [Aether] Build complete ^(target: %TARGET%^).
)
exit /b 0
