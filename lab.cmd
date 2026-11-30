@echo off
setlocal
set "SIMLAB_RUNNER=%SIM_AUTO_PYTHON%"
if defined SIMLAB_RUNNER goto run
for /f "delims=" %%I in ('where.exe node.exe 2^>nul') do (
    if exist "%%~dpI..\..\python\python.exe" set "SIMLAB_RUNNER=%%~dpI..\..\python\python.exe"
)
if defined SIMLAB_RUNNER goto run
set "SIMLAB_RUNNER=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist "%SIMLAB_RUNNER%" goto run
where.exe py.exe >nul 2>nul
if not errorlevel 1 goto py
where.exe uv.exe >nul 2>nul
if not errorlevel 1 goto uv
set "SIMLAB_RUNNER=python.exe"
:run
"%SIMLAB_RUNNER%" "%~dp0launch.py" %*
exit /b %errorlevel%
:py
py.exe -3 "%~dp0launch.py" %*
exit /b %errorlevel%
:uv
uv.exe run --python 3.12 "%~dp0launch.py" %*
exit /b %errorlevel%
