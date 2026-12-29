@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
for %%G in (.) do @cd /d %%~sG
set VSLANG=1033
nvcc -v --keep --keep-dir .vast-next/beam-cuda-check --use-local-env -allow-unsupported-compiler -std=c++17 -O2 -arch=sm_86 --maxrregcount=128 -c training/shd/shd_full_cuda.cu -o .vast-next/beam-cuda-check/shd_full_cuda.obj
exit /b %errorlevel%
