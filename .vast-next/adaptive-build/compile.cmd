@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
nvcc --use-local-env -allow-unsupported-compiler --compiler-options=/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH -D_VARIADIC_MAX=10 --std=c++17 -O3 -arch=sm_86 --maxrregcount=128 -I.vast-next/inside_fold_schedule -I. -c training/shd/%1.cu -o .vast-next/adaptive-build/%1.obj
exit /b %errorlevel%
