@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++17 /EHsc /I"%CUDA_PATH_V12_5%\include" /Fo"%~dp0regional_grad_rounding.obj" /Fe"%~dp0regional_grad_rounding.exe" "%~dp0regional_grad_rounding.cpp"
if errorlevel 1 exit /b %errorlevel%
"%~dp0regional_grad_rounding.exe"
