@echo off
setlocal enableextensions
REM Recheck area values for selected components without changing source CSVs.
cd /d "%~dp0"
call "%~dp0resolve_python.bat"
if errorlevel 1 exit /b 1
"%PYTHON_EXE%" -m app.tools.component_area_statistics %*
set "STATISTICS_EXIT=%ERRORLEVEL%"
if not "%STATISTICS_EXIT%"=="0" pause
exit /b %STATISTICS_EXIT%
