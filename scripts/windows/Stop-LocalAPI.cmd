@echo off
"%~dp0..\..\.venv\Scripts\python.exe" "%~dp0local_api.py" stop
if errorlevel 1 pause
