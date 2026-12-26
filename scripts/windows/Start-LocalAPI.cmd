@echo off
"%~dp0..\..\.venv\Scripts\python.exe" "%~dp0local_api.py" serve
if errorlevel 1 pause
