@echo off
rem Lets `telemon status` (etc.) run from any terminal once this folder is on PATH.
python "%~dp0telemon.py" %*
