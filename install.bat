@echo off
title Local AI setup
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
pause
