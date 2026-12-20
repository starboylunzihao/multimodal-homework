@echo off
chcp 936 >nul
cd /d "%~dp0"
title NumPy CLIP 图文检索
echo ============================================
echo    NumPy CLIP 图文检索 - 正在启动
echo ============================================
echo.
set "PY=C:\Users\asus\AppData\Local\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY%" set "PY=python"
echo 正在启动服务，浏览器会自动打开...
echo 网址: http://127.0.0.1:8765
echo.
echo 停止服务：点网页右上角"停止服务"，或在此窗口按 Ctrl+C
echo ============================================
echo.
"%PY%" -B web_app.py
echo.
echo 服务已停止。
pause
