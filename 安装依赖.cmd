@echo off
chcp 936 >nul
cd /d "%~dp0"
title 安装依赖
echo ============================================
echo    安装运行所需依赖（只需运行一次）
echo ============================================
echo.
set "PY=C:\Users\asus\AppData\Local\Python\pythoncore-3.14-64\python.exe"
if not exist "%PY%" set "PY=python"
echo 正在使用的 Python: %PY%
echo.
echo 正在安装，请稍候（需要联网）...
echo.
"%PY%" -m pip install -r requirements-web.txt
echo.
echo ============================================
echo 安装完成！以后双击"启动网页.cmd"即可。
echo ============================================
pause
