@echo off
chcp 65001 > nul
setlocal

echo =======================================================================
echo ==                                                                   ==
echo ==                    正在启动 CosyVoice API                         ==
echo ==            (首次启动时加载模型较慢，请耐心等待)                   ==
echo ==                                                                   ==
echo =======================================================================
echo.

REM --- 切换到脚本所在目录 ---
cd /d "%~dp0"

REM --- 设置隔离的 Python 环境 ---
SET PYTHON_PATH=%cd%\Python310
SET PYTHONHOME=
SET PYTHONPATH=
SET PYTHON_EXECUTABLE=%PYTHON_PATH%\python.exe
SET PATH=%PYTHON_PATH%;%PYTHON_PATH%\Scripts;%PATH%

echo [INFO] 使用 Python 环境: %PYTHON_EXECUTABLE%
echo.
echo [INFO] 正在启动 API 服务，请稍候...
echo.

REM --- 运行 API ---
"%PYTHON_EXECUTABLE%" api.py --port 8000

echo.
echo 程序已退出。按任意键关闭此窗口。
pause > nul
endlocal
