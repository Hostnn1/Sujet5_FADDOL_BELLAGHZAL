@echo off
cd /d "%~dp0"
".venv311\Scripts\python.exe" -m streamlit run app/main.py --server.address=127.0.0.1 --server.port=8501 --server.headless=false --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false
if errorlevel 1 pause
