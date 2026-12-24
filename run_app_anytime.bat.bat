@echo off
rem Same as run_app.bat, but the sign language page stays open at any time of day (for testing and demos).
cd /d "%~dp0"
call venv\Scripts\activate
set SIGN_ALWAYS_ON=1
streamlit run app.py
