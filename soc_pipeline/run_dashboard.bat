@echo off
rem Starts the SOC triage dashboard at http://localhost:8501 (close this window to stop it).
rem Settings are in .streamlit\config.toml next to this file.
cd /d "%~dp0"
if not defined PY set PY=python
start "" http://localhost:8501
"%PY%" -m streamlit run dashboard.py
