@echo off
rem Runs Parts A, B and C (plus the clustering evaluation), Part D (MITRE mapping), Part F (severity classifier) and Part E (RAG analyst cards) of the SOC triage pipeline in order; stops at the first failure.
cd /d "%~dp0"
if not defined PY set PY=python

"%PY%" part_a_prepare.py || exit /b 1
"%PY%" part_b_embed.py || exit /b 1
"%PY%" part_c_cluster.py || exit /b 1
"%PY%" part_c_evaluate.py || exit /b 1
rem saves the HDBSCAN model (same labels) for Upload & Analyze
"%PY%" part_c_save_model.py || exit /b 1
"%PY%" part_d_mitre.py || exit /b 1
rem Part F trains 8 x 3 tree models plus logistic regression: about 25-40 minutes
"%PY%" part_f_severity.py || exit /b 1
"%PY%" part_f_final_model.py || exit /b 1
rem Part E needs the Ollama app running (cached cards make re-runs fast)
"%PY%" part_e_rag.py || exit /b 1
echo Pipeline finished. Outputs are in ..\soc_outputs
