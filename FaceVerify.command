#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv311/bin/python ]]; then
  echo "Environnement .venv311 introuvable. Vérifiez le dossier du projet."
  exit 1
fi
exec .venv311/bin/python -m streamlit run app/main.py \
  --server.address=127.0.0.1 --server.port=8501 --server.headless=false \
  --browser.serverAddress=127.0.0.1 --browser.gatherUsageStats=false
