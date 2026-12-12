#!/usr/bin/env bash
# Usage:  ./run_project.sh          -> create venv (first time) and launch the app
#         ./run_project.sh train    -> retrain the model from data/household_power_consumption.txt
#         ./run_project.sh test     -> run the test suite
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
case "${1:-app}" in
  train) .venv/bin/python -m src.model_training ;;
  test)  .venv/bin/python -m tests.test_smartenergy ;;
  *)     .venv/bin/streamlit run app.py ;;
esac
