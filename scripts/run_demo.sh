#!/usr/bin/env bash
# Один сценарий демонстрации. Не переводит модель в Production.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HOST_PROJECT_ROOT="$ROOT"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5001}"
PYTHON="${ROOT}/.venv/bin/python"

echo "1. Проверка файлов"
test -s data/splits/reference.csv
test -s data/splits/holdout.csv
test -s data/processed/current.csv

echo "2. Ветка без дрифта: PSI на текущей копии эталона"
"$PYTHON" src/pipeline/run_cycle.py \
  --reference data/splits/reference.csv \
  --current data/processed/current.csv \
  --output reports/drift

echo "3. Подготовка синтетического сдвига без записи в current.csv"
"$PYTHON" src/drift/simulate.py

echo "4. Состояние Flask, если сервис уже запущен"
curl -fsS http://127.0.0.1:8000/health || echo "Flask не запущен: поднимите MLflow и Flask по README"

echo "Готово. Полные прогоны Airflow описаны в README."
