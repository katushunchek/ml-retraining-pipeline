# Статус проекта

Обновлено 21 декабря 2026, macOS ARM64.

## Сделано

- Резервная копия: `backups/ml-retraining-pipeline-prechange-20261221-070531.tar.gz`, SHA256 `b3f486bc10030566acd1454c26b54cb9ca865b0e4a51417845f1b84cb31b6625`.
- Исходный `mlflow/mlflow.db` не менялся, хеш `a3b3ff790cba601edb36fc2bfec5e8511c42bc0a0dc25a99c03be9e464da8656`.
- Docker Desktop, Engine 29.10.2, Compose v5.8.1, linux/arm64.
- Airflow 2.11.2 импортировал DAG без ошибок.
- Прогон без дрифта `manual_no_drift_20261221`: PSI 0, обучение skipped.
- Прогон с дрифтом `manual_drift_pipeline_20261221`: PSI 4.85, PyCaret, версия 4 в Staging.
- Flask A/B, holdout 114 строк, решение KEEP_PRODUCTION.
- `pytest tests`: 58 passed.
- GitHub: https://github.com/katushunchek/ml-retraining-pipeline

## Скриншоты

Сохранены Graph/Grid Airflow, оба ручных run, лог переобучения, MLflow и Flask: `presentation/screenshots/`.

## Не закрыто для сдачи

- Презентация Google Slides ещё не создавалась.
- Windows-прогон текущего Docker/Airflow контура не повторялся.

## Registry

Исходный: v1 Staging, v2 Production.
Демо `mlflow_demo`: v1 Archived, v2 Production, v3 Archived, v4 Staging.
