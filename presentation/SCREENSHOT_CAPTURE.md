# Скриншоты для презентации

Презентация Google Slides ещё не создавалась. Ниже фактические файлы, снятые 21 декабря 2026 с работающих локальных служб.

## Уже сохранённые скриншоты

Airflow `http://127.0.0.1:8080`, DAG `drift_retraining`:

- `presentation/screenshots/airflow_graph.png` — Graph DAG
- `presentation/screenshots/airflow_grid.png` — Grid, 4 успешных run
- `presentation/screenshots/airflow_no_drift_run.png` — run `manual_no_drift_20261221`: `skip_retraining=success`, `retrain_candidate=skipped`
- `presentation/screenshots/airflow_drift_run.png` — run `manual_drift_pipeline_20261221`: `retrain_candidate=success`, `skip_retraining=skipped`
- `presentation/screenshots/airflow_drift_graph.png` — тот же drift-run
- `presentation/screenshots/airflow_retrain_log.png` — лог `retrain_candidate`, версия 4, Staging

MLflow `http://127.0.0.1:5001`:

- `presentation/screenshots/mlflow_experiment_retrain.png`
- `presentation/screenshots/mlflow_run_candidate_gate_v4.png`
- `presentation/screenshots/mlflow_registry_versions.png`
- `presentation/screenshots/mlflow_registry_version2.png`
- `presentation/screenshots/mlflow_registry_version4.png`

Flask `http://127.0.0.1:8000/health`:

- `presentation/screenshots/flask_health.png`

## Если нужно переснять

1. Поднять MLflow, Airflow и Flask по README.
2. Открыть указанные адреса.
3. Для Airflow войти как `admin`. Пароль лежит только локально в `airflow/standalone_admin_password.txt` и в Git не входит.
4. Сохранить PNG в `presentation/screenshots/`.

Этот файл не заменяет презентацию.
