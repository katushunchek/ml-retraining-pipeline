# Данные для презентации

Презентация ещё не создавалась. Ниже только фактические результаты прогона 21 декабря 2026. Числа нельзя заменять ожидаемыми.

Репозиторий: https://github.com/katushunchek/ml-retraining-pipeline

## 1. Архитектура

- Схема: `presentation/figures/architecture.png`
- Текст: `docs/01_architecture.md`
- Airflow и PyCaret в разных образах. MLflow на хосте macOS слушает порт 5001.

## 2. Airflow DAG Graph/Grid

- Graph: `presentation/screenshots/airflow_graph.png`
- Grid: `presentation/screenshots/airflow_grid.png`
- Лог обучения: `presentation/screenshots/airflow_retrain_log.png`

Фактические run ID:

- scheduled no-drift: `scheduled__2026-12-19T06:00:00+00:00`
- manual no-drift: `manual_no_drift_20261221`
- manual drift, первый AutoML: `manual_drift_20261221`
- manual drift, пайплайн для Flask: `manual_drift_pipeline_20261221`

## 3. Прогон без дрифта

- Run ID: `manual_no_drift_20261221`
- PSI max: 0.0
- `retrain_candidate`: skipped
- Registry после прогона не получил новую версию
- Доказательства: `reports/airflow/no_drift/`
- Скриншот: `presentation/screenshots/airflow_no_drift_run.png`

## 4. Прогон с дрифтом

- Сдвиг задан заранее: `configs/drift.yaml`, `std_multiplier=1.0`, признаки mean radius/texture/perimeter/area
- Это синтетический сдвиг признаков, не доказанный concept drift
- PSI max: 4.852932019668572
- Run ID рабочего кандидата: `manual_drift_pipeline_20261221`
- `retrain_candidate`: success
- Доказательства: `reports/airflow/drift/`, `reports/drift/simulation.json`
- Скриншот: `presentation/screenshots/airflow_drift_run.png`

## 5. Таблица PSI

- `reports/airflow/drift/psi_features.csv`
- `presentation/figures/psi_features.png`

## 6. PyCaret

- Experiment: `breast_cancer_retrain`, id `2`
- Лучшая модель: LightGBM, CV Recall 0.9484
- Dummy Recall: 0.0
- Таблица: `reports/retrain/model_comparison.csv`
- Сводка: `reports/retrain/retrain_summary.json`
- График: `presentation/figures/pycaret_recall.png`

## 7. MLflow Experiments

- Скриншот: `presentation/screenshots/mlflow_experiment_retrain.png`
- Run кандидата v4: `f7652ad93bfc4d06a4944fd0b3d97b1e`
- Скриншот run: `presentation/screenshots/mlflow_run_candidate_gate_v4.png`

## 8. Registry

Демонстрационное хранилище `mlflow_demo`, исходный `mlflow/` не менялся.

| Версия | Стадия |
| --- | --- |
| 1 | Archived |
| 2 | Production |
| 3 | Archived |
| 4 | Staging |

Скриншоты: `presentation/screenshots/mlflow_registry_versions.png`, `mlflow_registry_version2.png`, `mlflow_registry_version4.png`.

## 9. Flask

- Health: Production v2 LogisticRegression, Staging v4 LGBMClassifier
- Скриншот: `presentation/screenshots/flask_health.png`
- Полный лабораторный журнал: `reports/ab/http_lab.json`

## 10. Доля трафика

114 запросов routing на каждое значение `model_b_share`:

| Задано B | A | B | Наблюдаемая доля B |
| --- | ---: | ---: | ---: |
| 0.5 | 63 | 51 | 0.447 |
| 0.3 | 82 | 32 | 0.281 |
| 0.0 | 114 | 0 | 0.000 |

График: `presentation/figures/traffic_shares.png`.
Rollback 20 запросов при share 0.0: все ушли в Production.

## 11. Журнал запросов

Пример evaluation: `evaluation-holdout-1`, slot A, version 2, Production.
Виды записей: `routing`, `evaluation`, `rollback`, `smoke`, `demo`. Старые 3 строки без `request_kind`.

## 12–14. Holdout, матрицы, статистика

Независимых строк: 114. Повтор строк не использовался как новая выборка.

| Метрика | Production v2 | Staging v4 |
| --- | ---: | ---: |
| Recall | 0.9286 | 0.9048 |
| Precision | 0.9750 | 0.9500 |
| Accuracy | 0.9649 | 0.9474 |
| F1 | 0.9512 | 0.9268 |
| ROC-AUC | 0.9947 | 0.9940 |

Production CM: TN 71, FP 1, FN 3, TP 39.
Staging CM: TN 70, FP 2, FN 4, TP 38.

Мак-Немар по 42 злокачественным строкам: несогласных пар 1, p=1.0, значимость не заявляется.

## 15. Решение

**KEEP_PRODUCTION**. Staging Recall ниже, мощность недостаточна. Production не менялась.

## 16. Технические проблемы

См. `FINAL_PROJECT_REPORT.md`.

## 17. Тесты

`pytest tests`: 58 passed. `reports/testing/pytest_output.txt`.

## 18. GitHub

https://github.com/katushunchek/ml-retraining-pipeline
