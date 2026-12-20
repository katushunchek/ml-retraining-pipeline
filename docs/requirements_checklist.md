# Таблица требований

Статусы после интеграционного прогона 21 декабря 2026 на macOS ARM64.

| № | Требование | Статус | Доказательство | Файл |
| --- | --- | --- | --- | --- |
| 1 | Airflow DAG определяет drift и запускает retraining только при PSI > 0.2 | Выполнено | Run `manual_no_drift_20261221`: PSI 0, retrain skipped. Run `manual_drift_pipeline_20261221`: PSI 4.85, retrain success | `dags/drift_retraining.py`, `reports/airflow/` |
| 2 | PyCaret полностью автоматизирует обучение и выбор модели | Выполнено | `setup`, `compare_models`, `save_model` внутри задачи DAG, без ручных шагов | `src/training/candidate.py`, `reports/retrain/model_comparison.csv` |
| 3 | Эксперименты и параметры логируются в MLflow | Выполнено | Experiment `breast_cancer_retrain`, run `f7652ad93bfc4d06a4944fd0b3d97b1e`, Recall 0.9484 | `presentation/screenshots/mlflow_run_candidate_gate_v4.png` |
| 4 | Новая модель регистрируется и проходит проверку перед Staging | Выполнено | Версия 4 в Staging после dummy gate. Версия 3 сохранена в истории | `reports/retrain/retrain_summary.json` |
| 5 | Flask делит трафик и логирует заявки | Выполнено | Режимы 50/50, 70/30, 100/0; журнал с признаками, версией, предсказанием | `reports/ab/http_lab.json`, `src/serving/app.py` |
| 6 | Метрики в едином отчёте и обоснованное решение A/B | Выполнено | Holdout 114 строк, Мак-Немар, решение KEEP_PRODUCTION | `reports/ab/holdout_evaluation.json` |
| 7 | Git versioning и конфигурация оформлены | Выполнено | Код, конфиги и `.gitignore` в Git, секреты и локальные базы исключены | `configs/`, `.gitignore` |
| 8 | Материалы для презентации или демонстрации | Выполнено для доказательной базы | Графики, JSON/CSV и скриншоты Airflow, MLflow и Flask сохранены. Презентация Google Slides не создавалась | `presentation/` |
| 9 | Отдельный публичный репозиторий | Выполнено | Публичный репозиторий, `origin/main` совпадает с локальным SHA | https://github.com/katushunchek/ml-retraining-pipeline |

Презентация Google Slides не объявляется готовой.
