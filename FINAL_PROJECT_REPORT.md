# Итоговый отчёт ml-retraining-pipeline

Прогон 21 декабря 2026, MacBook Air Apple Silicon, ARM64, 16 ГБ. Это учебная модель, не клинический инструмент.

## Архитектура

Airflow 2.11.2 только оркестрирует DAG. PyCaret 3.3.2 работает в отдельном образе `ml-retraining-pipeline:local`. MLflow 2.16.0 слушает `http://127.0.0.1:5001`. Flask слушает `http://127.0.0.1:8000`. Holdout не входит в PSI и обучение.

Исходный Registry сохранён в `mlflow/`. Интеграционные изменения стадий выполнялись на копии `mlflow_demo/`.

## Резервная копия

Архив `backups/ml-retraining-pipeline-prechange-20261221-070531.tar.gz`.
SHA256 `b3f486bc10030566acd1454c26b54cb9ca865b0e4a51417845f1b84cb31b6625`.
SQLite backup API, `PRAGMA integrity_check=ok`. Существующие архивы не удалялись.

## Airflow

Импорт DAG без ошибок. Расписание `0 6 * * *`, ручной trigger работает.

Без дрифта, run `manual_no_drift_20261221`:
- PSI max 0.0
- `skip_retraining=success`
- `retrain_candidate=skipped`
- новая версия Registry не создавалась

С дрифтом:
- симуляция: `configs/drift.yaml`, к четырём признакам прибавлено одно стандартное отклонение reference
- метки не менялись, concept drift не утверждается
- PSI max 4.852932019668572
- первый run `manual_drift_20261221` обучил модель, но зарегистрировал сырой оценщик
- повторный run `manual_drift_pipeline_20261221` зарегистрировал полный пайплайн, версия 4, Staging

Обучение шло на размеченной `current.csv`. Объединять с reference нельзя: это те же `row_id`.

## PyCaret

`setup(log_experiment=True)` → `compare_models` → `save_model`.
Модели: lr, dt, rf, gbc, nb, lightgbm. 5-fold, seed 42, сортировка по Recall.

| Модель | Recall | Precision | Accuracy | F1 | AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 0.9484 | 0.9492 | 0.9616 | 0.9487 | 0.9926 |
| Random Forest | 0.9410 | 0.9502 | 0.9588 | 0.9450 | 0.9906 |
| Gradient Boosting | 0.9262 | 0.9444 | 0.9506 | 0.9328 | 0.9876 |
| Naive Bayes | 0.9116 | 0.9385 | 0.9451 | 0.9244 | 0.9893 |
| Logistic Regression | 0.9048 | 0.9133 | 0.9313 | 0.9080 | 0.9868 |
| Decision Tree | 0.8746 | 0.8883 | 0.9121 | 0.8806 | 0.9045 |

Dummy Recall 0.0. Лучшая модель LightGBM, потому что у неё максимальный CV Recall.
Experiment `breast_cancer_retrain`, id 2. Run версии 4: `f7652ad93bfc4d06a4944fd0b3d97b1e`.

## Registry после демонстрации

| Версия | Стадия | Комментарий |
| --- | --- | --- |
| 1 | Archived | прежний LightGBM |
| 2 | Production | Logistic Regression |
| 3 | Archived | первый кандидат, сырой оценщик |
| 4 | Staging | пайплайн LightGBM после исправления регистрации |

Production не менялась.

## Flask и A/B

Health: A = Production v2 LogisticRegression, B = Staging v4 LGBMClassifier.
Маршрутизация по SHA-256 `request_id`. Повтор того же id даёт ту же модель.

114 routing-запросов:
- 50/50: A 63, B 51
- 70/30: A 82, B 32
- 100/0: A 114, B 0

Невалидные JSON, пропуски, нечисло, NaN, Inf и лишние поля дают HTTP 400.
Rollback: 20 запросов при доле B = 0 все ушли в Production.

Holdout через HTTP: каждый из 114 `row_id` один раз, метки в запрос не передавались. Группы A 62, B 52.

Парное offline-сравнение на тех же 114 строках:

| Метрика | Production | Staging |
| --- | ---: | ---: |
| Recall | 0.9286 | 0.9048 |
| Precision | 0.9750 | 0.9500 |
| Accuracy | 0.9649 | 0.9474 |
| F1 | 0.9512 | 0.9268 |
| ROC-AUC | 0.9947 | 0.9940 |
| FP | 1 | 2 |
| FN | 3 | 4 |

Матрица Production: `[[71, 1], [3, 39]]`. Staging: `[[70, 2], [4, 38]]`.

Точный Мак-Немар по 42 злокачественным строкам: несогласная пара 1, p=1.0. Значимость не заявляется: пар меньше 25.

## Решение

**KEEP_PRODUCTION.**

Recall Staging ниже, Precision ниже, ложных пропусков больше. Даже без порога мощности оснований для PROMOTE нет. Production остаётся версией 2.

## Тесты

`./.venv/bin/python -m pytest tests -q`: **58 passed**.
FAILED: нет. Windows runtime: NOT RUN. Скриншоты Airflow UI: PASSED, файлы в `presentation/screenshots/`.

## Проблемы и решения

1. Порт 5000 занят ControlCenter. MLflow оставлен на 5001.
2. OpenBLAS в песочнице Cursor ранее давал SIGBUS/SIGSEGV. Численные команды запускались вне песочницы с одним потоком.
3. Прежний DAG ссылался на `.venv` внутри Airflow и не мог исполниться. DAG переведён на DockerOperator.
4. Первая регистрация сохранила сырой LightGBM без пайплайна. Код исправлен, DAG перезапущен, Staging теперь версия 4.
5. `compare_models` на 455 строках занял несколько секунд. Это фактическое время, не ошибка журнала.
6. Скриншоты Airflow Graph/Grid, обоих ручных run и лога переобучения сохранены после входа в локальный UI.

## GitHub

https://github.com/katushunchek/ml-retraining-pipeline

## Ограничения

Holdout маленький. Сдвиг синтетический. Повтор запросов не увеличивает независимую выборку. Результаты нельзя трактовать как медицинскую эффективность. Презентация Google Slides ещё не создавалась. Windows-прогон текущего Docker/Airflow контура не повторялся.
