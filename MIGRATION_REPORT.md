# Отчёт о переносе Windows → macOS

Проверка выполнена на Windows до упаковки архива. База Registry и стадии не редактировались. Модели не переобучались.

## Git

- Ветка `main`.
- Последний commit: `7e3c1c53e7d19ef7e43cfe221e76e2d9c1913dee`, сообщение «Initial project structure and architecture documentation».
- Локальный `HEAD` совпадает с `origin/main`.
- После этого commit рабочее дерево содержит незакоммиченные изменения этапов данных, обучения, Registry и Flask.
- Commit и push не выполнялись.

## MLflow Registry

База `mlflow/mlflow.db` не содержит строк `file:///C:` и `C:/Users`. Это проверено поиском по байтам файла.

| Версия | Стадия | Алгоритм при загрузке | source |
| --- | --- | --- | --- |
| 2 | Production | LogisticRegression, 30 признаков | `mlflow-artifacts:/1/b7e511fb820b4473a937a804a242ab4f/artifacts/model` |
| 1 | Staging | LGBMClassifier, 30 признаков | `mlflow-artifacts:/1/c0fb071cefcd4a90a3f7a6e0607cf16c/artifacts/model` |

Оба URI `models:/breast_cancer_classifier/Production` и `models:/breast_cancer_classifier/Staging` загрузились, пока сервер слушал порт 5000. Файлы весов лежат в `mlflow/artifacts/1/...` и в `models/*.pkl`.

Registry переносим только вместе с каталогом `mlflow/artifacts` и при запуске сервера из корня проекта. Одной базы недостаточно. Утверждение «полностью переносим без условий» было бы неверным: файловый журнал ниже не переносим как tracking URI.

## Проблемные URI, база не изменялась

Файловое хранилище `mlruns/` хранит абсолютные пути, например:

`file:///C:/Users/User/Desktop/ml-retraining-pipeline/mlruns/478817324772635421`

Такие `meta.yaml` есть у экспериментов `0`, `pycaret_mlflow_probe` (`444817562437257886`) и `breast_cancer_reference` (`478817324772635421`), включая дочерние runs. Два файла `Transformation Pipeline.pkl` тоже содержат строку `C:\Users`. `logs/pycaret.log` содержит локальный путь.

Рекомендация для macOS:

- Не открывать `mlruns/` как `MLFLOW_TRACKING_URI`.
- Оставить каталог в архиве как историческую копию метрик обучения.
- Обслуживать модели только HTTP-сервером и каталогом `mlflow/artifacts`.
- Не переписывать SQLite и не чинить `meta.yaml` на Windows задним числом.

## SQLite

После Ctrl+C оба сервера отпустили порты. `PRAGMA journal_mode` у обеих баз — `delete`. Файлов `mlflow/mlflow.db-wal`, `mlflow/mlflow.db-shm`, `logs/requests.db-wal` и `logs/requests.db-shm` нет. `PRAGMA integrity_check` и `PRAGMA quick_check` для `mlflow/mlflow.db` и `logs/requests.db` вернули `ok`. Строки Registry при этом не изменялись.

## Секреты

`.env` отсутствует. Поиск по исходникам не нашёл токенов и паролей. Совпадение `token` в имени пакета `asttokens` секретом не является.

## Что публиковать в GitHub позже, только после подтверждения

Безопасный список, без баз, весов, `mlruns`, журнала запросов и архива:

- изменённые: `PROJECT_STATUS.md`, `README.md`, `RESTORE.md`, `docs/01_architecture.md`, `docs/dependencies_plan.md`, `docs/requirements_checklist.md`
- новые документы: `HANDOFF.md`, `RESTORE_MAC.md`, `MIGRATION_REPORT.md`, `MAC_RESUME_PROMPT.md`
- `configs/traffic.yaml`, `configs/training.yaml`
- `requirements/pipeline.txt`, `requirements/pipeline.lock.txt`
- `src/data/`, `src/registry/`, `src/serving/`, `src/training/`
- `tests/test_logistic_baseline.py`, `tests/test_registry_baseline.py`, `tests/test_registry_gate.py`, `tests/test_serving.py`, `tests/test_split.py`, `tests/test_training_prepare.py`
- `data/raw/breast_cancer.csv`, `data/splits/reference.csv`, `data/splits/holdout.csv`, `data/processed/current.csv`
- `reports/dataset_profile.json`, `reports/split_summary.json`, `reports/training_summary.json`, `reports/model_comparison.csv`, `reports/mlflow_server_error.txt`, `reports/registry/`

Не предлагать к публикации: `mlflow/`, `mlruns/`, `models/*.pkl`, `logs/`, `.venv`, `backups/mlruns-manifest-before-sqlalchemy-2.0.59.txt` (в нём локальные пути), архив на Рабочем столе.

## Архив

Имя, размер, число файлов, CRC и SHA-256 записываются после сборки в файл `ml-retraining-pipeline-migration-20261215.sha256` рядом с ZIP. Хеш намеренно не вписан в этот документ до упаковки: иначе архив пришлось бы пересобирать бесконечно.
