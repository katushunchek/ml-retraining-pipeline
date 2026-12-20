# Передача проекта ml-retraining-pipeline

Учебный пайплайн на Breast Cancer Wisconsin: данные, обучение PyCaret, MLflow Registry со стадиями Staging и Production, Flask A/B-роутер. Клиническим инструментом проект не является.

Точка сохранения сделана на Windows перед переносом на MacBook Apple Silicon M5, 16 GB. Обучение заново не запускалось. Стадии Registry не менялись.

## Архитектура

Reference — 80% строк, это и обучающая выборка, и эталон PSI. Holdout — 20%, только для будущей оценки и лабораторного A/B. `data/processed/current.csv` — точная копия reference. В производных файлах malignant = 1, benign = 0. `row_id` не является признаком. Положительный класс — malignant. Основная метрика — Recall. `session_id` = 42, 5-fold stratified CV на обучающих 80% reference, `n_jobs=1`.

Flask берёт модель A из Production и модель B из Staging. Доля B читается на каждом запросе из `configs/traffic.yaml`. `AB_MODEL_B_SHARE`, если задана и не пуста, перекрывает файл. Бакет — первые 8 hex-знаков SHA-256 от `request_id` по модулю 100. Если бакет меньше `round(доля * 100)`, запрос идёт в B, иначе в A. Журнал — `logs/requests.db`.

Подробная схема: [docs/01_architecture.md](docs/01_architecture.md).

## Что уже сделано

1. Каркас, архитектура, первый commit `7e3c1c53e7d19ef7e43cfe221e76e2d9c1913dee` на `main`, он же `origin/main`.
2. Зависимости в `.venv`, Python 3.11.9. Airflow в `.venv` не ставился.
3. Исходный CSV и разбиение reference / holdout / current.
4. PyCaret AutoML только на reference. Лучшая модель — LightGBM.
5. MLflow Server на SQLite после закрепления SQLAlchemy 2.0.59.
6. LightGBM зарегистрирован как `breast_cancer_classifier` версии 1 и переведён в Staging.
7. Логистическая регрессия обучена заново на той же схеме CV и зарегистрирована как версия 2 в Production.
8. Flask A/B отвечает на `POST /predict` и `GET /health`. Лабораторный A/B на holdout не запускался.

## Модели

| Роль | Алгоритм | Версия | Стадия | CV Recall |
| --- | --- | --- | --- | --- |
| A | LogisticRegression | 2 | Production | 0.8973544973544973 |
| B | LGBMClassifier | 1 | Staging | 0.9484 |

URI загрузки: `models:/breast_cancer_classifier/Production` и `models:/breast_cancer_classifier/Staging`. Имя в Registry — `breast_cancer_classifier`. В архитектурном тексте встречается `breast_cancer_clf`; рабочее имя — первое.

Локальные копии: `models/logistic_regression_baseline.pkl` и `models/breast_cancer_reference.pkl`. Источник истины для Flask — Registry, не эти файлы. `lbfgs` у логистической регрессии останавливается на `max_iter=1000`. Модель обучена и отвечает на `predict`.

## MLflow

- Пакет 2.16.0, SQLAlchemy 2.0.59, greenlet 3.5.6.
- Сервер на macOS: `http://127.0.0.1:5001`. Порт 5000 занят системным ControlCenter, процесс не завершать.
- Backend: `sqlite:///mlflow/mlflow.db`.
- Артефакты сервера: каталог `mlflow/artifacts`.
- В базе Registry source URI обеих версий: `mlflow-artifacts:/1/.../artifacts/model`. Абсолютного `C:/Users` в `mlflow/mlflow.db` нет.
- Файловое хранилище `mlruns/` — отдельный исторический журнал обучения. В его `meta.yaml` записаны `file:///C:/Users/User/Desktop/ml-retraining-pipeline/mlruns/...`. Эти пути на Mac не откроются. Registry от них не зависит.
- На Mac сервер нужно запускать из корня проекта с теми же относительными путями, на порту 5001. Клиентский URI — `http://127.0.0.1:5001` (`MLFLOW_TRACKING_URI` или значение по умолчанию в `src/mlflow_config.py`). Не назначать `MLFLOW_TRACKING_URI=file:./mlruns`.

## Flask

Слушает `http://127.0.0.1:8000`. Код: `src/serving/app.py`, `src/serving/router.py`, `src/serving/logger.py`. Доля B: `configs/traffic.yaml`, сейчас `0.5`.

`pytest tests/test_serving.py` перед остановкой серверов: **6 passed**. Предупреждение MLflow о будущем удалении стадий ожидаемо для 2.16.0.

Запуск из корня проекта, когда MLflow уже слушает порт 5001:

```powershell
.\.venv\Scripts\python.exe src\serving\app.py
```

На macOS эквивалент — `./.venv/bin/python src/serving/app.py` после нового виртуального окружения.

## Библиотеки

Прямые пины: `requirements/pipeline.txt`. Зафиксированное Windows-разрешение: `requirements/pipeline.lock.txt`. Фактические версии на этой машине: Python 3.11.9, numpy 1.26.4, pandas 2.1.4, scipy 1.11.4, scikit-learn 1.4.2, pycaret 3.3.2, lightgbm 4.5.0, Flask 3.1.3, mlflow 2.16.0, SQLAlchemy 2.0.59, greenlet 3.5.6.

Lock-файл содержит `pywin32`. На Mac его нельзя ставить тем же файлом целиком. Восстановление описано в [RESTORE_MAC.md](RESTORE_MAC.md).

## Данные и отчёты

- `data/raw/breast_cancer.csv` — исходные метки sklearn, не перекодировать.
- `data/splits/reference.csv`, `data/splits/holdout.csv`.
- `data/processed/current.csv`.
- `reports/training_summary.json`, `reports/model_comparison.csv`, `reports/registry/`.
- Каталога `data/drift` нет.

## Секреты

Файла `.env` в проекте нет. Паролей и токенов в репозитории нет. Для локального запуска достаточно переменных из `.env.example`: `MLFLOW_TRACKING_URI`, `FLASK_HOST`, `FLASK_PORT`, при необходимости `AB_MODEL_B_SHARE`. Их задают в окружении новой машины, не в Git.

## Git

Ветка `main` совпадает с `origin/main` на commit `7e3c1c53e7d19ef7e43cfe221e76e2d9c1913dee`. Почти вся работа после каркаса не закоммичена. Публикация не выполнялась. Список безопасных файлов для будущего commit приведён в [MIGRATION_REPORT.md](MIGRATION_REPORT.md). Приватный архив важнее GitHub: в GitHub нет баз, `mlruns` и весов.

## Известные проблемы

1. Файловый `mlruns/` хранит абсолютные Windows URI.
2. `pywin32` в lock-файле не ставится на macOS.
3. Логистическая регрессия не сходится за 1000 итераций `lbfgs` без масштабирования. Предобработку и лимит итераций не меняли.
4. Имя модели в тексте архитектуры и имя в Registry различаются.
5. Airflow, Docker-обучение и лабораторный A/B на holdout не делались.

## Состояние после переноса

Выполнено на этой машине: MLflow на порту 5001, Flask на порту 8000, обе стадии Registry загружаются, PSI не показывает drift, holdout оценён без смены Production. `pytest tests` — 49 passed. Отчёт: [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md).

Не выполнено, потому что Docker Desktop не установлен: запуск Airflow 2.11.2 и DockerOperator. DAG, Dockerfile и Compose подготовлены и проверены как текст, контейнер не стартовал.

Промпт для нового окна Cursor: [MAC_RESUME_PROMPT.md](MAC_RESUME_PROMPT.md).
