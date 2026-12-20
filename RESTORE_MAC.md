# Восстановление на MacBook Apple Silicon

Проверено на MacBook Air M5, ARM64, 16 ГБ, Python 3.11.9, 21 декабря 2026.

Порт 5000 не трогать: его занимает ControlCenter. MLflow слушает 5001.

## 1. Код и окружение

```bash
git clone https://github.com/katushunchek/ml-retraining-pipeline.git
cd ml-retraining-pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/pipeline.txt
python -m pip install sqlalchemy==2.0.59
```

Windows lock `requirements/pipeline.lock.txt` содержит `pywin32` и на Mac целиком не ставится.

## 2. Данные и модели

Код и небольшие отчёты приходят из Git. Базы MLflow, `mlruns/` и `.pkl` в Git не входят. Их берут из локального архива `backups/` или с машины, где проект уже восстанавливался.

Исходный Registry: каталог `mlflow/`.
Демонстрационная копия после интеграционных прогонов: `mlflow_demo/`.

## 3. MLflow и Flask без Docker

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./.venv/bin/python -m mlflow server \
  --backend-store-uri sqlite:///mlflow/mlflow.db \
  --artifacts-destination mlflow/artifacts \
  --host 127.0.0.1 --port 5001
```

В другом окне:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
./.venv/bin/python src/serving/app.py
curl http://127.0.0.1:8000/health
```

На исходном хранилище ожидаются Production v2 и Staging v1.

## 4. Docker и Airflow

```bash
export HOST_PROJECT_ROOT="$(pwd)"
export MLFLOW_STORE=./mlflow_demo
docker compose build
docker tag ml-retraining-pipeline-mlflow:latest ml-retraining-pipeline:local
docker compose up -d mlflow airflow
```

Образы собираются как linux/arm64. Не добавлять PostgreSQL, Redis и Celery.

## 5. Тесты

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
./.venv/bin/python -m pytest tests -q
```

Если импорт NumPy падает внутри песочницы Cursor, запускать численные команды вне песочницы и оставлять один поток BLAS. Глобальную защиту macOS не отключать.
