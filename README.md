# ml-retraining-pipeline

Учебный проект: ML-процесс от мониторинга до A/B-теста.

Репозиторий: https://github.com/katushunchek/ml-retraining-pipeline

Проект учебный. Датасет Breast Cancer Wisconsin используется только для лабораторной классификации. Это не медицинское изделие.

## Что делает система

1. Airflow раз в сутки или вручную считает PSI между `reference.csv` и `current.csv`.
2. Если максимальный PSI строго больше 0.2, DAG запускает PyCaret AutoML.
3. Если PSI не выше 0.2, обучение пропускается.
4. Кандидат регистрируется в MLflow и переходит в Staging только если Recall выше dummy.
5. Production меняется только отдельным решением A/B. В текущем прогоне решение: **KEEP_PRODUCTION**.

Положительный класс — malignant, метка `1`. Основная метрика — Recall. Holdout из 114 строк не участвует в PSI, обучении и подборе порога.

## Проверенные платформы

- macOS Apple Silicon ARM64, Python 3.11.9, Docker Desktop linux/arm64: проверено 21 декабря 2026.
- Windows: код и прежние локальные прогоны существовали, текущий интеграционный контур Airflow/Docker на Windows в этой сессии не запускался.

Порт 5000 на macOS занят ControlCenter. MLflow публикуется на **5001**. Flask — **8000**. Airflow — **8080**.

## Окружение

Нужны Python 3.11 и Docker Desktop. Airflow и PyCaret живут в разных образах.

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/pipeline.txt
python -m pip install sqlalchemy==2.0.59
```

Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/pipeline.txt
```

Не ставить Airflow в `.venv`. Не поднимать NumPy, SciPy, pandas, scikit-learn и PyCaret выше пинов `requirements/pipeline.txt`.

На macOS перед численными командами:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

## Конфигурация

- `configs/training.yaml` — seed 42, 5 фолдов, Recall, список моделей
- `configs/drift.yaml` — заранее заданный синтетический сдвиг
- `configs/traffic.yaml` — доля модели B
- `configs/ab_decision.yaml` — правило A/B
- `.env.example` — локальные адреса, без секретов

## Запуск служб

Исходный Registry лежит в `mlflow/`. Интеграционные прогоны, которые меняют стадии, выполнялись на копии `mlflow_demo/`.

```bash
export HOST_PROJECT_ROOT="$(pwd)"
export MLFLOW_STORE=./mlflow_demo
docker compose build
docker tag ml-retraining-pipeline-mlflow:latest ml-retraining-pipeline:local
docker compose up -d mlflow airflow
```

MLflow: http://127.0.0.1:5001
Airflow: http://127.0.0.1:8080
Логин Airflow: `admin`, пароль в `airflow/standalone_admin_password.txt`.

Flask на хосте:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
./.venv/bin/python src/serving/app.py
```

Проверка: `curl http://127.0.0.1:8000/health`

Облегчённый MLflow без Docker, исходное хранилище:

```bash
./.venv/bin/python -m mlflow server \
  --backend-store-uri sqlite:///mlflow/mlflow.db \
  --artifacts-destination mlflow/artifacts \
  --host 127.0.0.1 --port 5001
```

## Демонстрация обеих веток DAG

Без дрифта, `current.csv` совпадает с reference:

```bash
docker exec ml-retraining-pipeline-airflow-1 airflow dags trigger drift_retraining --run-id manual_no_drift
```

Ожидается `skip_retraining=success` и `retrain_candidate=skipped`.

С дрифтом:

```bash
./.venv/bin/python src/drift/simulate.py --apply
docker exec ml-retraining-pipeline-airflow-1 airflow dags trigger drift_retraining --run-id manual_drift
./.venv/bin/python src/drift/simulate.py --restore
```

Сдвиг меняет только признаки. Метки не меняются. Это не доказанный concept drift.

Короткий сценарий: `scripts/run_demo.sh`.

## A/B

```bash
./.venv/bin/python src/ab/run_holdout.py
./.venv/bin/python src/ab/http_lab.py
./.venv/bin/python src/registry/promote.py
```

`promote.py` без `--apply` только записывает решение. Текущее решение: KEEP_PRODUCTION.

Доля трафика меняется в `configs/traffic.yaml` без правки кода: `0.5`, `0.3`, `0.0`.

## Тесты

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001
./.venv/bin/python -m pytest tests -q
```

На 21 декабря 2026: **58 passed**.

## Почему такие решения

- **Recall.** В учебной постановке пропуск злокачественного класса важнее лишней тревоги. Accuracy здесь обманчива: доброкачественных строк больше.
- **PSI.** Один заранее выбранный порог 0.2. KS и сдвиг среднего пишутся как диагностика и сами обучение не запускают.
- **Holdout.** Иначе оценка и A/B видели бы те же строки, что обучение и мониторинг.
- **Production и Staging.** Production обслуживает модель A. Staging — кандидат B. Успешное переобучение само Production не меняет.

## Ограничения

- Holdout всего 114 строк, злокачественных 42. Мощность Мак-Немара низкая.
- Синтетический сдвиг не доказывает concept drift.
- Исходный Registry сохранён отдельно от демонстрационной копии.
- Скриншоты Airflow, MLflow и Flask лежат в `presentation/screenshots/`.
- Презентация ещё не создавалась.

Подробности: [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md), [RESTORE_MAC.md](RESTORE_MAC.md), [docs/requirements_checklist.md](docs/requirements_checklist.md).
