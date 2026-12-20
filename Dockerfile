FROM python:3.11.9-slim-bookworm

# Образ обучения и MLflow для linux/arm64. Airflow в этот образ не ставится.
# libgomp1 нужен LightGBM. OpenBLAS ограничен одним потоком.

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/project
COPY requirements/pipeline.txt requirements/pipeline.txt
RUN pip install --no-cache-dir -r requirements/pipeline.txt

COPY src src
COPY configs configs
ENV PYTHONPATH=/opt/project/src
ENV OPENBLAS_NUM_THREADS=1
ENV OMP_NUM_THREADS=1
ENV VECLIB_MAXIMUM_THREADS=1
ENV MLFLOW_TRACKING_URI=http://mlflow:5000

CMD ["python", "src/pipeline/run_cycle.py", "--help"]
