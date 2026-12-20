"""Ежедневная проверка PSI. PyCaret запускается только в образе pipeline.

Airflow не импортирует PyCaret. Задачи проверки и обучения создают контейнер
образа pipeline через DockerOperator. Решение о ветке читает JSON из XCom.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.providers.docker.operators.docker import DockerOperator
from docker.types import Mount

LOCAL_SRC = Path(__file__).resolve().parents[1] / "src"
CONTAINER_SRC = Path("/opt/project/src")
for candidate in (CONTAINER_SRC, LOCAL_SRC):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

from pipeline.decisions import RETRAIN_TASK_ID, SCHEDULE, SKIP_TASK_ID  # noqa: E402

HOST_ROOT = os.environ.get("HOST_PROJECT_ROOT", "").strip()
PIPELINE_IMAGE = os.environ.get("PIPELINE_IMAGE", "ml-retraining-pipeline:local")
DOCKER_NETWORK = os.environ.get("DOCKER_NETWORK", "ml-retraining-pipeline_default")
MLFLOW_TRAINING_URI = os.environ.get("MLFLOW_TRAINING_URI", "http://mlflow:5000")


def _host_root() -> str:
    if not HOST_ROOT:
        raise RuntimeError("HOST_PROJECT_ROOT должен быть абсолютным путём проекта на хосте Docker")
    return HOST_ROOT


def _mounts() -> list[Mount]:
    root = _host_root()
    pairs = (
        ("src", "/opt/project/src"),
        ("data", "/opt/project/data"),
        ("reports", "/opt/project/reports"),
        ("configs", "/opt/project/configs"),
        ("models", "/opt/project/models"),
        ("logs", "/opt/project/logs"),
    )
    return [
        Mount(source=f"{root}/{source}", target=target, type="bind")
        for source, target in pairs
    ]


def _docker_kwargs() -> dict:
    return {
        "image": PIPELINE_IMAGE,
        "api_version": "auto",
        "auto_remove": "success",
        "docker_url": "unix://var/run/docker.sock",
        "network_mode": DOCKER_NETWORK,
        "mounts": _mounts(),
        "mount_tmp_dir": False,
        "mem_limit": "3g",
        "environment": {
            "PYTHONPATH": "/opt/project/src",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "MLFLOW_TRACKING_URI": MLFLOW_TRAINING_URI,
        },
        "do_xcom_push": True,
        "tty": False,
    }


def choose_branch(**context) -> str:
    payload = context["ti"].xcom_pull(task_ids="calculate_psi")
    if isinstance(payload, list):
        payload = payload[-1]
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict) or "branch" not in payload:
        raise RuntimeError(f"Задача calculate_psi не вернула ветку: {payload!r}")
    return payload["branch"]


with DAG(
    dag_id="drift_retraining",
    description="PSI раз в сутки. Обучение только при максимальном PSI больше 0.2.",
    start_date=datetime(2026, 1, 1),
    schedule=SCHEDULE,
    catchup=False,
    tags=["breast-cancer", "drift"],
) as dag:
    check_files = DockerOperator(
        task_id="check_files",
        command=[
            "python",
            "-c",
            (
                "from pathlib import Path; "
                "assert Path('/opt/project/data/splits/reference.csv').stat().st_size > 0; "
                "assert Path('/opt/project/data/processed/current.csv').stat().st_size > 0; "
                "print('{\"files\":\"ok\"}')"
            ),
        ],
        **_docker_kwargs(),
    )
    calculate_psi = DockerOperator(
        task_id="calculate_psi",
        command=[
            "python",
            "/opt/project/src/pipeline/run_cycle.py",
            "--reference",
            "/opt/project/data/splits/reference.csv",
            "--current",
            "/opt/project/data/processed/current.csv",
            "--output",
            "/opt/project/reports/drift",
        ],
        **_docker_kwargs(),
    )
    branch = BranchPythonOperator(
        task_id="branch_on_psi",
        python_callable=choose_branch,
    )
    skip = EmptyOperator(task_id=SKIP_TASK_ID)
    retrain = DockerOperator(
        task_id=RETRAIN_TASK_ID,
        command=[
            "python",
            "/opt/project/src/training/retrain_entry.py",
            "--reference",
            "/opt/project/data/splits/reference.csv",
            "--current",
            "/opt/project/data/processed/current.csv",
            "--tracking-uri",
            MLFLOW_TRAINING_URI,
            "--artifact-dir",
            "/opt/project/reports/training_artifacts",
            "--allow-registry",
        ],
        **_docker_kwargs(),
    )
    gate_report = EmptyOperator(
        task_id="staging_gate_report",
        trigger_rule="none_failed_min_one_success",
    )
    check_files >> calculate_psi >> branch
    branch >> [skip, retrain]
    [skip, retrain] >> gate_report
