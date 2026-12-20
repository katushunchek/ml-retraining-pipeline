"""Единый адрес локального MLflow Tracking Server.

Порт 5000 на macOS занят системным ControlCenter, поэтому сервер слушает 5001.
Клиенты читают MLFLOW_TRACKING_URI. Если переменная не задана, используется адрес ниже.
База и каталог артефактов от этого модуля не зависят.
"""

from __future__ import annotations

import os

DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"


def tracking_uri() -> str:
    value = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    return value or DEFAULT_TRACKING_URI
