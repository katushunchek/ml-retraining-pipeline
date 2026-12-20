"""Детерминированное назначение запроса модели A или B."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import yaml

SHARE_ENV = "AB_MODEL_B_SHARE"


def bucket_for(request_id: str) -> int:
    """Первые 8 hex-знаков SHA-256 идентификатора по модулю 100. Бакет 0–99."""
    if not isinstance(request_id, str) or request_id == "":
        raise ValueError("request_id должен быть непустой строкой")
    digest = hashlib.sha256(request_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def assignment_for(request_id: str, model_b_share: float) -> str:
    """B, если бакет меньше round(доля * 100). Иначе A."""
    share = validate_share(model_b_share)
    threshold = int(round(share * 100))
    if bucket_for(request_id) < threshold:
        return "B"
    return "A"


def validate_share(value: float) -> float:
    share = float(value)
    if share < 0 or share > 1:
        raise ValueError("model_b_share должен быть от 0 до 1")
    return share


def read_model_b_share(path: Path, environ: dict | None = None) -> float:
    """Файл читается при каждом вызове. Непустая переменная окружения его перекрывает."""
    source = os.environ if environ is None else environ
    override = source.get(SHARE_ENV)
    if override is not None and str(override).strip() != "":
        return validate_share(float(override))
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or "model_b_share" not in loaded:
        raise ValueError("В configs/traffic.yaml нет ключа model_b_share")
    return validate_share(loaded["model_b_share"])
