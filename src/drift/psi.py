"""Воспроизводимый PSI по квантилям эталона.

Интервалы строятся только по reference. Current в границы не входит.
Нулевая доля перед логарифмом заменяется сглаживанием 1e-6.
"""

from __future__ import annotations

import math

import numpy as np

N_BINS = 10
SMOOTHING = 1e-6
MIN_ROWS = 30
NO_DRIFT_MAX = 0.1
MODERATE_MAX = 0.2


def classify_psi(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("PSI должен быть конечным числом")
    if value <= NO_DRIFT_MAX:
        return "no_drift"
    if value <= MODERATE_MAX:
        return "moderate"
    return "significant"


def _finite_vector(values: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.size == 0:
        raise ValueError(f"Колонка {name} пустая")
    if not np.isfinite(vector).all():
        raise ValueError(f"Колонка {name} содержит NaN или бесконечность")
    return vector


def quantile_edges(reference: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Границы квантилей reference. Последняя граница включает максимум."""
    if n_bins < 2:
        raise ValueError("Число интервалов должно быть не меньше 2")
    probabilities = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(reference, probabilities, method="linear")
    edges = np.unique(edges.astype(float))
    if edges.size >= 2:
        edges = edges.copy()
        edges[-1] = np.nextafter(edges[-1], np.inf)
    return edges


def _smoothed_psi(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if expected.shape != actual.shape or expected.size == 0:
        raise ValueError("Доли эталона и текущей партии разной длины")
    if np.any(expected < 0) or np.any(actual < 0):
        raise ValueError("Доли не могут быть отрицательными")
    width = expected.size
    expected = (expected + SMOOTHING) / (expected.sum() + SMOOTHING * width)
    actual = (actual + SMOOTHING) / (actual.sum() + SMOOTHING * width)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def feature_psi(reference: np.ndarray, current: np.ndarray, *, name: str = "feature") -> dict:
    reference = _finite_vector(reference, f"{name} reference")
    current = _finite_vector(current, f"{name} current")
    edges = quantile_edges(reference)
    if edges.size < 2:
        constant = float(reference[0])
        matches = np.isclose(current, constant, rtol=0.0, atol=0.0)
        expected = np.array([1.0, 0.0])
        actual = np.array([float(matches.mean()), float(1.0 - matches.mean())])
        zero_bins = True
    else:
        edges = edges.copy()
        edges[0] = -np.inf
        edges[-1] = np.inf
        expected_counts, _ = np.histogram(reference, bins=edges)
        actual_counts, _ = np.histogram(current, bins=edges)
        if expected_counts.sum() == 0 or actual_counts.sum() == 0:
            raise ValueError(f"Не удалось разложить колонку {name} по интервалам")
        expected = expected_counts / expected_counts.sum()
        actual = actual_counts / actual_counts.sum()
        zero_bins = bool(np.any(expected_counts == 0) or np.any(actual_counts == 0))
    psi = _smoothed_psi(expected, actual)
    return {
        "psi": psi,
        "status": classify_psi(psi),
        "bins": int(expected.size),
        "zero_bin_smoothed": zero_bins,
        "reference_rows": int(reference.size),
        "current_rows": int(current.size),
    }


def sample_is_sufficient(reference_rows: int, current_rows: int) -> bool:
    return reference_rows >= MIN_ROWS and current_rows >= MIN_ROWS
