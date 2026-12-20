"""Графики презентации по фактическим отчётам. Выдуманные числа не используются."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "presentation" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def psi_chart() -> None:
    frame = pd.read_csv(ROOT / "reports" / "airflow" / "drift" / "psi_features.csv")
    frame = frame.sort_values("psi", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(frame["feature"], frame["psi"], color="#3b6ea5")
    ax.axvline(0.2, color="#b23a48", linestyle="--", label="порог 0.2")
    ax.set_xlabel("PSI")
    ax.set_title("PSI признаков: reference против синтетической current")
    ax.legend()
    _save(fig, "psi_features.png")
    frame.to_csv(FIG / "psi_features.csv", index=False)


def model_comparison() -> None:
    frame = pd.read_csv(ROOT / "reports" / "retrain" / "model_comparison.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(frame["Model"], frame["Recall"], color="#3b6ea5")
    ax.set_ylabel("CV Recall")
    ax.set_title("PyCaret compare_models, сортировка по Recall")
    ax.tick_params(axis="x", rotation=25)
    _save(fig, "pycaret_recall.png")
    frame.to_csv(FIG / "pycaret_comparison.csv", index=False)


def holdout_metrics() -> None:
    payload = json.loads((ROOT / "reports" / "ab" / "holdout_evaluation.json").read_text(encoding="utf-8"))
    metrics = ["recall", "precision", "accuracy", "f1", "roc_auc"]
    prod = [payload["production"][name] for name in metrics]
    staging = [payload["staging"][name] for name in metrics]
    index = range(len(metrics))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([i - 0.18 for i in index], prod, width=0.36, label="Production v2")
    ax.bar([i + 0.18 for i in index], staging, width=0.36, label="Staging v4")
    ax.set_xticks(list(index), metrics)
    ax.set_ylim(0.85, 1.01)
    ax.set_title("Holdout 114 независимых строк")
    ax.legend()
    _save(fig, "holdout_metrics.png")
    rows = []
    for name in metrics:
        rows.append(
            {
                "metric": name,
                "production": payload["production"][name],
                "staging": payload["staging"][name],
            }
        )
    pd.DataFrame(rows).to_csv(FIG / "holdout_metrics.csv", index=False)


def confusion_matrices() -> None:
    payload = json.loads((ROOT / "reports" / "ab" / "holdout_evaluation.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, key, title in (
        (axes[0], "production", "Production v2"),
        (axes[1], "staging", "Staging v4"),
    ):
        matrix = payload[key]["confusion_matrix"]
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(title)
        axis.set_xticks([0, 1], ["pred 0", "pred 1"])
        axis.set_yticks([0, 1], ["true 0", "true 1"])
        for i in range(2):
            for j in range(2):
                axis.text(j, i, str(matrix[i][j]), ha="center", va="center")
    _save(fig, "confusion_matrices.png")
    (FIG / "confusion_matrices.json").write_text(
        json.dumps(
            {
                "production": payload["production"]["confusion_matrix"],
                "staging": payload["staging"]["confusion_matrix"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def traffic_chart() -> None:
    payload = json.loads((ROOT / "reports" / "ab" / "http_lab.json").read_text(encoding="utf-8"))
    labels = [str(item["share"]) for item in payload["routing"]]
    observed = [item["observed_b"] for item in payload["routing"]]
    configured = [item["share"] for item in payload["routing"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    index = range(len(labels))
    ax.bar([i - 0.18 for i in index], configured, width=0.36, label="задано B")
    ax.bar([i + 0.18 for i in index], observed, width=0.36, label="наблюдалось B")
    ax.set_xticks(list(index), labels)
    ax.set_xlabel("model_b_share")
    ax.set_ylabel("доля B")
    ax.set_title("Маршрутизация 114 запросов routing")
    ax.legend()
    _save(fig, "traffic_shares.png")
    pd.DataFrame(payload["routing"]).drop(columns=["sample_response", "versions"]).to_csv(
        FIG / "traffic_shares.csv", index=False
    )


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.axis("off")
    boxes = [
        (0.05, 0.7, "Airflow DAG\ndrift_retraining"),
        (0.28, 0.7, "PSI\nreference vs current"),
        (0.51, 0.7, "нет дрифта\nskip_retraining"),
        (0.74, 0.7, "PSI > 0.2\nPyCaret AutoML"),
        (0.28, 0.35, "MLflow Registry\nStaging / Production"),
        (0.51, 0.35, "Flask A/B\ntraffic.yaml"),
        (0.74, 0.35, "Holdout A/B\nKEEP_PRODUCTION"),
        (0.51, 0.08, "Holdout не входит\nв PSI и обучение"),
    ]
    for x, y, text in boxes:
        ax.add_patch(plt.Rectangle((x, y), 0.2, 0.18, fill=False, linewidth=1.5))
        ax.text(x + 0.1, y + 0.09, text, ha="center", va="center", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Учебный контур мониторинга, переобучения и A/B")
    _save(fig, "architecture.png")


def main() -> None:
    psi_chart()
    model_comparison()
    holdout_metrics()
    confusion_matrices()
    traffic_chart()
    architecture()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
