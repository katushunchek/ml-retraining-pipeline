"""Выгрузка Breast Cancer Wisconsin из scikit-learn в data/raw.

Скрипт только сохраняет исходную таблицу и краткий профиль.
Метки не перекодируются: в файле остаётся кодировка scikit-learn,
где 0 — malignant, а 1 — benign. Перекодировка положительного класса
относится к этапу обучения и здесь не выполняется.
Обучение и проверка дрифта здесь не запускаются.
Перекодировка меток выполняется отдельно, в split_dataset.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_frame() -> tuple[pd.DataFrame, dict[int, str]]:
    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.data.copy()
    frame["target"] = bunch.target.to_numpy()
    label_names = {int(code): str(name) for code, name in enumerate(bunch.target_names)}
    return frame, label_names


def profile(frame: pd.DataFrame, label_names: dict[int, str]) -> dict:
    feature_columns = [column for column in frame.columns if column != "target"]
    class_counts = {
        str(int(label)): int(count)
        for label, count in frame["target"].value_counts().sort_index().items()
    }
    missing_by_column = {
        column: int(frame[column].isna().sum()) for column in frame.columns
    }
    return {
        "source": "sklearn.datasets.load_breast_cancer",
        "rows": int(len(frame)),
        "feature_count": len(feature_columns),
        "feature_names": feature_columns,
        "target_column": "target",
        "target_encoding": {str(code): name for code, name in label_names.items()},
        "class_counts": class_counts,
        "missing_total": int(frame.isna().sum().sum()),
        "missing_by_column": missing_by_column,
        "note": (
            "Исходная кодировка scikit-learn сохранена. "
            "0 = malignant, 1 = benign. "
            "В reference, holdout и current метка malignant равна 1."
        ),
    }


def main() -> None:
    root = project_root()
    raw_path = root / "data" / "raw" / "breast_cancer.csv"
    profile_path = root / "reports" / "dataset_profile.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.parent.mkdir(parents=True, exist_ok=True)

    frame, label_names = build_frame()
    summary = profile(frame, label_names)
    frame.to_csv(raw_path, index=False)
    profile_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"rows={summary['rows']}")
    print(f"feature_count={summary['feature_count']}")
    print(f"missing_total={summary['missing_total']}")
    print(f"class_counts={summary['class_counts']}")
    print(f"target_encoding={summary['target_encoding']}")
    print(f"raw={raw_path.relative_to(root).as_posix()}")
    print(f"profile={profile_path.relative_to(root).as_posix()}")


if __name__ == "__main__":
    main()
