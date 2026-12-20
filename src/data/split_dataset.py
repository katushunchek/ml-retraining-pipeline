"""Стратифицированное разбиение Breast Cancer Wisconsin.

reference.csv — 80% строк. Этот файл обучает PyCaret и задаёт эталон PSI.
holdout.csv — 20% строк. Он не участвует в обучении, подборе параметров
и мониторинге дрифта.
current.csv — точная копия reference. Сценарии дрифта строятся позже
на этой копии, а не на holdout.

Исходный data/raw/breast_cancer.csv не изменяется.
В нём сохраняется кодировка scikit-learn: 0 = malignant, 1 = benign.
В выборках целевая переменная перекодирована: malignant = 1, benign = 0.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ID_COLUMN = "row_id"
TARGET_COLUMN = "target"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Кодировка исходного файла. Её нельзя записывать обратно в data/raw.
RAW_TARGET_ENCODING = {0: "malignant", 1: "benign"}
# Кодировка reference, holdout и current. Положительный класс — malignant.
MODEL_TARGET_ENCODING = {1: "malignant", 0: "benign"}
RAW_TO_MODEL_TARGET = {0: 1, 1: 0}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def model_feature_columns(columns: list[str]) -> list[str]:
    """Признаки модели: исходные 30 столбцов, без row_id и target."""
    excluded = {ID_COLUMN, TARGET_COLUMN}
    return [column for column in columns if column not in excluded]


def _read_raw(raw_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(raw_path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"В {raw_path} нет столбца {TARGET_COLUMN}")
    if ID_COLUMN in frame.columns:
        raise ValueError(f"В исходном файле не должно быть столбца {ID_COLUMN}")
    features = model_feature_columns(list(frame.columns))
    if len(features) != 30:
        raise ValueError(f"Ожидалось 30 признаков, получено {len(features)}")
    if int(frame.isna().sum().sum()) != 0:
        raise ValueError("В исходном файле есть пропуски")
    unknown = set(frame[TARGET_COLUMN].astype(int).unique()) - set(RAW_TARGET_ENCODING)
    if unknown:
        raise ValueError(f"Неизвестные исходные метки: {sorted(unknown)}")
    return frame


def _remap_target(frame: pd.DataFrame) -> pd.DataFrame:
    remapped = frame.copy()
    remapped[TARGET_COLUMN] = (
        remapped[TARGET_COLUMN].astype(int).map(RAW_TO_MODEL_TARGET).astype(int)
    )
    return remapped


def split_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Вернуть reference и holdout с row_id и уже перекодированной целью.

    Стратификация считается по исходной метке scikit-learn до перекодировки.
    Порядок строк в результате фиксируется по row_id, чтобы повторный запуск
    давал те же файлы. Состав выборок определяет train_test_split.
    """
    indexed = raw.copy()
    indexed.insert(0, ID_COLUMN, range(len(indexed)))
    reference, holdout = train_test_split(
        indexed,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=indexed[TARGET_COLUMN],
    )
    reference = _stable_frame(_remap_target(reference))
    holdout = _stable_frame(_remap_target(holdout))
    return reference, holdout


def _stable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    stable = frame.sort_values(ID_COLUMN).reset_index(drop=True)
    stable[ID_COLUMN] = stable[ID_COLUMN].astype("int64")
    stable[TARGET_COLUMN] = stable[TARGET_COLUMN].astype("int64")
    return stable


def _class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame[TARGET_COLUMN].value_counts().sort_index()
    return {str(int(label)): int(count) for label, count in counts.items()}


def validate_splits(reference: pd.DataFrame, holdout: pd.DataFrame, raw_rows: int) -> dict:
    if reference.empty or holdout.empty:
        raise ValueError("Одна из выборок пустая")
    for name, frame in ("reference", reference), ("holdout", holdout):
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"Дубликаты row_id в {name}")
        if int(frame.isna().sum().sum()) != 0:
            raise ValueError(f"Пропуски в {name}")
        features = model_feature_columns(list(frame.columns))
        if features != model_feature_columns(list(reference.columns)):
            raise ValueError(f"Набор признаков в {name} отличается от reference")
        if len(features) != 30:
            raise ValueError(f"В {name} не 30 признаков модели")
        if ID_COLUMN in features or TARGET_COLUMN in features:
            raise ValueError(f"Служебное поле попало в признаки модели в {name}")
        unknown = set(frame[TARGET_COLUMN].astype(int).unique()) - set(MODEL_TARGET_ENCODING)
        if unknown:
            raise ValueError(f"Неизвестные метки модели в {name}: {sorted(unknown)}")

    reference_ids = set(reference[ID_COLUMN].astype(int))
    holdout_ids = set(holdout[ID_COLUMN].astype(int))
    overlap = reference_ids & holdout_ids
    expected = set(range(raw_rows))
    union = reference_ids | holdout_ids
    missing = expected - union
    extra = union - expected
    if overlap or missing or extra or len(union) != raw_rows:
        raise ValueError(
            "Разбиение не сохраняет строки: "
            f"overlap={len(overlap)}, missing={len(missing)}, extra={len(extra)}"
        )
    return {
        "row_id_overlap": len(overlap),
        "missing_row_ids": len(missing),
        "extra_row_ids": len(extra),
        "duplicate_row_ids": 0,
        "missing_values": 0,
        "model_feature_count": 30,
    }


def build_summary(
    reference: pd.DataFrame,
    holdout: pd.DataFrame,
    checks: dict,
) -> dict:
    features = model_feature_columns(list(reference.columns))
    return {
        "source": "data/raw/breast_cancer.csv",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "stratify": "исходный target scikit-learn до перекодировки",
        "raw_target_encoding": {str(code): name for code, name in RAW_TARGET_ENCODING.items()},
        "model_target_encoding": {
            str(code): name for code, name in MODEL_TARGET_ENCODING.items()
        },
        "label_mapping": "исходный 0 (malignant) -> 1; исходный 1 (benign) -> 0",
        "id_column": ID_COLUMN,
        "target_column": TARGET_COLUMN,
        "model_feature_columns": features,
        "excluded_from_model_features": [ID_COLUMN, TARGET_COLUMN],
        "splits": {
            "reference": {
                "path": "data/splits/reference.csv",
                "rows": int(len(reference)),
                "purpose": "обучение PyCaret и эталон распределения для PSI",
                "class_counts": _class_counts(reference),
            },
            "holdout": {
                "path": "data/splits/holdout.csv",
                "rows": int(len(holdout)),
                "purpose": "независимая оценка и A/B-тест; не используется в обучении и drift",
                "class_counts": _class_counts(holdout),
            },
            "current": {
                "path": "data/processed/current.csv",
                "rows": int(len(reference)),
                "purpose": "точная копия reference; основа будущих сценариев drift",
                "identical_to_reference": True,
                "class_counts": _class_counts(reference),
            },
        },
        "checks": checks,
    }


def write_splits(root: Path | None = None) -> dict:
    root = project_root() if root is None else root
    raw_path = root / "data" / "raw" / "breast_cancer.csv"
    reference_path = root / "data" / "splits" / "reference.csv"
    holdout_path = root / "data" / "splits" / "holdout.csv"
    current_path = root / "data" / "processed" / "current.csv"
    summary_path = root / "reports" / "split_summary.json"
    raw_before = raw_path.read_bytes()

    raw = _read_raw(raw_path)
    reference, holdout = split_raw(raw)
    checks = validate_splits(reference, holdout, len(raw))
    summary = build_summary(reference, holdout, checks)

    reference_path.parent.mkdir(parents=True, exist_ok=True)
    current_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    reference.to_csv(reference_path, index=False)
    holdout.to_csv(holdout_path, index=False)
    shutil.copyfile(reference_path, current_path)
    if reference_path.read_bytes() != current_path.read_bytes():
        raise ValueError("current.csv не является точной копией reference.csv")
    if raw_path.read_bytes() != raw_before:
        raise ValueError("Исходный CSV был изменён")

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    summary = write_splits()
    reference = summary["splits"]["reference"]
    holdout = summary["splits"]["holdout"]
    print(f"reference_rows={reference['rows']} class_counts={reference['class_counts']}")
    print(f"holdout_rows={holdout['rows']} class_counts={holdout['class_counts']}")
    print(f"current_rows={summary['splits']['current']['rows']}")
    print(f"checks={summary['checks']}")


if __name__ == "__main__":
    main()
