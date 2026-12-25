"""Обучение финальной CNN 1D и scaler для прогноза на один день.

Артефакты (``artifacts/``) не коммитятся в git. Этот скрипт создаёт их
заново, используя ту же архитектуру и параметры, что и ``LearnCNN.py``.

Примеры запуска из корня репозитория::

    # Модель на истории до 2026-09-26 для прогноза этого дня
    python models/cnn_1d/code/train_final.py --until 2026-09-26

    # Модель на истории до 2026-01-01 для графика «план vs CNN» за 2026 год
    python models/cnn_1d/code/train_final.py --until 2025-12-31 \
        --model models/cnn_1d/artifacts/cnn_168_pre2026.keras \
        --scaler models/cnn_1d/artifacts/scaler_pre2026.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from LearnCNN import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_SEED,
    set_global_seed,
    train_model,
)
from lib.preprocessing import load_region_series  # noqa: E402
from lib.split import history_before  # noqa: E402

METHOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "datasets" / "electricity_75.csv"
DEFAULT_MODEL_PATH = METHOD_DIR / "artifacts" / "cnn_168.keras"
DEFAULT_SCALER_PATH = METHOD_DIR / "artifacts" / "scaler.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение финальной CNN 1D")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--until",
        default="2026-09-26",
        help="Дата прогноза: модель обучается на истории строго до неё",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER_PATH)
    parser.add_argument("--region", default="Челябинская область")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    series = load_region_series(args.data, region_name=args.region)
    history = history_before(series, args.until)
    if history.empty:
        raise ValueError(f"Нет истории до {args.until}")

    print(
        f"Обучение на истории {history.index.min()} — {history.index.max()} "
        f"({len(history)} часов)"
    )
    model, scaler = train_model(
        history.to_numpy(),
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    with open(args.scaler, "wb") as file:
        pickle.dump(scaler, file)

    print(f"Модель: {args.model}")
    print(f"Scaler: {args.scaler}")


if __name__ == "__main__":
    main()
