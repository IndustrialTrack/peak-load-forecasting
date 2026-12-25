"""Расширяющее обучение CNN 1D с дополнительными регионами.

Вход модели — последние 168 часов по нескольким регионам (Челябинская
область + доступные соседние/связанные энергосистемы), выход — 24 часа
целевого региона. История обучения начинается с 2022 года и расширяется
каждый день: для прогноза дня D модель обучается на всех фактических
данных строго до 00:00 дня D. Тест — 2026 год, режим walk-forward.

Дополнительные регионы берутся из ``data/clean`` (или ``datasets``):
33 — Кировская область, 57 — Пермский край, 71 — Тюменская область,
75 — Челябинская область (цель), 94 — Удмуртская Республика.

Запуск из корня репозитория::

    python models/cnn_1d/code/LearnCNN_MultiRegion.py

Полный walk-forward на 2026 год требует ежедневного переобучения и
занимает много времени. Для проверки кода используйте ``--max-days``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.metrics import save_artifacts  # noqa: E402
from lib.preprocessing import StandardScaler, load_multi_region_frame, make_windows  # noqa: E402
from lib.split import (  # noqa: E402
    FORECAST_HORIZON,
    TEST_END,
    TEST_START,
    TRAIN_START,
    WINDOW_SIZE,
    actual_day,
    evaluation_dates,
    history_before,
)

METHOD_DIR = Path(__file__).resolve().parents[1]
# data/clean — единые подготовленные ряды; datasets — исходные выгрузки.
DATA_DIR = PROJECT_ROOT / "data" / "clean"
if not DATA_DIR.is_dir():
    DATA_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = METHOD_DIR / "results" / "spatial_expanding_2026"

DEFAULT_REGION_FILES = [
    "electricity_33.csv",  # Кировская область
    "electricity_57.csv",  # Пермский край
    "electricity_71.csv",  # Тюменская область
    "electricity_75.csv",  # Челябинская область — целевой регион
    "electricity_94.csv",  # Удмуртская Республика
]
DEFAULT_TARGET_FILE = "electricity_75.csv"
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
# На Windows процессы с TensorFlow нестабильны, по умолчанию обучаем в одном.
DEFAULT_WORKERS = 1 if os.name == "nt" else min(2, os.cpu_count() or 1)


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_model(window_size: int, horizon: int, features: int) -> tf.keras.Model:
    model = Sequential(
        [
            Input(shape=(window_size, features)),
            Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            Conv1D(32, kernel_size=3, activation="relu", padding="same"),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(horizon),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    return model


def forecast_one_day(payload: dict) -> list[dict]:
    """Обучает пространственную CNN по истории до дня и строит прогноз."""
    day = pd.Timestamp(payload["day"])
    frame = pd.DataFrame(
        payload["values"],
        index=pd.DatetimeIndex(payload["index"]),
        columns=payload["columns"],
    )
    target = payload["target"]
    window = payload["window"]
    horizon = payload["horizon"]
    epochs = payload["epochs"]
    batch_size = payload["batch_size"]
    seed = payload["seed"]

    history = frame.loc[: day - pd.Timedelta(hours=1)].dropna()
    actual = frame[target].loc[day: day + pd.Timedelta(hours=horizon - 1)]

    if len(history) < window or len(actual) != horizon or actual.isna().any():
        return []

    train_values = history.to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(train_values)
    scaled = scaler.transform(train_values)
    target_idx = payload["columns"].index(target)

    x_train, y_train = make_windows(
        scaled, window, horizon, target_column=target_idx
    )
    if len(x_train) < 10:
        return []

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed + int(day.day_of_year))

    model = build_model(window, horizon, features=len(payload["columns"]))
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        shuffle=False,
        verbose=0,
        callbacks=[
            EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor="val_loss", patience=4, factor=0.5, min_lr=1e-5
            ),
        ],
    )

    latest = train_values[-window:]
    scaled_latest = scaler.transform(latest)
    prediction_scaled = model.predict(
        scaled_latest.reshape(1, window, -1), verbose=0
    )[0]
    prediction = (
        prediction_scaled * scaler.std_[target_idx] + scaler.mean_[target_idx]
    )

    del model
    tf.keras.backend.clear_session()

    return [
        {
            "date": day.strftime("%Y-%m-%d"),
            "hour": hour,
            "actual_consumption": float(actual.iloc[hour]),
            "predicted_consumption": float(prediction[hour]),
        }
        for hour in range(horizon)
    ]


def common_last_valid(frame: pd.DataFrame) -> pd.Timestamp:
    """Последний час, по которому есть факт во всех регионах."""
    last = [frame[column].last_valid_index() for column in frame.columns]
    last = [value for value in last if value is not None]
    if not last:
        raise RuntimeError("В данных нет ни одного общего фактического часа")
    return min(last)


def daily_cache_path(cache_dir: Path, day: pd.Timestamp) -> Path:
    return cache_dir / f"{pd.Timestamp(day).strftime('%Y-%m-%d')}.csv"


def read_cached_predictions(cache_dir: Path, dates: list[pd.Timestamp]) -> list[dict]:
    rows: list[dict] = []
    for day in dates:
        path = daily_cache_path(cache_dir, day)
        if path.exists():
            rows.extend(pd.read_csv(path).to_dict("records"))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Расширяющая CNN 1D с дополнительными регионами"
    )
    parser.add_argument("--target", default=DEFAULT_TARGET_FILE)
    parser.add_argument("--regions", nargs="*", default=DEFAULT_REGION_FILES)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start", default=str(TEST_START.date()))
    parser.add_argument("--end", default=str(TEST_END.date()))
    parser.add_argument("--max-days", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    if args.target not in args.regions:
        raise ValueError("Целевой регион должен входить в список --regions")

    paths = [args.data_dir / name for name in args.regions]
    names = [Path(name).stem for name in args.regions]
    frame = load_multi_region_frame(paths, names=names).loc[TRAIN_START:]
    target = Path(args.target).stem

    # Дополнительные регионы заканчиваются раньше целевого, поэтому
    # оцениваем только дни, по которым есть факт во всех рядах.
    common_end = common_last_valid(frame).normalize()
    effective_end = min(pd.Timestamp(args.end).normalize(), common_end)

    dates = evaluation_dates(
        frame[target],
        test_start=args.start,
        test_end=effective_end,
        horizon=FORECAST_HORIZON,
    )
    if args.max_days and args.max_days > 0:
        dates = dates[: args.max_days]
    if not dates:
        raise RuntimeError("Нет полных суток для оценки")

    print(f"Данные: {args.data_dir}")
    print(f"Целевой регион: {target}; входных регионов: {len(names)}")
    print(f"История обучения: с {TRAIN_START.date()} (расширяется каждый день)")
    print(f"Период оценки: {dates[0].date()} — {dates[-1].date()}")
    print(f"Дней для прогноза: {len(dates)}")

    base_payload = {
        "values": frame.to_numpy(dtype=np.float32),
        "index": frame.index.to_numpy(),
        "columns": names,
        "target": target,
        "window": WINDOW_SIZE,
        "horizon": FORECAST_HORIZON,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    payloads = [{**base_payload, "day": day} for day in dates]

    cache_dir = args.output / "daily_predictions"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_dates = [
        day for day in dates if daily_cache_path(cache_dir, day).exists()
    ]
    pending_dates = [day for day in dates if day not in set(cached_dates)]
    print(
        f"Кэш: {len(cached_dates)} дн. готово, "
        f"{len(pending_dates)} дн. нужно посчитать"
    )

    pending_payloads = [
        {**base_payload, "day": day} for day in pending_dates
    ]
    done = len(cached_dates)
    if pending_payloads and not args.sequential and args.workers > 1:
        print(f"Параллельное обучение: {args.workers} процесса(ов)")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(forecast_one_day, item): item["day"]
                for item in pending_payloads
            }
            for future in as_completed(futures):
                day = futures[future]
                daily_rows = future.result()
                if daily_rows:
                    pd.DataFrame(daily_rows).to_csv(
                        daily_cache_path(cache_dir, day), index=False
                    )
                done += 1
                print(
                    f"[{done}/{len(dates)}] {pd.Timestamp(day).date()} "
                    f"— готово"
                )
    else:
        for number, item in enumerate(pending_payloads, start=done + 1):
            day = item["day"]
            print(f"[{number}/{len(dates)}] {pd.Timestamp(day).date()}")
            daily_rows = forecast_one_day(item)
            if daily_rows:
                pd.DataFrame(daily_rows).to_csv(
                    daily_cache_path(cache_dir, day), index=False
                )
            done += 1

    rows = read_cached_predictions(cache_dir, dates)
    if not rows:
        print("Нет полных дней для оценки; predictions не создан.")
        return

    predictions = pd.DataFrame(rows).sort_values(["date", "hour"])
    period = (
        f"{predictions['date'].min()[:7]}_{predictions['date'].max()[:7]}"
    )
    save_artifacts(
        predictions,
        output_dir=args.output,
        region="Челябинская область",
        approach="spatial expanding (all regions as inputs)",
        slug="multi_wf",
        make_plots=not args.no_plots,
    )

    # Готовый ряд для будущего графика «факт vs прогноз за год».
    year_ahead = predictions[
        ["date", "hour", "actual_consumption", "predicted_consumption"]
    ].copy()
    year_ahead.insert(
        0,
        "datetime",
        pd.to_datetime(year_ahead["date"])
        + pd.to_timedelta(year_ahead["hour"], unit="h"),
    )
    year_ahead_path = args.output / f"hourly_multi_wf_{period}_datetime.csv"
    year_ahead.to_csv(
        year_ahead_path,
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "target": target,
        "regions": names,
        "data_dir": str(args.data_dir),
        "train_start": str(TRAIN_START),
        "test_start": str(args.start),
        "test_end": str(dates[-1].date()),
        "window": WINDOW_SIZE,
        "horizon": FORECAST_HORIZON,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "mode": "expanding walk-forward, daily retrain",
    }
    (args.output / f"config_multi_wf_{period}.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Результаты: {args.output}")
    print(f"Ряд для графика: {year_ahead_path}")


if __name__ == "__main__":
    main()
