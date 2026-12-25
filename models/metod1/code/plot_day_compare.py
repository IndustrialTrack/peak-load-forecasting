"""График на один день: факт, план диспетчера и прогноз CNN 1D.

Модель — локальная CNN 1D, обученная по схеме walk-forward на одном
регионе (Челябинская область). Скрипт можно запускать из корня репозитория:

    python models/metod1/code/plot_day_compare.py --date 2026-12-11

Если для выбранной даты в данных ещё нет факта или плана диспетчера,
скрипт всё равно строит прогноз модели и явно подписывает отсутствующие
ряды на графике. Для исторической даты можно включить честное
переобучение на истории строго до этой даты:

    python models/metod1/code/plot_day_compare.py --date 2026-09-26 --retrain

Пиковые нагрузки, предсказанные моделью, отмечаются красными звёздами,
вертикальными полосами и отдельным блоком Top-3.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_DIR = Path(__file__).resolve().parent
for path in (PROJECT_ROOT, CODE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.metrics import evaluate_day  # noqa: E402
from lib.preprocessing import load_region_series  # noqa: E402
from lib.split import FORECAST_HORIZON, WINDOW_SIZE, history_before  # noqa: E402

METHOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "electricity_75.csv"
DEFAULT_MODEL_PATH = METHOD_DIR / "artifacts" / "cnn_168.keras"
DEFAULT_SCALER_PATH = METHOD_DIR / "artifacts" / "scaler.pkl"
DEFAULT_OUTPUT_DIR = METHOD_DIR / "results" / "one_day"
DEFAULT_REGION = "Челябинская область"
DEFAULT_DATE = "2026-12-11"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CNN 1D: факт, план диспетчера и прогноз на один день"
    )
    parser.add_argument(
        "--date",
        default=DEFAULT_DATE,
        help=f"Дата в формате YYYY-MM-DD (по умолчанию {DEFAULT_DATE})",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help=(
            "Готовый CSV walk-forward прогноза с колонками "
            "date, hour, predicted_consumption (например, "
            "results/hourly_local_wf_2026-01_2026-09.csv)"
        ),
    )
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Переобучить CNN на истории строго до выбранной даты (walk-forward)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Эпох обучения при --retrain (по умолчанию 50)",
    )
    return parser.parse_args()


def load_saved_model(model_path: Path, scaler_path: Path):
    import tensorflow as tf

    if not model_path.is_file():
        raise FileNotFoundError(f"Не найдена модель: {model_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Не найден scaler: {scaler_path}")

    model = tf.keras.models.load_model(model_path)
    with open(scaler_path, "rb") as file:
        scaler = pickle.load(file)
    return model, scaler


def predict_day(
    model,
    scaler,
    history: pd.Series,
    day: pd.Timestamp,
) -> pd.DataFrame:
    """Прогноз 24 часов на день по последним 168 часам истории."""
    if len(history) < WINDOW_SIZE:
        raise ValueError(
            f"Нужно {WINDOW_SIZE} часов истории, найдено {len(history)}"
        )

    values = history.iloc[-WINDOW_SIZE:].to_numpy(dtype=float).reshape(-1, 1)
    scaled = scaler.transform(values).flatten()
    prediction_scaled = model.predict(
        scaled.reshape(1, WINDOW_SIZE, 1), verbose=0
    )[0]
    prediction = scaler.inverse_transform(
        np.asarray(prediction_scaled, dtype=float).reshape(-1, 1)
    ).flatten()

    return pd.DataFrame(
        {
            "datetime": pd.date_range(day, periods=FORECAST_HORIZON, freq="h"),
            "cnn_forecast": prediction,
        }
    )


def load_predictions(path: Path, day: pd.Timestamp) -> pd.DataFrame:
    """Берёт готовый walk-forward прогноз за день из CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл прогнозов: {path}")

    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"date", "hour", "predicted_consumption"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"В {path} нет колонок: {sorted(missing)}")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    frame = frame[frame["date"].eq(day)]
    if len(frame) != FORECAST_HORIZON:
        raise ValueError(
            f"В {path} за {day:%d.%m.%Y} найдено {len(frame)} часов, "
            f"ожидалось {FORECAST_HORIZON}"
        )

    frame["datetime"] = frame["date"] + pd.to_timedelta(
        frame["hour"].astype(int), unit="h"
    )
    return (
        frame[["datetime", "predicted_consumption"]]
        .rename(columns={"predicted_consumption": "cnn_forecast"})
        .sort_values("datetime")
        .reset_index(drop=True)
    )


def train_and_predict(
    history: pd.Series,
    day: pd.Timestamp,
    epochs: int,
) -> pd.DataFrame:
    """Честный walk-forward: обучение только на истории до дня прогноза."""
    from LearnCNN import set_global_seed, train_model

    set_global_seed(42)
    model, scaler = train_model(
        history.to_numpy(dtype=float),
        epochs=epochs,
    )
    return predict_day(model, scaler, history, day)


def build_frame(
    forecast: pd.DataFrame,
    actual: pd.Series,
    planned: pd.Series,
) -> pd.DataFrame:
    frame = forecast.copy()
    frame["hour"] = frame["datetime"].dt.hour
    frame["actual_consumption"] = actual.reindex(frame["datetime"]).to_numpy()
    frame["planned_consumption"] = planned.reindex(frame["datetime"]).to_numpy()
    return frame


def plot_day(
    frame: pd.DataFrame,
    day: pd.Timestamp,
    region: str,
    top_k: int,
    last_actual: pd.Timestamp,
    history_start: pd.Timestamp,
    history_end: pd.Timestamp,
    output_path: Path,
) -> pd.DataFrame:
    top = frame.nlargest(top_k, "cnn_forecast").sort_values(
        "cnn_forecast", ascending=False
    )
    peak_hours = set(top["hour"].astype(int))

    fig, ax = plt.subplots(figsize=(14, 7.5))

    actual = frame["actual_consumption"]
    planned = frame["planned_consumption"]
    has_actual = actual.notna().any()
    has_planned = planned.notna().any()
    has_any_actual = bool(frame["actual_consumption"].notna().any())

    if has_actual:
        ax.plot(
            frame["hour"],
            actual,
            color="#111827",
            marker="o",
            linewidth=2.2,
            markersize=5,
            label="Фактическое потребление",
            zorder=4,
        )
    if has_planned:
        ax.plot(
            frame["hour"],
            planned,
            color="#2563eb",
            linestyle="--",
            marker="s",
            linewidth=2.0,
            markersize=4,
            label="План диспетчера СО ЕЭС",
            zorder=3,
        )

    ax.plot(
        frame["hour"],
        frame["cnn_forecast"],
        color="#ea580c",
        marker="D",
        linewidth=2.8,
        markersize=5,
        label="Прогноз CNN 1D (walk-forward)",
        zorder=5,
    )

    for _, row in top.iterrows():
        hour = int(row["hour"])
        value = float(row["cnn_forecast"])
        ax.axvspan(hour - 0.38, hour + 0.38, color="#ef4444", alpha=0.13, zorder=0)
        ax.scatter(
            [hour],
            [value],
            marker="*",
            s=260,
            color="#dc2626",
            edgecolor="white",
            linewidth=0.8,
            zorder=7,
        )

    peak_lines = [
        f"{int(row['hour']):02d}:00 — {row['cnn_forecast']:,.0f} МВт·ч"
        for _, row in top.iterrows()
    ]
    peak_text = "Пиковые часы по прогнозу CNN:\n" + "\n".join(peak_lines)
    ax.text(
        0.012,
        0.985,
        peak_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.45", fc="#fff7f7", ec="#fca5a5"),
        zorder=8,
    )

    missing = []
    if not has_actual:
        missing.append("факт")
    if not has_planned:
        missing.append("план диспетчера")
    if missing:
        note = (
            "Нет данных на эту дату: "
            + ", ".join(missing)
            + f".\nПоследний факт в ряду: {last_actual:%d.%m.%Y %H:%M}."
            + "\nПрогноз CNN использует последние доступные 168 ч истории."
        )
        ax.text(
            0.012,
            0.55,
            note,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="#7c2d12",
            bbox=dict(boxstyle="round,pad=0.4", fc="#fffbeb", ec="#fcd34d"),
            zorder=8,
        )

    if has_any_actual:
        valid = frame["actual_consumption"].notna()
        metrics = evaluate_day(
            frame.loc[valid, "actual_consumption"].to_numpy(),
            frame.loc[valid, "cnn_forecast"].to_numpy(),
        )
        metric_text = (
            f"MAE {metrics['MAE']:.1f} МВт·ч · "
            f"MAPE {metrics['MAPE']:.2f} % · "
            f"Top-3 {metrics['Top3_hit']:.0f} %"
        )
        ax.set_title(
            f"{region}, {day:%d.%m.%Y}\n"
            f"Факт, план диспетчера и прогноз CNN 1D · {metric_text}",
            fontsize=14,
            fontweight="bold",
        )
    else:
        ax.set_title(
            f"{region}, {day:%d.%m.%Y}\n"
            "Прогноз CNN 1D на сутки вперёд (факт и план ещё не опубликованы)",
            fontsize=14,
            fontweight="bold",
        )

    ax.set_xlabel("Час суток (МСК)")
    ax.set_ylabel("Потребление, МВт·ч")
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{hour:02d}" for hour in range(24)])
    ax.set_xlim(-0.5, 23.5)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.grid(axis="x", alpha=0.12, linestyle=":")
    ax.margins(y=0.12)

    legend_handles = []
    if has_actual:
        legend_handles.append(
            Line2D([0], [0], color="#111827", marker="o", lw=2.2, label="Факт")
        )
    if has_planned:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#2563eb",
                marker="s",
                ls="--",
                lw=2.0,
                label="План диспетчера",
            )
        )
    legend_handles.extend(
        [
            Line2D(
                [0],
                [0],
                color="#ea580c",
                marker="D",
                lw=2.8,
                label="CNN 1D (walk-forward)",
            ),
            Line2D(
                [0],
                [0],
                color="none",
                marker="*",
                markersize=15,
                markerfacecolor="#dc2626",
                markeredgecolor="white",
                label=f"Пики CNN (Top-{top_k})",
            ),
        ]
    )
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.95)

    ax.text(
        0.012,
        0.012,
        f"История для прогноза: {history_start:%d.%m.%Y %H:%M} — "
        f"{history_end:%d.%m.%Y %H:%M}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color="#4b5563",
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return top


def save_outputs(
    frame: pd.DataFrame,
    top: pd.DataFrame,
    day: pd.Timestamp,
    region: str,
    model_label: str,
    last_actual: pd.Timestamp,
    history_start: pd.Timestamp,
    history_end: pd.Timestamp,
    output_dir: Path,
    plot_path: Path,
) -> None:
    peak_hours = set(top["hour"].astype(int))
    frame = frame.copy()
    frame["is_predicted_peak"] = frame["hour"].isin(peak_hours)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"day_compare_cnn_{day:%Y-%m-%d}"
    frame[
        [
            "datetime",
            "hour",
            "actual_consumption",
            "planned_consumption",
            "cnn_forecast",
            "is_predicted_peak",
        ]
    ].to_csv(output_dir / f"{stem}.csv", index=False, encoding="utf-8-sig")

    lines = [
        "CNN 1D — СРАВНЕНИЕ ЗА ДЕНЬ",
        f"Регион: {region}",
        f"Дата: {day:%d.%m.%Y}",
        f"Модель: {model_label}",
        f"Последний факт в данных: {last_actual:%d.%m.%Y %H:%M}",
        f"История для прогноза: {history_start:%d.%m.%Y %H:%M} — "
        f"{history_end:%d.%m.%Y %H:%M}",
        "",
        f"Факт доступен: {'да' if frame['actual_consumption'].notna().any() else 'нет'}",
        f"План диспетчера доступен: "
        f"{'да' if frame['planned_consumption'].notna().any() else 'нет'}",
        "",
        f"Пиковые часы CNN (Top-{len(top)}):",
    ]
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        lines.append(
            f"  {rank}. {int(row['hour']):02d}:00 — "
            f"{row['cnn_forecast']:.2f} МВт·ч"
        )

    valid = frame["actual_consumption"].notna()
    if valid.any():
        metrics = evaluate_day(
            frame.loc[valid, "actual_consumption"].to_numpy(),
            frame.loc[valid, "cnn_forecast"].to_numpy(),
        )
        lines.extend(
            [
                "",
                f"MAE: {metrics['MAE']:.4f} МВт·ч",
                f"RMSE: {metrics['RMSE']:.4f} МВт·ч",
                f"MAPE: {metrics['MAPE']:.4f} %",
                f"R²: {metrics['R2']:.4f}",
                f"Top-1 hit: {metrics['Top1_hit']:.2f} %",
                f"Top-3 hit: {metrics['Top3_hit']:.2f} %",
                f"MAPE пиковых: {metrics['Peak_MAPE']:.4f} %",
            ]
        )

    lines.append(f"\nГрафик: {plot_path}")
    (output_dir / f"{stem}.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    day = pd.Timestamp(args.date).normalize()

    actual_series = load_region_series(
        args.data, region_name=args.region, value_column="actual_consumption"
    )
    planned_series = load_region_series(
        args.data, region_name=args.region, value_column="planned_consumption"
    )

    last_actual = actual_series.dropna().index.max()
    if pd.isna(last_actual):
        raise ValueError("В данных нет фактического потребления")

    full_history = history_before(actual_series, day)
    if len(full_history) < WINDOW_SIZE:
        raise ValueError(
            f"Для {day:%d.%m.%Y} нужно {WINDOW_SIZE} часов истории, "
            f"найдено {len(full_history)}"
        )
    history = full_history.iloc[-WINDOW_SIZE:]

    if args.predictions is not None:
        model_label = "CNN 1D, walk-forward (готовый прогноз из CSV)"
        forecast = load_predictions(args.predictions, day)
    elif args.retrain:
        model_label = "CNN 1D, walk-forward (переобучение в скрипте)"
        print(
            f"Переобучение CNN на истории {full_history.index.min():%d.%m.%Y %H:%M} — "
            f"{full_history.index.max():%d.%m.%Y %H:%M} ({len(full_history)} ч)"
        )
        forecast = train_and_predict(full_history, day, args.epochs)
    else:
        model_label = "CNN 1D, сохранённый артефакт (walk-forward)"
        model, scaler = load_saved_model(args.model, args.scaler)
        forecast = predict_day(model, scaler, history, day)

    frame = build_frame(forecast, actual_series, planned_series)

    if day > last_actual.normalize():
        print(
            f"ВНИМАНИЕ: последний факт в данных — {last_actual:%d.%m.%Y %H:%M}; "
            f"на {day:%d.%m.%Y} факт и план диспетчера отсутствуют."
        )
        print(
            f"CNN использует последние доступные {WINDOW_SIZE} ч истории: "
            f"{history.index.min():%d.%m.%Y %H:%M} — "
            f"{history.index.max():%d.%m.%Y %H:%M}."
        )

    stem = f"day_compare_cnn_{day:%Y-%m-%d}"
    plot_path = args.output_dir / f"{stem}.png"

    top = plot_day(
        frame=frame,
        day=day,
        region=args.region,
        top_k=args.top_k,
        last_actual=last_actual,
        history_start=history.index.min(),
        history_end=history.index.max(),
        output_path=plot_path,
    )

    save_outputs(
        frame=frame,
        top=top,
        day=day,
        region=args.region,
        model_label=model_label,
        last_actual=last_actual,
        history_start=history.index.min(),
        history_end=history.index.max(),
        output_dir=args.output_dir,
        plot_path=plot_path,
    )

    print(frame[["hour", "actual_consumption", "planned_consumption", "cnn_forecast"]].to_string(index=False))
    print("\nПиковые часы CNN:")
    print(top[["hour", "cnn_forecast"]].to_string(index=False))
    print(f"\nГрафик: {plot_path}")
    print(f"CSV:    {args.output_dir / (stem + '.csv')}")


if __name__ == "__main__":
    main()
