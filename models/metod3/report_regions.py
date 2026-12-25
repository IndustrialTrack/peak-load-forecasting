"""Сводка и графики мультирегионального прогона метода 3.

Читает ``results/regions/by_region.csv`` и почасовые прогнозы, пишет:

* ``results/regions/summary.md`` — таблица для отчёта/презентации;
* ``results/regions/regions_metrics.png`` — MAPE / MAE / Top-3 по регионам;
* ``results/regions/regions_profiles.png`` — нормированный суточный профиль.

Запуск из корня репозитория:

    python models/metod3/report_regions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:  # общий lib команды
    from lib.preprocessing import load_series, read_raw, region_slug  # noqa: E402
    from lib.metrics import evaluate_forecast  # noqa: E402
except ImportError:  # у lib в репозитории другой API — берём копию из _lib
    from _lib.preprocessing import load_series, read_raw, region_slug  # noqa: E402
    from _lib.metrics import evaluate_forecast  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "models" / "metod3" / "results" / "regions"


def naive_benchmark(slug: str) -> dict | None:
    """Сезонно-наивный прогноз «значение сутки назад» на тех же днях."""
    path = OUT_DIR / f"{slug}_forecast_hourly.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df["naive24"] = df["actual_mw"].shift(24)
    sub = df[df["naive24"].notna() & df["actual_mw"].notna()].copy()
    if sub.empty:
        return None
    bench = sub.drop(columns=["forecast_mw"]).rename(columns={"naive24": "forecast_mw"})
    metrics = evaluate_forecast(bench)
    return {
        "naive_MAE_MWh": round(metrics["mae"], 4),
        "naive_MAPE_pct": round(metrics["mape"], 4),
        "naive_Top3_pct": round(metrics["top3"], 2),
    }


def add_naive(df: pd.DataFrame) -> pd.DataFrame:
    rows = [naive_benchmark(slug) or {} for slug in df["slug"]]
    extra = pd.DataFrame(rows, index=df.index)
    df = pd.concat([df, extra], axis=1)
    if "naive_MAE_MWh" in df.columns:
        df["gain_vs_naive_pct"] = (
            (df["naive_MAE_MWh"] - df["MAE_MWh"]) / df["naive_MAE_MWh"] * 100
        ).round(2)
    return df


def load_summary() -> pd.DataFrame:
    if not (OUT_DIR / "by_region.csv").exists():
        raise SystemExit("Нет by_region.csv — сначала запустите multiregion.py")
    df = pd.read_csv(OUT_DIR / "by_region.csv", encoding="utf-8-sig")
    df["nMAE_pct"] = df["MAE_MWh"] / df["mean_load_MWh"] * 100.0
    return add_naive(df)


def region_features() -> pd.DataFrame:
    """Описательные характеристики ряда: форма профиля и календарная асимметрия."""
    rows: list[dict] = []
    for path in sorted(RAW_DIR.glob("electricity_*.csv")):
        series, region = load_series(path)
        hourly = series.groupby(series.index.hour).mean()
        norm = hourly / hourly.mean()
        by_dow = series.groupby(series.index.dayofweek).mean()
        monthly = series.groupby(series.index.month).mean()

        frame = pd.DataFrame({"y": series})
        frame["date"] = frame.index.date
        frame["hour"] = frame.index.hour
        full = frame.groupby("date").filter(lambda x: len(x) == 24)
        peaks = full.groupby("date").apply(
            lambda x: int(x.loc[x["y"].idxmax(), "hour"])
        )
        modal_share = float(peaks.value_counts(normalize=True).iloc[0]) * 100

        rows.append({
            "region": region,
            "mean_load_MWh": round(float(series.mean()), 1),
            "cv_pct": round(float(series.std() / series.mean() * 100), 2),
            "peak_hour": int(norm.idxmax()),
            "trough_hour": int(norm.idxmin()),
            "peak_to_mean": round(float(norm.max()), 3),
            "trough_to_mean": round(float(norm.min()), 3),
            "peak_modal_share_pct": round(modal_share, 1),
            "weekend_to_weekday": round(
                float(by_dow.loc[5:6].mean() / by_dow.loc[0:4].mean()), 3
            ),
            "winter_to_summer": round(
                float(monthly.loc[[1, 2, 12]].mean() / monthly.loc[[6, 7, 8]].mean()), 3
            ),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT_DIR / "profiles.csv", index=False, encoding="utf-8-sig")
    return frame


def _md_table(frame: pd.DataFrame, columns: list[tuple[str, str]]) -> list[str]:
    head = "| " + " | ".join(title for _, title in columns) + " |"
    sep = "|" + "|".join(["---"] + ["---:"] * (len(columns) - 1)) + "|"
    lines = [head, sep]
    for _, row in frame.iterrows():
        cells = []
        for key, _ in columns:
            value = row[key]
            if isinstance(value, str):
                cells.append(value)
            elif key in {"evaluated_days", "peak_hour", "trough_hour"}:
                cells.append(f"{int(value)}")
            elif key in {"MAE_MWh", "RMSE_MWh", "mean_load_MWh"}:
                cells.append(f"{value:,.1f}".replace(",", " "))
            elif key in {"R2", "peak_to_mean", "trough_to_mean",
                         "weekend_to_weekday", "winter_to_summer"}:
                cells.append(f"{value:.3f}")
            else:
                cells.append(f"{value:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def write_markdown(df: pd.DataFrame, features: pd.DataFrame) -> Path:
    merged = df.merge(features.drop(columns="mean_load_MWh"), on="region", how="left")

    quality_cols = [
        ("region", "Регион"),
        ("mean_load_MWh", "Средняя нагрузка, МВт·ч"),
        ("MAE_MWh", "MAE, МВт·ч"),
        ("nMAE_pct", "nMAE, %"),
        ("RMSE_MWh", "RMSE, МВт·ч"),
        ("MAPE_pct", "MAPE, %"),
        ("R2", "R²"),
        ("MASE", "MASE"),
        ("Top3_pct", "Top-3, %"),
        ("PeakMAPE_pct", "MAPE пиков, %"),
        ("evaluated_days", "Суток"),
    ]
    shape_cols = [
        ("region", "Регион"),
        ("mean_load_MWh", "Средняя нагрузка, МВт·ч"),
        ("cv_pct", "CV, %"),
        ("peak_hour", "Час пика"),
        ("peak_to_mean", "Пик / среднее"),
        ("trough_to_mean", "Минимум / среднее"),
        ("peak_modal_share_pct", "Пик в модальный час, %"),
        ("weekend_to_weekday", "Выходной / будни"),
        ("winter_to_summer", "Зима / лето"),
    ]

    lines = ["# SARIMAX по регионам", "", "## Качество прогноза (2026, walk-forward D+1)", ""]
    lines += _md_table(merged, quality_cols)
    lines += ["", "## Форма ряда", ""]
    lines += _md_table(merged, shape_cols)

    if "naive_MAE_MWh" in merged.columns:
        naive_cols = [
            ("region", "Регион"),
            ("MAE_MWh", "SARIMAX MAE"),
            ("naive_MAE_MWh", "Наивный MAE"),
            ("gain_vs_naive_pct", "Выигрыш по MAE, %"),
            ("Top3_pct", "SARIMAX Top-3, %"),
            ("naive_Top3_pct", "Наивный Top-3, %"),
        ]
        lines += ["", "## Сравнение с наивным прогнозом «сутки назад»", ""]
        lines += _md_table(merged, naive_cols)

    notes = [
        "",
        "## Примечания",
        "",
        "* Протокол единый: обучение 2022–2025, walk-forward D+1 (шаг 24 ч), "
        "окно 60 суток, m = 24, календарные регрессоры.",
        "* Окно оценки — 261–269 полных суток: выгрузки заканчиваются в разные "
        "даты (2026-09-19/26).",
        "* Челябинская область взята из канонического прогона "
        "`results/forecast_2026_improved_hourly.csv`; его цифры совпадают с "
        "основным отчётом метода.",
    ]
    if "forecast_mode" in merged.columns:
        notes.append("* Режим прогноза по регионам: "
                     + ", ".join(f"{r} — {m}" for r, m
                                 in zip(merged["region"], merged["forecast_mode"])) + ".")
    lines += notes

    path = OUT_DIR / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def plot_metrics(df: pd.DataFrame) -> Path:
    labels = [r.replace(" область", "").replace(" край", "")
              .replace(" Республика", "") for r in df["region"]]
    x = np.arange(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].bar(x, df["MAPE_pct"], color="#1f77b4")
    axes[0].set_title("MAPE, %")
    axes[0].set_ylim(0, max(4.0, df["MAPE_pct"].max() * 1.25))

    axes[1].bar(x, df["MAE_MWh"], color="#d62728")
    axes[1].set_title("MAE, МВт·ч")

    axes[2].bar(x, df["Top3_pct"], color="#2ca02c")
    axes[2].set_title("Top-3 hit rate, %")
    axes[2].set_ylim(0, 100)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.3)
        for i, v in enumerate(ax.patches):
            ax.annotate(f"{v.get_height():.2f}" if v.get_height() < 20 else f"{v.get_height():.1f}",
                        (v.get_x() + v.get_width() / 2, v.get_height()),
                        ha="center", va="bottom", fontsize=9)

    fig.suptitle("SARIMAX + календарь: качество по регионам (2026, walk-forward D+1)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = OUT_DIR / "regions_metrics.png"
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_profiles() -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for name in sorted(RAW_DIR.glob("electricity_*.csv")):
        frame = read_raw(name)
        region = str(frame["region_name"].dropna().iloc[0])
        series, _ = load_series(name)
        profile = series.groupby(series.index.hour).mean()
        profile = profile / profile.mean()
        ax.plot(profile.index, profile.values, marker="o", markersize=3,
                linewidth=1.8, label=region)

    ax.set_xlabel("Час суток")
    ax.set_ylabel("Нагрузка к среднесуточной")
    ax.set_title("Нормированный суточный профиль потребления по регионам",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = OUT_DIR / "regions_profiles.png"
    plt.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pd.set_option("display.width", 160)
    df = load_summary()
    features = region_features()
    print(df[["region", "mean_load_MWh", "MAE_MWh", "nMAE_pct", "MAPE_pct",
              "R2", "Top3_pct", "evaluated_days"]].to_string(index=False))
    print("\n" + write_markdown(df, features).read_text(encoding="utf-8"))
    print(plot_metrics(df))
    print(plot_profiles())


if __name__ == "__main__":
    main()
