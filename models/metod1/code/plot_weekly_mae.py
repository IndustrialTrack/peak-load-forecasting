"""Недельный MAE CNN 1D — график в оформлении эталонного слайда N-HITS.

Светлый фон, тёмно-бирюзовые столбцы, горизонтальная линия среднего,
подписи месяцев и заголовок внутри изображения. Рассчитан на вставку в
правую панель слайда «Качество прогноза» (широкий формат ~2,6:1).

Запуск из корня репозитория:
    python models/metod1/code/plot_weekly_mae.py                 # оба варианта
    python models/metod1/code/plot_weekly_mae.py --variant local
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "models" / "metod1" / "results"

BG = "#eaf4f2"
AX_FACE = "#eaf4f2"
BAR = "#1b6c55"
TITLE = "#1f2d3d"
MUTED = "#4a5560"
GRID = "#d3dedb"
SPINE = "#9aa7b4"
ORANGE = "#d98b1a"

MONTHS = ["янв", "фев", "мар", "апр", "май", "июн",
          "июл", "авг", "сен", "окт", "ноя", "дек"]


def load_predictions(variant: str) -> tuple[pd.DataFrame, str, str]:
    if variant == "local":
        path = OUT_DIR / "hourly_local_wf_2026-01_2026-09.csv"
        title = "MAE по неделям · CNN 1D"
        name = "weekly_mae_cnn_1d"
    else:
        path = OUT_DIR / "spatial_expanding_2026" / "hourly_multi_wf_2026-01_2026-09_datetime.csv"
        title = "MAE по неделям · CNN 1D, пространственный"
        name = "weekly_mae_cnn_1d_spatial"

    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["error"] = (frame["actual_consumption"] - frame["predicted_consumption"]).abs()
    return frame, title, name


def weekly_table(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["week"] = frame["date"].dt.to_period("W-SUN")
    table = frame.groupby("week").agg(mae=("error", "mean"), first_day=("date", "min"))
    return table.reset_index(drop=True)


def month_positions(table: pd.DataFrame) -> tuple[list[int], list[str]]:
    positions, labels = [], []
    last_month = None
    for index, row in table.iterrows():
        month = row["first_day"].month
        if month != last_month:
            positions.append(index)
            labels.append(MONTHS[month - 1])
            last_month = month
    return positions, labels


def draw(variant: str = "local") -> Path:
    frame, title, name = load_predictions(variant)
    table = weekly_table(frame)
    average = frame["error"].mean()
    y_max = int(np.ceil(table["mae"].max() * 1.1 / 25) * 25)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.2, 3.55), dpi=260)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(AX_FACE)

    x = np.arange(len(table))
    ax.bar(x, table["mae"], width=0.74, color=BAR, edgecolor="#ffffff",
           linewidth=0.7, zorder=3)

    ax.axhline(average, color=ORANGE, linestyle=(0, (6, 3)), linewidth=1.5, zorder=4)
    ax.text(-0.62, average + y_max * 0.012, f"среднее {average:.1f}",
            color=ORANGE, fontsize=12, va="bottom", ha="left", zorder=5)

    ax.set_ylim(0, y_max)
    ax.set_yticks(np.arange(0, y_max + 1, 25))
    ax.set_xlim(-0.8, len(x) - 0.2)
    ax.set_ylabel("MAE, МВт·ч", color=MUTED, fontsize=12, labelpad=8)

    positions, labels = month_positions(table)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, color=MUTED, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=7)
    ax.tick_params(axis="y", colors=MUTED, length=0, pad=6, labelsize=11)

    ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.9)

    ax.set_title(title, loc="left", color=TITLE, fontsize=19, fontweight="bold", pad=12)
    fig.tight_layout(pad=0.6)

    path = OUT_DIR / f"{name}.png"
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Недельный MAE CNN 1D")
    parser.add_argument("--variant", choices=["local", "spatial", "both"], default="both")
    args = parser.parse_args()

    variants = ("local", "spatial") if args.variant == "both" else (args.variant,)
    for variant in variants:
        frame, _, name = load_predictions(variant)
        table = weekly_table(frame).copy()
        table["mae"] = table["mae"].round(4)
        table["week_start"] = table["first_day"].dt.strftime("%Y-%m-%d")
        table[["week_start", "mae"]].to_csv(OUT_DIR / f"{name}.csv", index=False)
        print("Готово:", draw(variant))


if __name__ == "__main__":
    main()
