"""Мержит недельный MAE и формулы CNN 1D в одну картинку для слайда.

Верх — график недельной ошибки, низ — формулы, которые модель использует.
Единый фон #eaf4f2 повторяет панель «Качество прогноза» эталонного слайда
N-HITS, поэтому на слайде картинка не выглядит вставленным белым блоком.

Запуск из корня репозитория:
    python models/metod1/code/plot_slide_quality.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "models" / "metod1" / "results"
OUT = OUT_DIR / "cnn_1d_quality.png"

BG = "#eaf4f2"
BAR = "#1b6c55"
TITLE = "#1f2d3d"
MUTED = "#4a5560"
SPINE = "#9aa7b4"
GRID = "#d3dedb"
ORANGE = "#d98b1a"

MONTHS = ["янв", "фев", "мар", "апр", "май", "июн",
          "июл", "авг", "сен", "окт", "ноя", "дек"]

FORMULAS = [
    r"$h_t=\mathrm{ReLU}\left(\sum_{k=1}^{3} w_k\,x_{t+k-1}+b\right)$"
    r"$\;\;$1D-свёртка, ядро 3 ч",
    r"$\hat{y}_{t+1:t+24}=W_2\,\mathrm{ReLU}(W_1\,\mathrm{vec}(h)+b_1)+b_2$"
    r"$\;\;$24 выхода",
    r"$\mathcal{L}=\frac{1}{24}\sum_{h=1}^{24}(y-\hat{y})^{2}$"
    r"$\;\;$MSE$\quad$"
    r"$\mathrm{MAE}=\frac{1}{H}\sum_{h=1}^{H}|y_{t+h}-\hat{y}_{t+h}|$",
]


def weekly_table(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["week"] = frame["date"].dt.to_period("W-SUN")
    return frame.groupby("week").agg(
        mae=("error", "mean"), first_day=("date", "min")
    ).reset_index(drop=True)


def month_positions(table: pd.DataFrame) -> tuple[list[int], list[str]]:
    positions, labels, last = [], [], None
    for index, row in table.iterrows():
        month = row["first_day"].month
        if month != last:
            positions.append(index)
            labels.append(MONTHS[month - 1])
            last = month
    return positions, labels


def main() -> None:
    frame = pd.read_csv(OUT_DIR / "hourly_local_wf_2026-01_2026-09.csv")
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["error"] = (frame["actual_consumption"] - frame["predicted_consumption"]).abs()

    table = weekly_table(frame)
    average = frame["error"].mean()
    y_max = 175 if table["mae"].max() > 150 else 150

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(5.60, 3.16), dpi=300)
    fig.patch.set_facecolor(BG)

    ax = fig.add_axes([0.13, 0.435, 0.855, 0.50])
    ax.set_facecolor(BG)

    x = np.arange(len(table))
    ax.bar(x, table["mae"], width=0.74, color=BAR, edgecolor=BG,
           linewidth=0.7, zorder=3)
    ax.axhline(average, color=ORANGE, linestyle=(0, (6, 3)), linewidth=1.3, zorder=4)
    ax.text(-0.85, average + y_max * 0.035, f"среднее {average:.1f}",
            color=ORANGE, fontsize=9.5, va="bottom", ha="left", zorder=5)

    ax.set_ylim(0, y_max)
    ax.set_yticks(np.arange(0, y_max + 1, 25))
    ax.set_xlim(-0.9, len(x) - 0.1)
    ax.set_ylabel("MAE, МВт·ч", color=MUTED, fontsize=9.5, labelpad=6)

    positions, labels = month_positions(table)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, color=MUTED, fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=4)
    ax.tick_params(axis="y", colors=MUTED, length=0, pad=3, labelsize=8.5)

    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
        ax.spines[side].set_linewidth(0.8)

    ax.set_title("MAE по неделям · CNN 1D", loc="left", color=TITLE,
                 fontsize=12.5, fontweight="bold", pad=7)

    # Блок формул под графиком.
    ax_f = fig.add_axes([0.03, 0.015, 0.94, 0.34])
    ax_f.set_facecolor(BG)
    ax_f.set_xlim(0, 1)
    ax_f.set_ylim(0, 1)
    ax_f.axis("off")
    for y, tex in ((0.82, FORMULAS[0]), (0.52, FORMULAS[1]), (0.17, FORMULAS[2])):
        ax_f.text(0.0, y, tex, fontsize=10.5, color=TITLE, ha="left", va="center")

    fig.savefig(OUT, facecolor=BG)
    plt.close(fig)
    print("Готово:", OUT)


if __name__ == "__main__":
    main()
