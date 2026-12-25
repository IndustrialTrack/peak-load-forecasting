"""Обновляет слайд «Сравнение качества прогноза» актуальными метриками SARIMA.

Что делает:
    1. Строит столбчатую диаграмму Top-1 / Top-3 с актуальными значениями
       SARIMA (SARIMAX + календарь, improved).
    2. В таблице слайда обновляет строку SARIMA и переставляет строки по MAE.
    3. Правит сноску под таблицей.
    4. Заменяет картинку диаграммы на слайде.

Запуск из корня репозитория (презентация должна быть закрыта):
    python models/comparison/update_slide8_sarima.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.util import Emu, Inches
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "Прогнозирование_электро_потребления_итог.pptx"
CHART = ROOT / "models" / "comparison" / "results" / "slide7_metrics_bar.png"

SLIDE_INDEX = 8  # страница «Сравнение качества прогноза» (0-based)

DARK = RGBColor(0x18, 0x2F, 0x37)
GREEN = RGBColor(0x00, 0x6E, 0x61)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_GREEN = RGBColor(0xEA, 0xF4, 0xF2)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)

# Порядок столбцов и актуальные значения (improved SARIMA).
CHART_ROWS = [
    ("LightGBM", 20.4, 38.4),
    ("Диспетчер", 13.0, 35.4),
    ("CNN 1D", 12.6, 34.3),
    ("N-HITS", 13.4, 34.5),
    ("SARIMA", 14.13, 33.46),
    ("Prophet", 7.7, 26.8),
]

# Строки таблицы (после обновления, порядок по возрастанию MAE).
TABLE_ROWS = [
    ("Диспетчер (план)", "269", "65,0", "81,8", "13,0", "35,4"),
    ("LightGBM", "269", "78,2", "98,8", "20,4", "38,4"),
    ("N-HITS", "262", "88,1", "111,7", "13,4", "34,5"),
    ("SARIMA", "269", "90,2", "113,9", "14,1", "33,5"),
    ("CNN 1D", "269", "92,6", "118,0", "12,6", "34,3"),
    ("Prophet", "261", "108,2", "135,1", "7,7", "26,8"),
]

FOOTNOTE = (
    "SARIMA — вариант с календарём (SARIMAX), 269 суток; "
    "N-HITS — пространственный вариант, 262 суток; Prophet — 261 сутки. "
    "Метрики Top-1/Top-3 — средние по дням."
)


def fmt(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def build_chart() -> Path:
    labels = [r[0] for r in CHART_ROWS]
    top1 = [r[1] for r in CHART_ROWS]
    top3 = [r[2] for r in CHART_ROWS]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(5.3, 3.32), dpi=300)

    x = np.arange(len(labels))
    width = 0.37

    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1", color="#4472C4")
    bars3 = ax.bar(x + width / 2, top3, width, label="Top-3", color="#006E61")

    for bars, values in ((bars1, top1), (bars3, top3)):
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=9.5, color="#182F37",
                    fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#182F37")
    ax.set_ylabel("Точность попадания в пиковые часы, %", fontsize=8.5, color="#182F37")
    ax.set_ylim(0, 46)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.tick_params(colors="#182F37", labelsize=9.5, length=0)
    ax.grid(axis="y", color="#DDE5E4", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#B9C6C4")
    ax.spines["bottom"].set_color("#B9C6C4")

    ax.legend(frameon=False, ncols=2, loc="upper right", fontsize=10)
    ax.set_title("Топ-1 и Топ-3: чем выше, тем лучше", fontsize=12, color="#182F37",
                 loc="left", fontweight="bold")
    fig.tight_layout()

    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, facecolor="white")
    plt.close(fig)
    return CHART


def style_cell(cell, fill, bold, color, align):
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    for p in cell.text_frame.paragraphs:
        p.alignment = align
        for r in p.runs:
            r.font.size = r.font.size  # keep
            r.font.bold = bold
            r.font.color.rgb = color


def set_row(table, row_index, values, fill, bold, color):
    for c, text in enumerate(values):
        cell = table.cell(row_index, c)
        # Переписываем только текст первого run, остальные убираем.
        tf = cell.text_frame
        p = tf.paragraphs[0]
        runs = p.runs
        if not runs:
            r = p.add_run()
            runs = [r]
        runs[0].text = text
        for extra in runs[1:]:
            extra._r.getparent().remove(extra._r)
        from pptx.enum.text import PP_ALIGN
        style_cell(cell, fill, bold, color,
                   PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)


def main() -> None:
    if not DECK.exists():
        raise SystemExit(f"Нет презентации: {DECK}")

    chart_path = build_chart()
    print("Диаграмма:", chart_path)

    prs = Presentation(str(DECK))
    slide = prs.slides[SLIDE_INDEX]
    shapes = list(slide.shapes)

    table = next(sh.table for sh in shapes if getattr(sh, "has_table", False) and sh.has_table)

    fills = [WHITE, PALE_GREEN, WHITE, LIGHT, WHITE, LIGHT]
    for i, values in enumerate(TABLE_ROWS, start=1):
        is_lightgbm = values[0] == "LightGBM"
        set_row(table, i, values, fills[i - 1],
                bold=is_lightgbm,
                color=GREEN if is_lightgbm else DARK)

    # Сноска под таблицей — первый textbox с длинным текстом про SARIMA.
    footnote = next(sh for sh in shapes
                    if sh.has_text_frame and sh.text_frame.text.startswith("SARIMA"))
    tf = footnote.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    runs[0].text = FOOTNOTE
    for extra in runs[1:]:
        extra._r.getparent().remove(extra._r)

    # Заменяем картинку диаграммы (та, что справа, широкая).
    old = next(sh for sh in shapes
               if sh.shape_type == 13 and sh.width > Inches(4.5))
    left, top, width = old.left, old.top, old.width
    old._element.getparent().remove(old._element)
    slide.shapes.add_picture(str(chart_path), left, top, width=width)

    prs.save(str(DECK))
    print("Готово:", DECK)


if __name__ == "__main__":
    main()
