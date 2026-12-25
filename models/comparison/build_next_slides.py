"""Строит слайды продолжения проекта: сравнение методов (слайд 7).

Данные — официальные метрики методов из RESULTS.md (269 суток, регион 75),
базовая линия диспетчера пересчитана по data/raw/electricity_75.csv.

Запуск из корня репозитория:
    python models/comparison/build_next_slides.py
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.dml import MSO_LINE
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "Прогнозирование_потребления (1).pptx"
OUT_DIR = ROOT / "models" / "comparison" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = ROOT / "Сравнение и экономика.pptx"

BLUE = RGBColor(0x25, 0x48, 0x95)
ACCENT = RGBColor(0x44, 0x72, 0xC4)
DARK = RGBColor(0x18, 0x2F, 0x37)
GREEN = RGBColor(0x00, 0x6E, 0x61)
GREY = RGBColor(0x5A, 0x6B, 0x72)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)
PALE_GREEN = RGBColor(0xEA, 0xF4, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

SLIDE_W, SLIDE_H = 12192000, 6858000

# Официальные метрики на 269 сутках (01.01–26.09.2026), регион 75.
# LightGBM/SARIMA/N-HITS/CNN — RESULTS.md; Prophet — 261 сутки.
ROWS = [
    ("Диспетчер (план)", 269, 65.0, 81.8, 13.0, 35.4),
    ("LightGBM", 269, 78.2, 98.8, 20.4, 38.4),
    ("SARIMA", 269, 84.3, 107.4, 14.13, 32.1),
    ("N-HITS", 269, 90.5, 115.3, None, 34.3),
    ("CNN 1D", 269, 92.6, 118.0, 12.6, 34.3),
    ("Prophet", 261, 108.2, 135.1, 7.7, 26.8),
]


def dispatcher_metrics() -> dict[str, float]:
    """Пересчёт плана диспетчера как прогноза на 269 сутках."""
    raw = pd.read_csv(ROOT / "data" / "raw" / "electricity_75.csv")
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw["hour"] = raw["hour"].astype(int)
    frame = raw.drop_duplicates(["date", "hour"])
    frame = frame[(frame["date"] >= "2026-01-01") & (frame["date"] <= "2026-09-26")]
    frame = frame.dropna(subset=["planned_consumption", "actual_consumption"])

    mae = (frame["actual_consumption"] - frame["planned_consumption"]).abs().mean()
    rmse = np.sqrt(((frame["actual_consumption"] - frame["planned_consumption"]) ** 2).mean())

    top1, top3 = [], []
    for _, day in frame.groupby("date"):
        if len(day) != 24:
            continue
        actual = day["actual_consumption"].to_numpy()
        plan = day["planned_consumption"].to_numpy()
        a1 = set(np.argsort(actual)[-1:])
        p1 = set(np.argsort(plan)[-1:])
        a3 = set(np.argsort(actual)[-3:])
        p3 = set(np.argsort(plan)[-3:])
        top1.append(len(a1 & p1) / 1 * 100)
        top3.append(len(a3 & p3) / 3 * 100)
    return {"MAE": mae, "RMSE": rmse, "Top1": np.mean(top1), "Top3": np.mean(top3)}


def build_chart() -> Path:
    """Парные столбцы Top-1 / Top-3 по методам."""
    data = [
        ("LightGBM", 20.4, 38.4),
        ("Диспетчер", 13.0, 35.4),
        ("CNN 1D", 12.6, 34.3),
        ("N-HITS", None, 34.3),
        ("SARIMA", 14.13, 32.1),
        ("Prophet", 7.7, 26.8),
    ]
    labels = [d[0] for d in data]
    top1 = [d[1] if d[1] is not None else 0 for d in data]
    top3 = [d[2] for d in data]

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=240)
    x = np.arange(len(labels))
    width = 0.36

    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1", color="#4472C4")
    bars3 = ax.bar(x + width / 2, top3, width, label="Top-3", color="#006E61")

    for i, (b1, val) in enumerate(zip(bars1, top1)):
        if val:
            ax.text(b1.get_x() + b1.get_width() / 2, val + 0.7, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=10.5, color="#182F37")
        else:
            ax.text(b1.get_x() + b1.get_width() / 2, 0.8, "н/д",
                    ha="center", va="bottom", fontsize=9.5, color="#8A9AA0")
    for b3, val in zip(bars3, top3):
        ax.text(b3.get_x() + b3.get_width() / 2, val + 0.7, f"{val:.1f}",
                ha="center", va="bottom", fontsize=10.5, color="#182F37", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Точность попадания в пиковые часы, %", fontsize=11)
    ax.set_ylim(0, 46)
    ax.grid(axis="y", color="#DDE5E4", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#B9C6C4")
    ax.spines["bottom"].set_color("#B9C6C4")
    ax.tick_params(colors="#182F37")
    ax.legend(frameon=False, ncols=2, loc="upper right", fontsize=11)
    ax.set_title("Топ-1 и Топ-3: чем выше, тем лучше", fontsize=12, color="#182F37", loc="left")
    fig.tight_layout()

    path = OUT_DIR / "slide7_metrics_bar.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def add_text(slide, left, top, width, height, text, size, color=DARK, bold=False,
             align=PP_ALIGN.LEFT, font=FONT):
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    p = frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_bar(slide, left, top, width, height, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(left), Emu(top), Emu(width), Emu(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def style_cell(cell, fill=None, size=12, bold=False, color=DARK, align=PP_ALIGN.CENTER):
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    else:
        cell.fill.background()
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Emu(70000)
    cell.margin_right = Emu(70000)
    cell.margin_top = Emu(30000)
    cell.margin_bottom = Emu(30000)
    for p in cell.text_frame.paragraphs:
        p.alignment = align
        for r in p.runs:
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = color
    # тонкая нижняя граница
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tc_pr.findall(qn(tag)):
            tc_pr.remove(old)
    ln = tc_pr.makeelement(qn("a:lnB"), {"w": "6350"})
    fill = ln.makeelement(qn("a:solidFill"), {})
    clr = fill.makeelement(qn("a:srgbClr"), {"val": "D5DCE6"})
    fill.append(clr)
    ln.append(fill)
    tc_pr.insert(0, ln)


def add_table(slide, rows):
    left, top = 333375, 1260000
    width, height = 6600000, 3350000
    shape = slide.shapes.add_table(len(rows) + 1, 6, Emu(left), Emu(top), Emu(width), Emu(height))
    table = shape.table
    table.first_row = True
    table.horz_banding = False

    widths = [2100000, 800000, 950000, 950000, 900000, 900000]
    for column, w in zip(table.columns, widths):
        column.width = Emu(w)
    table.rows[0].height = Emu(420000)
    for row in list(table.rows)[1:]:
        row.height = Emu(480000)

    headers = ["Метод", "Дней", "MAE", "RMSE", "Top-1, %", "Top-3, %"]
    for i, text in enumerate(headers):
        cell = table.cell(0, i)
        cell.text = text
        style_cell(cell, fill=BLUE, size=11.5, bold=True, color=WHITE,
                   align=PP_ALIGN.LEFT if i == 0 else PP_ALIGN.CENTER)

    for r, (name, days, mae, rmse, top1, top3) in enumerate(rows, start=1):
        highlight = name == "LightGBM"
        fill = PALE_GREEN if highlight else (WHITE if r % 2 else LIGHT)
        values = [
            name,
            str(days),
            f"{mae:.1f}".replace(".", ","),
            f"{rmse:.1f}".replace(".", ","),
            "н/д" if top1 is None else f"{top1:.1f}".replace(".", ","),
            f"{top3:.1f}".replace(".", ","),
        ]
        for c, text in enumerate(values):
            cell = table.cell(r, c)
            cell.text = text
            style_cell(
                cell,
                fill=fill,
                size=12,
                bold=highlight,
                color=GREEN if highlight else DARK,
                align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER,
            )
    return table


def add_footer(slide, page: int, logo_blob: bytes) -> None:
    add_bar(slide, 0, 6229350, SLIDE_W, 628650, BLUE)
    slide.shapes.add_picture(
        io.BytesIO(logo_blob), Emu(338358), Emu(6324600), Emu(3552384), Emu(447675)
    )
    add_text(slide, 11391900, 6334125, 419100, 419100, str(page), 13.5, WHITE,
             align=PP_ALIGN.CENTER)


def new_slide(prs):
    layout = next(l for l in prs.slide_layouts if l.name.lower() == "blank")
    return prs.slides.add_slide(layout)


def chart_placeholder(slide, left, top, width, height, number, caption) -> None:
    frame = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(left), Emu(top), Emu(width), Emu(height))
    frame.fill.solid()
    frame.fill.fore_color.rgb = RGBColor(0xF7, 0xFA, 0xFC)
    frame.line.color.rgb = RGBColor(0xAE, 0xC9, 0xC6)
    frame.line.width = Pt(1.25)
    frame.line.dash_style = MSO_LINE.DASH
    frame.shadow.inherit = False
    tf = frame.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(120000)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = f"График {number}"
    run.font.name = FONT
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.color.rgb = BLUE

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(4)
    run2 = p2.add_run()
    run2.text = caption
    run2.font.name = FONT
    run2.font.size = Pt(11)
    run2.font.color.rgb = GREY

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(10)
    run3 = p3.add_run()
    run3.text = "место для графика"
    run3.font.name = FONT
    run3.font.size = Pt(11)
    run3.font.italic = True
    run3.font.color.rgb = RGBColor(0x8A, 0x9A, 0xA0)


def metric_card(slide, left, top, width, height, title, value) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(left), Emu(top), Emu(width), Emu(height))
    card.fill.solid()
    card.fill.fore_color.rgb = PALE_GREEN
    card.line.fill.background()
    card.shadow.inherit = False
    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(160000)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = title
    run.font.name = FONT
    run.font.size = Pt(11.5)
    run.font.color.rgb = GREY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.LEFT
    p2.space_before = Pt(3)
    run2 = p2.add_run()
    run2.text = value
    run2.font.name = FONT
    run2.font.size = Pt(19)
    run2.font.bold = True
    run2.font.color.rgb = DARK


def build_slide8(prs, logo_blob: bytes) -> None:
    slide = new_slide(prs)
    add_text(slide, 419100, 538549, 11353800, 514350,
             "Экономический эффект и выбор лучшего метода", 21, BLUE, bold=True)
    add_bar(slide, 333375, 1014948, 11544300, 19050, ACCENT)

    charts = [
        (333375, "1", "Цены по дням и коридор Top-3"),
        (4378025, "2", "Доля выигрышных дней: 1 час vs 3 часа"),
        (8422675, "3", "Цена диспетчера vs цена модели"),
    ]
    width, height, top = 3455000, 2480000, 1210000
    for left, number, caption in charts:
        chart_placeholder(slide, left, top, width, height, number, caption)

    cards = [
        ("Средняя выгода · 1 пиковый час", "+__ %  ·  ___ руб/МВт·ч"),
        ("Диапазон выгоды · Топ-3", "от __ % до __ %"),
        ("Дни выгоднее диспетчера", "1 час __ %  ·  3 часа __ %"),
    ]
    card_top, card_height = 3840000, 900000
    for index, (title, value) in enumerate(cards):
        metric_card(slide, 333375 + index * 3972150, card_top, 3600000, card_height, title, value)

    verdict = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(333375), Emu(4870000),
                                     Emu(11544300), Emu(880000))
    verdict.fill.solid()
    verdict.fill.fore_color.rgb = LIGHT
    verdict.line.fill.background()
    verdict.shadow.inherit = False
    add_bar(slide, 333375, 4870000, 60000, 880000, GREEN)

    add_text(slide, 560000, 4960000, 10900000, 340000,
             "Итоговый вердикт: лучший метод — ______________________", 19, DARK, bold=True)
    add_text(slide, 560000, 5330000, 10900000, 320000,
             "по совокупности технических метрик (Top-1, Top-3, MAE) и экономической выгоды; "
             "рекомендации по внедрению.", 12.5, GREY)

    add_text(
        slide, 333375, 5797296, 3245760, 402336,
        "Выгода = (Цм − Цд) / Цд · 100 %",
        12, DARK, bold=True,
    )
    add_bar(slide, 3694176, 5815584, 12802, 347472, RGBColor(0xB7, 0xC9, 0xCE))
    add_text(
        slide, 3858948, 5779008, 7973568, 420624,
        "Цм — средняя цена average_price (br.so-ups.ru), руб/МВт·ч, в часы, выбранные моделью (Top-1/Top-3);\n"
        "Цд — средняя цена в часы по плану диспетчера. Неделя 13–19 сентября 2026, LightGBM.",
        9.5, GREY,
    )
    add_footer(slide, 8, logo_blob)


def build_slide7(prs, logo_blob: bytes) -> None:
    slide = new_slide(prs)
    add_text(slide, 419100, 538549, 11353800, 514350, "Сравнение качества прогноза", 21, BLUE, bold=True)
    add_bar(slide, 333375, 1014948, 11544300, 19050, ACCENT)

    add_table(slide, ROWS)
    chart = build_chart()
    slide.shapes.add_picture(str(chart), Emu(7060000), Emu(1320000), Emu(4850000))

    add_text(
        slide, 333375, 4720000, 11400000, 330000,
        "SARIMA — общий Hit-Rate (Top-1 не рассчитывался); N-HITS — Top-3 по старой методике; "
        "Prophet — 261 сутки. Метрики Top-1/Top-3 — средние по дням.",
        11, GREY,
    )
    add_text(
        slide, 333375, 5140000, 11400000, 330000,
        "LightGBM лучше всех ранжирует пики: Top-1 20,4 % и Top-3 38,4 % против 13,0 % и 35,4 % у диспетчера.",
        16, GREEN, bold=True,
    )
    add_text(
        slide, 333375, 5520000, 11400000, 500000,
        "Но по абсолютной ошибке план диспетчера точнее (MAE 65,0 против 78,2 МВт·ч): "
        "модели выигрывают именно в определении часов пика, а не в уровне нагрузки.",
        14, DARK,
    )
    add_footer(slide, 7, logo_blob)


def main() -> None:
    metrics = dispatcher_metrics()
    print("Диспетчер, 269 суток:", {k: round(v, 2) for k, v in metrics.items()})

    pd.DataFrame(
        ROWS, columns=["method", "days", "MAE", "RMSE", "Top1_hit", "Top3_hit"]
    ).to_csv(OUT_DIR / "comparison_269.csv", index=False)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(SLIDE_W), Emu(SLIDE_H)

    source = Presentation(PROJECT)
    logo_blob = source.slides[2].shapes[2].image.blob

    build_slide7(prs, logo_blob)
    build_slide8(prs, logo_blob)
    prs.save(OUTPUT)
    print("Готово:", OUTPUT)


if __name__ == "__main__":
    main()
