"""Откатывает правки SARIMA на слайдах 3 (Пространственный аспект) и 8
(Сравнение качества), не трогая CNN-слайд (индекс 4).

Запуск из корня репозитория (презентация должна быть закрыта):
    python models/comparison/revert_sarima_slides.py
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "Прогнозирование_электро_потребления_итог.pptx"
ORIG_CHART = Path(r"C:\Users\savva\AppData\Local\Temp\opencode\s8_pic_9.png")

DARK = RGBColor(0x18, 0x2F, 0x37)
GREEN = RGBColor(0x00, 0x6E, 0x61)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xEA, 0xF4, 0xF2)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)
GREY = RGBColor(0x5A, 0x6B, 0x72)

# Исходные данные таблицы слайда 8.
S8_ROWS = [
    ("Диспетчер (план)", "269", "65,0", "81,8", "13,0", "35,4"),
    ("LightGBM", "269", "78,2", "98,8", "20,4", "38,4"),
    ("SARIMA", "269", "84,3", "107,4", "н/д", "32,1"),
    ("N-HITS", "262", "88,1", "111,7", "13,4", "34,5"),
    ("CNN 1D", "269", "92,6", "118,0", "12,6", "34,3"),
    ("Prophet", "261", "108,2", "135,1", "7,7", "26,8"),
]
S8_FILLS = [WHITE, PALE, WHITE, LIGHT, WHITE, LIGHT]

S8_FOOTNOTE = ("SARIMA – общий Hit-Rate (Top-1 не рассчитывался); N-HITS – "
               "пространственный вариант, 262 суток; Prophet – 261 сутки. "
               "Метрики Top-1/Top-3 – средние по дням.")


def set_cell(cell, text, fill, bold, color, size, align):
    cell.fill.solid()
    cell.fill.fore_color.rgb = fill
    p = cell.text_frame.paragraphs[0]
    runs = p.runs
    if not runs:
        runs = [p.add_run()]
    runs[0].text = text
    for extra in runs[1:]:
        extra._r.getparent().remove(extra._r)
    p.alignment = align
    for r in p.runs:
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color


def revert_slide8(slide):
    table = next(sh.table for sh in slide.shapes
                 if getattr(sh, "has_table", False) and sh.has_table)
    for i, vals in enumerate(S8_ROWS, start=1):
        light = vals[0] == "LightGBM"
        for c, text in enumerate(vals):
            set_cell(table.cell(i, c), text, S8_FILLS[i - 1],
                     bold=light, color=GREEN if light else DARK, size=12.0,
                     align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)

    foot = next(sh for sh in slide.shapes
                if sh.has_text_frame and sh.text_frame.text.startswith("SARIMA"))
    p = foot.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = S8_FOOTNOTE
    runs[0].font.size = Pt(11)
    runs[0].font.bold = False
    runs[0].font.color.rgb = GREY
    for extra in runs[1:]:
        extra._r.getparent().remove(extra._r)

    old = next(sh for sh in slide.shapes
               if sh.shape_type == 13 and sh.width > Inches(4.5))
    left, top, width = old.left, old.top, old.width
    old._element.getparent().remove(old._element)
    slide.shapes.add_picture(str(ORIG_CHART), left, top, width=width)


def revert_slide3(slide):
    shape = next(sh for sh in slide.shapes
                 if getattr(sh, "has_table", False) and sh.has_table)
    table = shape.table
    names = [table.cell(r, 0).text.strip() for r in range(len(table.rows))]
    if "SARIMA" in names:
        tbl = table._tbl
        tbl.remove(tbl.tr_lst[-1])

    for r in table.rows:
        r.height = Inches(0.46)
    shape.height = Inches(2.3)

    foot = next(sh for sh in slide.shapes
                if sh.has_text_frame and sh.text_frame.text.startswith("Диспетчер"))
    for p in foot.text_frame.paragraphs:
        for run in list(p.runs):
            if "не применим" in run.text:
                run._r.getparent().remove(run._r)


def main() -> None:
    prs = Presentation(str(DECK))
    revert_slide3(prs.slides[3])
    revert_slide8(prs.slides[8])
    prs.save(str(DECK))
    print("Готово:", DECK)


if __name__ == "__main__":
    main()
