"""Добавляет строку SARIMA в таблицу пространственного сравнения (4-й слайд).

Слайд «Пространственный аспект: пять регионов» сравнивает локальный и
пространственный варианты методов. У SARIMA пространственной версии нет
(в модели нет перетоков и соседних регионов как признаков), поэтому в
столбцах «простр.» и «Δ Top-3» стоит «н/д», а в «Итог» — «не применимо».
Локальное MAE — 90,2 МВт·ч (improved, 269 суток).

Запуск из корня репозитория (презентация должна быть закрыта):
    python models/comparison/update_slide3_sarima.py
"""

from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "Прогнозирование_электро_потребления_итог.pptx"
SLIDE_INDEX = 3  # «Пространственный аспект: пять регионов»

DARK = RGBColor(0x18, 0x2F, 0x37)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SARIMA_ROW = ["SARIMA", "90,2 → н/д", "н/д", "не применимо"]


def write_cell(cell, text, bold, color, align):
    tf = cell.text_frame
    p = tf.paragraphs[0]
    runs = p.runs
    if not runs:
        runs = [p.add_run()]
    runs[0].text = text
    for extra in runs[1:]:
        extra._r.getparent().remove(extra._r)
    p.alignment = align
    for r in p.runs:
        r.font.bold = bold
        r.font.color.rgb = color


def main() -> None:
    if not DECK.exists():
        raise SystemExit(f"Нет презентации: {DECK}")

    prs = Presentation(str(DECK))
    slide = prs.slides[SLIDE_INDEX]
    shape = next(sh for sh in slide.shapes
                 if getattr(sh, "has_table", False) and sh.has_table)
    table = shape.table

    existing = [table.cell(r, 0).text.strip() for r in range(len(table.rows))]
    if "SARIMA" not in existing:
        tbl = table._tbl
        trs = tbl.tr_lst
        new_tr = copy.deepcopy(trs[-1])
        tbl.append(new_tr)

        row = len(table.rows) - 1
        for c, text in enumerate(SARIMA_ROW):
            cell = table.cell(row, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            write_cell(cell, text, bold=(c == 0), color=DARK,
                       align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)

        # Подгоняем высоты рядов, чтобы таблица не налезала на блок «Вывод».
        header_h = Inches(0.42)
        data_h = Inches(0.40)
        table.rows[0].height = header_h
        for r in list(table.rows)[1:]:
            r.height = data_h
        shape.height = Emu(int(header_h) + int(data_h) * (len(table.rows) - 1))
    else:
        print("Строка SARIMA уже есть — обновляю только сноску.")

    # Пояснение, почему у SARIMA нет пространственного варианта.
    footnote = next(sh for sh in slide.shapes
                    if sh.has_text_frame and sh.text_frame.text.startswith("Диспетчер"))
    note = (" SARIMA — пространственный аспект не применим: в модели нет "
            "признаков соседних регионов (перетоков).")
    if "не применим" not in footnote.text_frame.text:
        p = footnote.text_frame.paragraphs[0]
        ref = p.runs[-1]
        new_run = p.add_run()
        new_run.text = note
        new_run.font.size = ref.font.size
        new_run.font.bold = False
        new_run.font.color.rgb = ref.font.color.rgb

    prs.save(str(DECK))
    print("Готово:", DECK)


if __name__ == "__main__":
    main()
