"""Собирает презентацию CNN 1D по шаблону слайдов LightGBM / Prophet.

Слайд 1 повторяет оформление готовых презентаций методов (docs: шаблон
«Prophet (2).pptx»), слайд 2 показывает разобранный день с фактом,
планом диспетчера и прогнозом CNN.

Запуск из корня репозитория:
    python models/metod1/code/build_slide_cnn.py
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "Prophet (2).pptx"
CHART = ROOT / "models" / "metod1" / "results" / "one_day" / "day_compare_cnn_2026-02-03.png"
OUTPUT = ROOT / "CNN 1D.pptx"

DARK = RGBColor(0x18, 0x2F, 0x37)
GREEN = RGBColor(0x00, 0x6E, 0x61)
GREY = RGBColor(0x42, 0x5B, 0x62)
RULE = RGBColor(0xAE, 0xC9, 0xC6)
PANEL = RGBColor(0xEA, 0xF4, 0xF2)
FONT = "Liberation Sans"


def set_paragraph(p, text: str) -> None:
    """Заменяет текст абзаца, сохраняя оформление первого run."""
    runs = p.runs
    if not runs:
        p.text = text
        return
    runs[0].text = text
    for run in runs[1:]:
        run._r.getparent().remove(run._r)


def set_shape_text(shape, text: str) -> None:
    set_paragraph(shape.text_frame.paragraphs[0], text)


def add_textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    frame.vertical_anchor = anchor
    return box


def add_rule(slide, left, top, width, color=RULE):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(left), Emu(top), Emu(width), Emu(16459))
    bar.fill.solid()
    bar.fill.fore_color.rgb = color
    bar.line.fill.background()
    return bar


def write(slide, left, top, width, height, text, size, color=DARK, bold=False,
          align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = add_textbox(slide, left, top, width, height, anchor)
    p = box.text_frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def build_method_slide(slide) -> None:
    """Слайд 1: карточка метода в стиле презентаций LightGBM и Prophet."""
    shapes = list(slide.shapes)

    set_shape_text(shapes[0], "CNN 1D — Пугач С.Е.")
    set_shape_text(shapes[2], "Как модель выбирает три пиковых часа")

    labels = [
        "Перед началом суток сеть обучается на всей истории до 00:00 этого дня.",
        "Вход — 168 часов ряда области. Свёртки сами выделяют профиль суток и недели.",
        "Один проход сети выдаёт 24 часа сразу; три максимума — прогнозные пики.",
    ]
    for index, text in zip((4, 6, 8), labels):
        set_shape_text(shapes[index], text)

    set_shape_text(shapes[10], "Пространственный аспект")
    right_body = shapes[11].text_frame.paragraphs
    set_paragraph(right_body[0],
                  "Проверен вариант с пятью регионами: на входе 168 часов по областям 33, 57, 71, 75 и 94, "
                  "прогноз — только для Челябинской области.")
    set_paragraph(right_body[1],
                  "Пространственная модель оказалась хуже локальной: MAE 104,6 против 92,7 МВт·ч, "
                  "Top-3 29,4 % против 34,3 %. Соседи имеют другую структуру нагрузки, поэтому выбран "
                  "локальный вариант.")
    set_shape_text(shapes[13], "MAE 92,65 МВт·ч · R² 0,919 · Top-3 — 34,32 %")

    set_shape_text(shapes[17], "Один проход сети даёт все 24 часа сразу — быстрый инференс без рекурсии.")
    set_shape_text(shapes[18], "Паттерны суток и недели сеть выделяет сама, без ручных признаков.")
    set_shape_text(shapes[19], "Не видит календарь, погоду и соседние регионы: праздники и морозы не учтены.")
    set_shape_text(shapes[20], "Нужен непрерывный ряд 168 часов; ежедневное переобучение — 269 запусков.")

    # Нижний блок поднимаем на 0,33 см, чтобы двухстрочные пункты не касались края слайда.
    for shape in shapes[17:25]:
        shape.top = Emu(shape.top - 120000)


def build_day_slide(prs) -> None:
    """Слайд 2: разобранный день — факт, план диспетчера, прогноз CNN и пики."""
    blank = next(layout for layout in prs.slide_layouts if layout.name.lower() == "blank")
    slide = prs.slides.add_slide(blank)

    write(slide, 502920, 256032, 11201400, 566928,
          "Прогноз на сутки 03.02.2026: факт, план диспетчера и CNN 1D", 28, DARK, bold=True)
    add_rule(slide, 502920, 987552, 11183112)

    image_left, image_top, image_width = 502920, 1180000, 7800000
    image_height = round(image_width * 1331 / 2500)
    slide.shapes.add_picture(str(CHART), Emu(image_left), Emu(image_top),
                             Emu(image_width), Emu(image_height))

    panel_left, panel_width = 8450000, 3250000
    panel = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(panel_left), Emu(image_top),
                                   Emu(panel_width), Emu(image_height))
    panel.fill.solid()
    panel.fill.fore_color.rgb = PANEL
    panel.line.fill.background()

    write(slide, panel_left + 190000, image_top + 170000, panel_width - 380000, 350000,
          "Что видно на графике", 18, DARK, bold=True)

    notes = [
        "Факт — фактическое почасовое потребление области.",
        "План диспетчера — прогноз СО ЕЭС на те же сутки.",
        "CNN 1D — walk-forward прогноз модели, обученной только на прошлом.",
        "Красные звёзды и полосы — пиковые часы по CNN: 06:00, 07:00 и 08:00.",
        "Все три пика попали в фактический Top-3.",
    ]
    notes_box = add_textbox(slide, panel_left + 190000, image_top + 620000,
                            panel_width - 380000, image_height - 700000)
    frame = notes_box.text_frame
    for i, note in enumerate(notes):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = Pt(8)
        run = p.add_run()
        run.text = f"• {note}"
        run.font.name = FONT
        run.font.size = Pt(12.5)
        run.font.color.rgb = DARK

    caption_top = image_top + image_height + 170000
    add_rule(slide, image_left, caption_top, image_width)
    write(slide, image_left, caption_top + 110000, image_width, 380000,
          "MAE 30,9 МВт·ч · MAPE 0,67 % · R² 0,952 · Top-3 — 100 %", 16, GREEN, bold=True)


def main() -> None:
    if not TEMPLATE.exists():
        raise SystemExit(f"Не найден шаблон: {TEMPLATE}")
    if not CHART.exists():
        raise SystemExit(f"Не найден график: {CHART}")

    prs = Presentation(TEMPLATE)
    build_method_slide(prs.slides[0])
    build_day_slide(prs)
    prs.save(OUTPUT)
    print(f"Готово: {OUTPUT}")


if __name__ == "__main__":
    main()
