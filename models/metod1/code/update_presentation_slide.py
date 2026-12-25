"""Собирает слайд «CNN 1D – Пугач С.Е.» в итоговой презентации.

Слайд повторяет структуру эталонного слайда N-HITS:
    - «Суть и особенности» слева (архитектура, признаки, прогноз);
    - справа панель «Качество прогноза»: недельный MAE, формулы модели
      и итог по пространственному варианту;
    - снизу преимущества и ограничения;
    - в заметках — текст для рассказа.

Запуск из корня репозитория (презентация должна быть закрыта):
    python models/metod1/code/plot_slide_quality.py
    python models/metod1/code/update_presentation_slide.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DECK = ROOT / "Прогнозирование_электро_потребления_итог.pptx"
RESULTS = ROOT / "models" / "metod1" / "results"
QUALITY = RESULTS / "cnn_1d_quality.png"

SLIDE_INDEX = 4

IN = 914400

TITLE = "CNN 1D – Пугач С.Е."
SUBTITLE = "Прогноз почасового электропотребления на сутки вперёд · Челябинская область"
HEADER = "Суть и особенности"
STATS = "Итог: MAE 92,65 МВт·ч · MAPE 2,35 % · R² 0,919 · Top-1 12,64 % · Top-3 34,32 %"

BLOCKS = [
    ("Архитектура",
     "Conv1D(64) → MaxPool → Conv1D(32) → Dense(128) → Dropout(0,2) → Dense(24)."),
    ("Признаки",
     "Только 168 часов (7 суток) прошлого потребления области — "
     "без календаря, погоды и соседних регионов."),
    ("Прогноз",
     "Один прямой проход — сразу все 24 часа; три максимума = пики. "
     "Walk-forward с ежедневным переобучением: 269 суток."),
]

SPATIAL = (
    "Пространственный вариант: пять регионов на входе, 262 сут — MAE 104,6 против "
    "93,0 МВт·ч, Top-3 29,4 % против 34,9 %. Выбран локальный вариант."
)

PROS = [
    "Прямой прогноз на 24 часа одним проходом — ошибка не накапливается, как в рекурсии.",
    "Свёртки сами находят суточный и недельный профиль — без ручного конструирования признаков.",
]
CONS = [
    "Видит только прошлую нагрузку: нет погоды, календаря и соседей — хуже на праздниках и смене режима.",
    "Пики даются сложно (Top-1 12,6 %, Top-3 34,3 %); ежедневное переобучение — 269 запусков.",
]

NOTES = """Я делал прогноз почасового потребления Челябинской области на сутки вперёд одномерной свёрточной сетью, CNN 1D.

Идея простая. Мы показываем сети последнюю неделю нагрузки — 168 часов — и просим выдать 24 значения на завтра. Свёрточные фильтры работают как набор шаблонов: одни ловят утренний подъём, другие вечерний пик, третьи ночное плато. Дальше полносвязный слой собирает из этих признаков суточный профиль и сразу, одним проходом, выдаёт все 24 часа. Поэтому ошибка не накапливается, как было бы, если бы мы предсказывали час за часом.

Каждый день модель заново обучается только на прошлом — строго до начала прогнозных суток. Это честная проверка walk-forward, всего 269 суток. Из 24 значений я беру три максимума — это прогнозные пиковые часы.

Обучалась сеть по MSE, а качество я измерял по MAE — это и есть график по неделям. Средний MAE за 269 суток — 92,6 МВт·ч. Точнее всего модель на зимних неделях (минимум около 55), а летом ошибка растёт до 130–158 МВт·ч. Причина в том, что на входе только прошлая нагрузка: нет погоды, календаря и соседних регионов, поэтому аномальные недели сеть отрабатывает хуже.

Я также проверил вариант с пятью регионами — он оказался хуже (104,6 против 93,0 МВт·ч), поэтому оставил локальную модель. По пиковым часам Top-1 около 12,6 %, Top-3 — 34,3 %: уровень нагрузки сеть описывает хорошо, а точный час пика — сложнее.

Что было сделано: подготовил непрерывный часовой ряд, собрал окна по 168 часов → 24 часа, обучил и прогнал 269 ежедневных переобучений, посчитал MAE/MAPE/R²/Top-1/Top-3, сравнил локальный и пространственный варианты и построил график недельной ошибки."""

# Геометрия (в дюймах).
PANEL = dict(left=6.96, top=1.33, width=5.81, height=4.10)
HEAD_PANEL = dict(left=7.06, top=1.45, width=5.35, height=0.35)
CHART_BOX = dict(left=7.15, top=1.80, width=5.44)
SPAT_BOX = dict(left=7.15, top=5.02, width=5.44, height=0.38)

ROW_TOPS = (2.00, 3.03, 4.11)


def emu(inches: float) -> Emu:
    return Emu(int(round(inches * IN)))


def clear_extras(slide) -> None:
    for shape in list(slide.shapes):
        if shape.name.startswith("CNNX_"):
            shape._element.getparent().remove(shape._element)


def set_text(shape, text: str) -> None:
    frame = shape.text_frame
    paragraphs = frame.paragraphs
    runs = paragraphs[0].runs
    if runs:
        runs[0].text = text
        for run in runs[1:]:
            run._r.getparent().remove(run._r)
    else:
        paragraphs[0].text = text
    for paragraph in paragraphs[1:]:
        paragraph._p.getparent().remove(paragraph._p)


def write_line(shape, text: str, size: float, *, bold: bool | None = None,
               italic: bool | None = None, color=None) -> None:
    set_text(shape, text)
    for run in shape.text_frame.paragraphs[0].runs:
        run.font.size = Pt(size)
        run.font.name = "Arial"
        if bold is not None:
            run.font.bold = bold
        if italic is not None:
            run.font.italic = italic
        if color is not None:
            run.font.color.rgb = color


def place(shape, *, left=None, top=None, width=None, height=None) -> None:
    if left is not None:
        shape.left = emu(left)
    if top is not None:
        shape.top = emu(top)
    if width is not None:
        shape.width = emu(width)
    if height is not None:
        shape.height = emu(height)


def add_textbox(slide, name: str, *, left, top, width, height, wrap=True):
    box = slide.shapes.add_textbox(emu(left), emu(top), emu(width), emu(height))
    box.name = name
    frame = box.text_frame
    frame.word_wrap = wrap
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    return box


def add_picture(slide, name: str, path: Path, *, left, top, width):
    pic = slide.shapes.add_picture(str(path), emu(left), emu(top), width=emu(width))
    pic.name = name
    return pic


def update_slide(prs: Presentation) -> None:
    slide = prs.slides[SLIDE_INDEX]
    shapes = list(slide.shapes)
    accent = shapes[0].text_frame.paragraphs[0].runs[0].font.color.rgb
    clear_extras(slide)

    # --- Заголовок и подзаголовок ---
    write_line(shapes[0], TITLE, 36, bold=True)
    subtitle = shapes[4]
    write_line(subtitle, SUBTITLE, 11.5, italic=True, color=accent)
    place(subtitle, left=0.55, top=0.82, width=9.4, height=0.24)

    # --- Блок «Суть и особенности» ---
    heading = shapes[2]
    write_line(heading, HEADER, 21, bold=True)
    place(heading, left=0.55, top=1.34, width=6.35, height=0.46)

    label_shapes = (shapes[3], shapes[5], shapes[7])
    body_shapes = (None, shapes[6], shapes[8])
    first_body = add_textbox(
        slide, "CNNX_body0", left=2.03, top=ROW_TOPS[0] + 0.02, width=4.62, height=0.68
    )
    body_shapes = (first_body, shapes[6], shapes[8])

    for (label, text), label_shape, body_shape, top in zip(
        BLOCKS, label_shapes, body_shapes, ROW_TOPS
    ):
        write_line(label_shape, label, 16, bold=True, color=accent)
        place(label_shape, left=0.56, top=top, width=1.45, height=0.32)
        write_line(body_shape, text, 14.5)
        place(body_shape, left=2.03, top=top - 0.01, width=4.62, height=0.9)

    # --- Итог и плюсы/минусы ---
    stats = shapes[25]
    write_line(stats, STATS, 11, bold=True)
    place(stats, left=0.56, top=5.04, width=6.6, height=0.26)

    for shape, text, top in (
        (shapes[17], PROS[0], 6.02),
        (shapes[18], PROS[1], 6.70),
        (shapes[19], CONS[0], 6.02),
        (shapes[20], CONS[1], 6.70),
    ):
        write_line(shape, text, 14)
        place(shape, top=top)

    # Маркеры-квадраты выравниваем по первой строке текста.
    for marker, top in ((shapes[21], 6.09), (shapes[22], 6.77),
                        (shapes[23], 6.09), (shapes[24], 6.77)):
        marker.top = emu(top)

    # --- Правая панель «Качество прогноза» ---
    panel = shapes[9]
    place(panel, left=PANEL["left"], top=PANEL["top"],
          width=PANEL["width"], height=PANEL["height"])

    panel_head = shapes[10]
    write_line(panel_head, "Качество прогноза", 18, bold=True, color=accent)
    place(panel_head, left=HEAD_PANEL["left"], top=HEAD_PANEL["top"],
          width=HEAD_PANEL["width"], height=HEAD_PANEL["height"])

    add_picture(slide, "CNNX_quality", QUALITY,
                left=CHART_BOX["left"], top=CHART_BOX["top"], width=CHART_BOX["width"])

    spatial = add_textbox(
        slide, "CNNX_spatial",
        left=SPAT_BOX["left"], top=SPAT_BOX["top"],
        width=SPAT_BOX["width"], height=SPAT_BOX["height"],
    )
    write_line(spatial, SPATIAL, 9.5, color=accent)

    # Убираем старые текстовые заглушки внутри панели.
    for index in (11, 12, 13):
        element = shapes[index]._element
        if element.getparent() is not None:
            element.getparent().remove(element)

    # --- Заметки для рассказа ---
    notes = slide.notes_slide.notes_text_frame
    notes.text = NOTES


def main() -> None:
    parser = argparse.ArgumentParser(description="Сборка слайда CNN 1D в презентации")
    parser.add_argument("--deck", default=str(DEFAULT_DECK))
    args = parser.parse_args()

    deck = Path(args.deck)
    if not deck.exists():
        raise SystemExit(f"Не найдена презентация: {deck}")
    for asset in (QUALITY,):
        if not asset.exists():
            raise SystemExit(
                f"Не найдена картинка: {asset}\n"
                "Соберите: python models/metod1/code/plot_slide_quality.py"
            )

    prs = Presentation(str(deck))
    update_slide(prs)
    prs.save(str(deck))
    print(f"Готово: {deck}")


if __name__ == "__main__":
    main()
