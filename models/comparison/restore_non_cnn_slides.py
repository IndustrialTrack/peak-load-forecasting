"""Возвращает слайды, кроме CNN (индекс 4), к состоянию из чистой копии.

Правки, задевшие слайды 2 (пропавшая сноска про Prophet) и 3 (футер
«Бейзлайны: …»), откатываются до исходного вида. Слайд 4 (CNN 1D) и все
остальные остаются как есть. Источник «как было» —
%TEMP%\\itog_backup.pptx (чистая копия до правок CNN-слайда).

Запуск из корня репозитория (презентация должна быть закрыта):
    python models/comparison/restore_non_cnn_slides.py
"""

from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "Прогнозирование_электро_потребления_итог.pptx"
BACKUP = Path(r"C:\Users\savva\AppData\Local\Temp\itog_backup.pptx")

CNN_INDEX = 4


def sig(shapes):
    out = []
    for sh in shapes:
        t = sh.text_frame.text if sh.has_text_frame else ""
        out.append((str(sh.shape_type), round(sh.left / 914400, 3),
                    round(sh.top / 914400, 3), round(sh.width / 914400, 3),
                    round(sh.height / 914400, 3), t))
    return out


def replace_shape(cur_shape, bak_shape):
    """Заменяет фигуру в текущем слайде копией из бэкапа (в том же месте)."""
    old = cur_shape._element
    new = copy.deepcopy(bak_shape._element)
    old.addnext(new)
    old.getparent().remove(old)


def insert_before(cur_shape, bak_shape):
    """Вставляет фигуру из бэкапа перед указанной текущей фигурой."""
    ref = cur_shape._element
    new = copy.deepcopy(bak_shape._element)
    ref.addprevious(new)


def main() -> None:
    if not BACKUP.exists():
        raise SystemExit(f"Нет бэкапа: {BACKUP}")

    cur = Presentation(str(DECK))
    bak = Presentation(str(BACKUP))

    for idx in range(len(cur.slides)):
        if idx == CNN_INDEX:
            continue
        cur_s = cur.slides[idx]
        bak_s = bak.slides[idx]
        if sig(cur_s.shapes) == sig(bak_s.shapes):
            continue

        # Синхронизируем по сигнатуре: идём по фигурам бэкапа и приводим
        # текущий слайд к тому же набору/тексту.
        cur_shapes = list(cur_s.shapes)
        bak_shapes = list(bak_s.shapes)

        # 1) Фигуры бэкапа, отсутствующие в текущем (по сигнатуре) — вставляем.
        cur_sigs = [sig([s])[0] for s in cur_shapes]
        for bi, bsh in enumerate(bak_shapes):
            bsig = sig([bsh])[0]
            if bsig in cur_sigs:
                continue
            # вставляем перед фигурой текущего, которая идёт в бэкапе следующей
            inserted = False
            for bj in range(bi + 1, len(bak_shapes)):
                nxt = sig([bak_shapes[bj]])[0]
                if nxt in cur_sigs:
                    insert_before(cur_shapes[cur_sigs.index(nxt)], bsh)
                    inserted = True
                    break
            if not inserted:
                # в конец
                cur_s.shapes._spTree.append(copy.deepcopy(bsh._element))
            cur_shapes = list(cur_s.shapes)
            cur_sigs = [sig([s])[0] for s in cur_shapes]

        # 2) Совпадающие по позиции, но с другим текстом — заменяем на версию бэкапа.
        cur_shapes = list(cur_s.shapes)
        cur_sigs = [sig([s])[0] for s in cur_shapes]
        for bsh in bak_shapes:
            bsig = sig([bsh])[0]
            if bsig in cur_sigs:
                continue
            # ищем «почти совпадающую» по геометрии фигуру
            bgeo = bsig[:5]
            for ci, csig in enumerate(cur_sigs):
                if csig[:5] == bgeo:
                    replace_shape(cur_shapes[ci], bsh)
                    break
            cur_shapes = list(cur_s.shapes)
            cur_sigs = [sig([s])[0] for s in cur_shapes]

    cur.save(str(DECK))
    print("Готово:", DECK)


if __name__ == "__main__":
    main()
