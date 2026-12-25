"""Общие модули команды.

Все методы обязаны использовать эти модули, чтобы предобработка,
train/test split и метрики были одинаковыми (Задача 1).
"""

from . import metrics, preprocessing, split

__all__ = ["metrics", "preprocessing", "split"]
