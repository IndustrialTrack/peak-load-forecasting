# Архив исходных материалов метода 3

Здесь лежат файлы, из которых собран рабочий пайплайн, и старые сводки.
**Они не являются источником чисел для `RESULTS.md`.** Канонические
метрики пересчитываются `models/metod3/evaluate.py` из сохранённых
прогнозов через `lib/metrics.py`.

| Файл | Происхождение |
|---|---|
| `sarima_baseline_original.py` | исходный `sarima.py` (baseline, 2026) |
| `sarima_v1_original.py` | промежуточная версия с фильтрацией параметров |
| `sarima_v2_original.py` | исходный improved-пайплайн (`sarima v2.py`) |
| `sarima_1week_original.py` | ранний эксперимент на 1 неделе (`SARIMA.py`) |
| `metrics_2026_summary_original.csv` | старая сводка baseline |
| `metrics_2026_improved_summary_original.csv` | старая сводка improved |
| `model_comparison_metrics_original.csv` | старая сравнительная сводка |
| `sarima_params_cache_original.json` | старый кеш параметров baseline |

Расхождения со старыми сводками объясняются тем, что старые скрипты
по-разному считали фактические часы (в частности, включали неполные
сутки). В текущем протоколе Top-N и MAPE пиковых часов считаются только
по полным суткам, а общие метрики — по всем часам с известным фактом.
