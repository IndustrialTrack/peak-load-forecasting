# Локальный N-HITS: walk-forward, 2026

Регион — Челябинская область (75). Период оценки — 2026-01-01 … 2026-09-26
(269 полных суток). Схема — expanding walk-forward с ежедневным
переобучением (`refit=True`, `step_size=24`), окно истории 168 часов,
горизонт 24 часа.

## Файлы

| Файл | Содержимое |
|---|---|
| `metrics_report.csv` | сводные метрики N-HiTS и Naive: MAE, RMSE, MAPE, Bias, Top-3, Top-3 ±1 ч, «пик в топ-3», ошибка амплитуды пика |
| `metrics_per_refit.csv` | метрики по каждому из 269 переобучений (суток) |
| `metrics_per_refit.png` | MAE / Bias / Top-3 Hit по переобучениям |

## Важно о формате

Этот прогон выполнен до перехода метода на общие модули `lib.metrics`,
поэтому в `metrics_report.csv` нет R², WAPE, Top-1 и Top-5, а названия
колонок отличаются от единых артефактов проекта.

При повторном запуске [`nhits_training.ipynb`](../../nhits_training.ipynb)
результаты пишутся в эту же папку и дополняются едиными файлами
`summary_local_wf_2026-01_2026-09.csv`, `daily_local_wf_...`,
`hourly_local_wf_...`, `monthly_local_wf_...` и графиками `plot_*_local_wf_*`.
