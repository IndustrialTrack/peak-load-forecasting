# Участник, реализовавший метод: Дивиченская Александра Андреевна, группа ЕТ-243

# Прогнозирование пиковых часов электропотребления, h = 24

## Что делает
Модель N-HiTS (neuralforecast) прогнозирует почасовое потребление
на сутки вперёд и позволяет выделить топ-3 пиковых часа.
Регион: 75 (Челябинская область). Данные: 1 час, 2022-01-01 … 2026-09-26.

Реализованы два варианта:

* **локальный** — используется только история Челябинской области
  (`nhits_training.ipynb`);
* **пространственный** — к истории области добавляются четыре соседних
  региона как исторические экзогенные признаки (`nhits_spatial.ipynb`).

## Общие модули проекта
Метод использует единые скрипты из `lib/`, а не собственные реализации:

* `lib.preprocessing` — загрузка и очистка ряда (`load_region_series`),
  календарные признаки и праздники РФ (`add_calendar`);
* `lib.split` — границы train/test (`TRAIN_START`, `TEST_START`, `TEST_END`),
  окно истории и горизонт (`WINDOW_SIZE`, `FORECAST_HORIZON`), прогнозные
  сутки (`iter_walk_forward`, `history_before`);
* `lib.metrics` — MAE, RMSE, MAPE, R², WAPE, Top-N hit rate, Peak MAPE/MAE
  и сохранение артефактов (`evaluate_frame`, `save_artifacts`).

## Метод
Схема расширяющегося окна с переобучением (`cross_validation`, `refit=True`).
Каждая прогнозная дата получает свою модель, обученную строго на данных до предыдущих суток,
поэтому утечки из будущего нет.

## Параметры модели
| Параметр | Значение | Почему |
|---|---|---|
| `h` | 24 | горизонт ровно сутки |
| `input_size` | 168 | 7 суток истории, суточный и недельный цикл |
| `scaler_type` | `standard` | нормировка каждого входного окна |
| `loss` | MAE | совпадает с целевой метрикой |
| `max_steps` | 1000 | подобрано на пробном прогоне |
| `batch_size (windows)` | 1024 | скорость на T4 |
| `refit` | `True` | переобучение на каждые сутки |
| `step_size` | 24 | окна идут встык, без пересечений |

## Признаки (futr_exog, известны на 24 ч вперёд)
`hour_sin/cos`, `dow_sin/cos`, `is_weekend`, `doy_sin/cos`, `month_sin/cos`, `is_holiday`, `is_holiday_around`.
Календарные признаки `is_weekend`, `is_holiday`, `is_pre_holiday`, `is_post_holiday`
формируются общим модулем `lib.preprocessing.add_calendar`.

## Пространственный вариант

Ноутбук [`nhits_spatial.ipynb`](nhits_spatial.ipynb) повторяет локальную
схему, но дополнительно использует почасовые ряды четырёх соседних
регионов: 33, 57, 71 и 94. Они передаются в N-HiTS как
`hist_exog_list`, то есть модель видит их только в истории до cut-off,
без утечки из будущего. Календарные признаки остаются `futr_exog`.

Период оценки — 2026-01-01 … 2026-09-19 (262 полных суток). Ограничение
связано с общим календарём пяти регионов: у региона 57 фактические
данные заканчиваются 2026-09-19 11:00, поэтому более поздние сутки
нельзя честно оценить для всех рядов. Локальный вариант на тех же датах
сравнивается в `comparison_local_vs_spatial.csv`.

Параметры модели и схема валидации совпадают с локальным вариантом:
`h=24`, `input_size=168`, `max_steps=1000`, `scaler_type="standard"`,
`loss=MAE`, `refit=True`, `step_size=24`.

Результаты лежат в [`results/spatial_expanding_2026/`](results/spatial_expanding_2026/):
сводные, дневные и часовые метрики, месячная разбивка, графики
`lib.metrics`, `metrics_per_refit_spatial.png`,
`comparison_local_vs_spatial.csv`, `metrics_for_docs.md` и
`config_spatial.json`.

## Метрики
MAE, RMSE, MAPE, R², WAPE, Top-1/3/5 hit rate, Peak MAPE/MAE.
Сравнение с бейзлайном «тот же час неделю назад» (Naive) считается теми же
функциями `lib.metrics`.

## Как запустить
1. Склонировать репозиторий `energy1` (в Colab — например, в `/content/energy1`)
   или запустить Jupyter из корня репозитория.
2. Открыть `models/metod5/nhits_training.ipynb` (локальный вариант) или
   `models/metod5/nhits_spatial.ipynb` (пространственный).
3. Runtime → T4 GPU (для Colab).
4. Запустить ячейки сверху вниз. По умолчанию читается
   `data/clean/electricity_75.csv`; локальные результаты пишутся в
   `models/metod5/results/local_expanding_2026/`, пространственные — в
   `models/metod5/results/spatial_expanding_2026/`.
5. При необходимости путь к данным и папке результатов можно переопределить
   переменными окружения `NHITS_DATA_PATH`, `NHITS_OUT_DIR` и
   `NHITS_SPATIAL_OUT_DIR`.

Полный пространственный прогон занимает около 1,5–2 часов на T4 и около
8 часов на MacBook M1. Для быстрой проверки кода задайте
`NHITS_MAX_TEST_DAYS=3` и `NHITS_MAX_STEPS=50` — ноутбук посчитает только
несколько суток и не перезапишет полные результаты.

В Colab удобный порядок такой:

1. загрузить/склонировать репозиторий и открыть
   `models/metod5/nhits_spatial.ipynb`;
2. Runtime → Change runtime type → T4 GPU;
3. выполнить ячейки сверху вниз;
4. после завершения забрать `results/spatial_expanding_2026/` и, если нужно,
   перенести файлы в локальный репозиторий.

Для долгого (ночного) прогона надёжнее сразу писать результаты на Google
Drive: раскомментируйте блок в первой ячейке ноутбука и укажите
`NHITS_SPATIAL_OUT_DIR` внутри `MyDrive`. Тогда промежуточные части
`parts_rTrue/` сохраняются на Диске и переживают отключение среды Colab.
Последняя ячейка ноутбука копирует всю папку результатов на Google Drive
(или подтверждает, что они уже там).

Промежуточные прогнозы сохраняются по частям, поэтому прерывание сессии
не приводит к потере расчёта.

## Результаты

Результаты разложены по двум папкам:

| Вариант | Папка | Период | MAE, МВт·ч | MAPE, % | Top-3, % |
|---|---|---|---:|---:|---:|
| Локальный | [`results/local_expanding_2026/`](results/local_expanding_2026/) | 01.01–26.09.2026, 269 сут | 90.49 | 2.25 | 34.32 |
| Пространственный | [`results/spatial_expanding_2026/`](results/spatial_expanding_2026/) | 01.01–19.09.2026, 262 сут | **88.12** | **2.19** | **34.48** |

На общем 262-суточном окне пространственный вариант улучшает локальный
по MAE на 2.46 % (90.34 → 88.12), RMSE — на 3.06 %, MAPE — на 2.30 %;
Top-3 меняется в пределах +0.37 п.п. Полное сравнение —
[`comparison_local_vs_spatial.csv`](results/spatial_expanding_2026/comparison_local_vs_spatial.csv).

Локальный прогон (269 суток) сохранён в старом формате метрик:
`metrics_report.csv`, `metrics_per_refit.csv`, `metrics_per_refit.png`.
В нём не рассчитывались R², WAPE, Top-1 и Top-5. При повторном запуске
`nhits_training.ipynb` в ту же папку пишутся единые артефакты `lib.metrics`
(`summary_local_wf_...`, `daily_local_wf_...`, `hourly_local_wf_...`,
`monthly_local_wf_...` и графики).

Пространственный прогон содержит:

* `summary_multi_wf_2026-01_2026-09.csv`, `daily_...`, `hourly_...`,
  `monthly_...` — метрики и прогнозы;
* `plot_period_...png`, `plot_daily_...png`, `plot_monthly_...png` —
  графики `lib.metrics`;
* `plot_local_vs_spatial.png`, `comparison_local_vs_spatial.csv` —
  сравнение с локальным вариантом на одном окне;
* `metrics_report_spatial.csv`, `metrics_per_refit_spatial.csv`,
  `metrics_per_refit_spatial.png` — сводка и качество по переобучениям;
* `metrics_for_docs.md`, `config_spatial.json`,
  `predictions_2026_spatial.csv`.

Полный отчёт: [`report.md`](report.md).
