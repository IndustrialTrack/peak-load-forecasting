# Прогнозирование пиковых часов электропотребления

Модуль сбора исторических данных СО ЕЭС и прогнозирования почасового
потребления на сутки вперёд с выделением трёх наиболее нагруженных часов.
Целевой регион — Челябинская область; в пространственных экспериментах
используются регионы 33, 57, 71, 75 и 94.

## Команда и роли

| Участник | Группа | Метод | Папка |
|---|---|---|---|
| Дивиченская А. А. | ЕТ-243 | N-HITS | [`models/metod5`](models/metod5/) |
| Пугач С. Е. | ЕТ-243 | CNN 1D | [`models/metod1`](models/metod1/) |
| Никитин А. С. | ЕТ-212 | LightGBM | [`models/metod2`](models/metod2/) |
| Вайнерт А. С. | ЕТ-213 | SARIMA | [`models/metod3`](models/metod3/) |
| Кротиков Я. Е. | ЕТ-213 | Prophet | [`models/metod4`](models/metod4/) |

## Результаты (обновлено 2026-12-11)

| Метод | Участник | Режим и период | MAE, МВт·ч | MAPE, % | Top-3, % | R² | Результаты |
|---|---|---|---:|---:|---:|---:|---|
| CNN 1D | Пугач С. Е. | локальный walk-forward, 2026-01-01 — 2026-09-26 (269 суток) | 92,6451 | 2,3501 | 34,3247 | 0,9192 | [`summary`](models/metod1/results/summary_local_wf_2026-01_2026-09.csv) · [`report`](models/metod1/report.md) |
| CNN 1D | Пугач С. Е. | пространственный walk-forward, 2026-01-01 — 2026-09-19 (262 суток) | 104,6441 | 2,5766 | 29,3893 | 0,9004 | [`summary`](models/metod1/results/spatial_expanding_2026/summary_multi_wf_2026-01_2026-09.csv) |
| LightGBM | Никитин А. С. | локальный walk-forward, 2026-01-01 — 2026-09-19 (262 суток) | 78,3018 | 1,9455 | 38,1679 | 0,9444 | [`metrics.csv`](models/metod2/results/metrics.csv) · [`report`](models/metod2/report.md) |
| LightGBM | Никитин А. С. | пространственный walk-forward, 2026-01-01 — 2026-09-19 (262 суток) | 78,8224 | 1,9577 | 38,2952 | 0,9437 | [`metrics.csv`](models/metod2/results/metrics.csv) |
| LightGBM | Никитин А. С. | годовой прогноз, 2026-01-01 — 2026-09-19 | 154,4886 | 3,7405 | 36,6412 | 0,7866 | [`metrics.csv`](models/metod2/results/metrics.csv) |
| SARIMA/SARIMAX + календарь | Вайнерт А. С. | walk-forward D+1, 2026-01-01 — 2026-09-26 (269 суток) | 90,1836 | 2,2413 | 33,4572 | 0,9248 | [`metrics.csv`](models/metod3/results/metrics.csv) · [`report`](models/metod3/report.md) |
| Prophet | Кротиков Я. Е. | walk-forward, 2026-01-01 — 2026-09-18 (261 сутки) | 108,1717 | 2,6776 | 26,8199 | 0,8967 | [`metrics_75.csv`](models/metod4/results/metrics_75.csv) · [`report`](models/metod4/report.md) |
| N-HITS | Дивиченская А. А. | локальный walk-forward, 2026-01-01 — 2026-09-26 (269 суток) | 90,49 | 2,25 | 34,32 | — | [`metrics_report.csv`](models/metod5/results/local_expanding_2026/metrics_report.csv) · [`report`](models/metod5/report.md) |
| N-HITS | Дивиченская А. А. | пространственный walk-forward, 2026-01-01 — 2026-09-19 (262 суток) | 88,1186 | 2,1894 | 34,4784 | 0,9292 | [`summary`](models/metod5/results/spatial_expanding_2026/summary_multi_wf_2026-01_2026-09.csv) · [`report`](models/metod5/report.md) |

Примечания. Для локального N-HITS указан строгий Top-3 hit-rate; R², Top-1
и Top-5 в историческом прогоне не рассчитывались. Пространственный N-HITS
посчитан через `lib.metrics` и содержит полный набор метрик.

Пространственный вариант N-HITS (четыре соседних региона как `hist_exog`)
на общем для пяти регионов окне 01.01–19.09.2026 (262 суток) даёт
MAE **88,12 МВт·ч**, MAPE **2,19 %**, Top-3 **34,48 %** и R² **0,929**.
На тех же датах это немного лучше локального N-HITS (MAE 90,34 МВт·ч,
MAPE 2,24 %, Top-3 34,35 %); подробности —
[`comparison_local_vs_spatial.csv`](models/metod5/results/spatial_expanding_2026/comparison_local_vs_spatial.csv).

SARIMAX дополнительно прогнан по всем пяти регионам выгрузки тем же
протоколом: nMAE 1,0–3,6 %, R² 0,90–0,99, Top-3 33–55 %; против
сезонно-наивного прогноза «сутки назад» — лучше по MAE в 4 регионах из 5.
Подробности — [`results/regions/summary.md`](models/metod3/results/regions/summary.md).

Полная сводка и сравнение методов: [`RESULTS.md`](RESULTS.md).

## Структура репозитория

```text
energy1/
├── README.md
├── RESULTS.md
├── requirements.txt
├── data/
│   ├── raw/                  # сырые выгрузки по регионам
│   └── clean/                # очищенные часовые ряды
├── lib/                      # общие модули
│   ├── preprocessing.py      # единая предобработка
│   ├── split.py              # единый train/test split
│   └── metrics.py            # единые метрики
├── utils/
│   └── prepare_data.py       # подготовка данных
├── models/
│   ├── metod1/               # CNN 1D
│   ├── metod2/               # LightGBM
│   ├── metod3/               # SARIMA
│   ├── metod4/               # Prophet
│   └── metod5/               # N-HITS
└── docs/                     # текстовые отчёты по методам
```

## Как воспроизвести

Установка зависимостей и подготовка данных:

```bash
python -m pip install -r requirements.txt
python -m utils.prepare_data
```

CNN 1D:

```bash
python models/metod1/code/LearnCNN.py
python models/metod1/code/evaluate.py
python models/metod1/code/LearnCNN_MultiRegion.py --workers 8
```

LightGBM:

```bash
python -m models.metod2.forecast --year-ahead
python -m models.metod2.forecast
python -m models.metod2.spatial_forecast
python -m models.metod2.evaluate
```

SARIMA, Prophet и N-HITS: команды запуска и параметры приведены в README
методов — [`models/metod3/README.md`](models/metod3/README.md),
[`models/metod4/README.md`](models/metod4/README.md),
[`models/metod5/README.md`](models/metod5/README.md).

N-HITS запускается ноутбуками в Colab/Jupyter:

* локальный вариант (только Челябинская область) —
  [`nhits_training.ipynb`](models/metod5/nhits_training.ipynb);
* пространственный вариант (четыре соседних региона как `hist_exog`) —
  [`nhits_spatial.ipynb`](models/metod5/nhits_spatial.ipynb).

## Ссылки на все результаты

- [Сводный файл результатов](RESULTS.md)
- CNN 1D: [README](models/metod1/README.md) · [отчёт](models/metod1/report.md) · [результаты](models/metod1/results/)
- LightGBM: [README](models/metod2/README.md) · [отчёт](models/metod2/report.md) · [результаты](models/metod2/results/)
- SARIMA: [README](models/metod3/README.md) · [метрики](models/metod3/results/metrics.csv) · [отчёт](models/metod3/report.md) · [прогноз](models/metod3/results/forecast_2026_improved_hourly.csv)
- Prophet: [README](models/metod4/README.md) · [отчёт](models/metod4/report.md) · [результаты](models/metod4/results/)
- N-HITS: [README](models/metod5/README.md) · [локальный ноутбук](models/metod5/nhits_training.ipynb) · [пространственный ноутбук](models/metod5/nhits_spatial.ipynb) · [локальные результаты](models/metod5/results/local_expanding_2026/) · [пространственные результаты](models/metod5/results/spatial_expanding_2026/)
- Общие артефакты: [очищенные данные](data/clean/) · [общие модули](lib/)

## Ограничения текущей версии

- Методы 1, 2, 3, 4 и 5 используют общие модули `lib/preprocessing.py`,
  `lib/split.py`, `lib/metrics.py`; метод 3 при другом API общего `lib/`
  берёт совместимую копию `models/metod3/_lib/`.
- Полный календарный год не оценён: фактические данные заканчиваются
  2026-09-27, поэтому во всех методах доступно 261–269 полных суток.
- У Prophet нет графиков в `results/`.

## Заказчик

ООО «ТЕРА».
