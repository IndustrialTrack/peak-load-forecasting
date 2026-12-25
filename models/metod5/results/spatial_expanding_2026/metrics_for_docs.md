# N-HITS, пространственный вариант (авто-сводка)

Период: 2026-01-01–2026-09-19, полных суток: 262, регионы-соседи:
electricity_33, electricity_57, electricity_71, electricity_94.

## Строка для README.md

| N-HITS | Дивиченская А. А. | пространственный walk-forward, 01.01.2026–19.09.2026 (262 суток) | 88.1186 | 2.1894 | 34.4784 | 0.9292 | [`summary`](models/metod5/results/spatial_expanding_2026/summary_multi_wf_2026-01_2026-09.csv) |

## Строка для RESULTS.md

| N-HITS, пространственный walk-forward, 4 региона | Дивиченская А. А., ЕТ-243 | 01.01.2026–19.09.2026, 262 сут | 88.1186 | 111.6749 | 2.1894 | 0.9292 | 13.3588 | 34.4784 | 49.0840 | 2.7279 | [`summary`](models/metod5/results/spatial_expanding_2026/summary_multi_wf_2026-01_2026-09.csv) |

## Локально vs пространственно

   metric    local  spatial   delta  relative_%
      MAE  90.3382  88.1186 -2.2196     -2.4570
     RMSE 115.1997 111.6749 -3.5249     -3.0598
     MAPE   2.2408   2.1894 -0.0514     -2.2951
       R2      NaN   0.9292     NaN         NaN
     WAPE      NaN   2.1665     NaN         NaN
 Top1_hit      NaN  13.3588     NaN         NaN
 Top3_hit  34.3504  34.4784  0.1280      0.3726
 Top5_hit      NaN  49.0840     NaN         NaN
Peak_MAPE      NaN   2.7279     NaN         NaN
 Peak_MAE      NaN 116.9475     NaN         NaN
