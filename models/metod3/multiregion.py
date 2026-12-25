"""Мультирегиональный прогон метода 3 (SARIMAX + календарь).

Тот же протокол, что и в ``sarima_calendar.py``:

* обучение 2022-01-01 — 2025-12-31, оценка — 2026;
* walk-forward D+1 (шаг 24 ч), скользящая история 60 суток;
* сезонность m = 24, календарные регрессоры (выходной + one-hot дня недели);
* порядки подбираются один раз на регион и кешируются;
* пиковый режим: Monte-Carlo Top-3.

Отличие — цикл по всем сырым файлам ``data/raw/electricity_*.csv``.
Результаты: ``models/metod3/results/regions/``

* ``<slug>_forecast_hourly.csv`` — почасовой прогноз;
* ``metrics/<slug>.json`` — метрики региона;
* ``params_cache/<slug>.json`` — подобранные порядки;
* ``by_region.csv`` — сводка (собирается из ``metrics/*.json``).

Скрипт рассчитан и на параллельный запуск по одному региону на процесс,
поэтому каждый регион пишет только свои файлы.

Запуск из корня репозитория:

    python models/metod3/multiregion.py                       # все регионы
    python models/metod3/multiregion.py --only kirovskaya_oblast
    python models/metod3/multiregion.py --limit-steps 6 --sims 500   # дым-тест
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:  # общий lib команды
    from lib.metrics import evaluate_forecast  # noqa: E402
    from lib.preprocessing import load_series, read_raw, region_slug  # noqa: E402
    from lib.split import (  # noqa: E402
        HISTORY_WINDOW_HOURS,
        SEASONALITY_M,
        iter_forecast_steps,
        train_test_split,
    )
except ImportError:  # у lib в репозитории другой API — берём копию из _lib
    from _lib.metrics import evaluate_forecast  # noqa: E402
    from _lib.preprocessing import load_series, read_raw, region_slug  # noqa: E402
    from _lib.split import (  # noqa: E402
        HISTORY_WINDOW_HOURS,
        SEASONALITY_M,
        iter_forecast_steps,
        train_test_split,
    )

warnings.filterwarnings("ignore")

RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "models" / "metod3" / "results" / "regions"
CACHE_DIR = OUT_DIR / "params_cache"
METRICS_DIR = OUT_DIR / "metrics"
SUMMARY_FILE = OUT_DIR / "by_region.csv"

FORECAST_STEP = 24
PARAMS_LOOKBACK_DAYS = 28
ORDER_SEARCH_BUDGET_S = 330
PARAMS_FIT_MEMORY_LIMIT_MB = 700
DEFAULT_ORDER = (2, 1, 1)
DEFAULT_SEASONAL_ORDER = (3, 1, 0, 24)

# Порядок перебора: сначала простые модели, затем сложнее. Так при
# исчерпании бюджета поиска мы всё равно покрываем разные формы сезонности.
SEASONAL_GRID = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (2, 1)]
ARMA_GRID = [(1, 1), (0, 1), (1, 0), (2, 0), (2, 1), (0, 2), (2, 2), (1, 2)]

REGION_ORDER = [
    "kirovskaya_oblast",
    "udmurtskaya_respublika",
    "permsky_krai",
    "chelyabinsk_oblast",
    "tyumenskaya_oblast",
]

# Регионы, которые уже посчитаны каноническим пайплайном метода
# ``sarima_calendar.py`` и берутся оттуда без повторного фита.
CANONICAL_FORECASTS = {
    "chelyabinsk_oblast":
        ROOT / "models" / "metod3" / "results" / "forecast_2026_improved_hourly.csv",
}


def build_calendar_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Календарные признаки: выходной и one-hot дня недели (база — пн)."""
    dow = index.dayofweek
    exog = pd.DataFrame(index=index)
    exog["is_weekend"] = (dow >= 5).astype(float)
    for day in range(1, 7):
        exog[f"dow_{day}"] = (dow == day).astype(float)
    return exog


# --- кеш порядков (по одному файлу на регион: безопасно при параллельном запуске)

def _cache_path(slug: str) -> Path:
    return CACHE_DIR / f"{slug}.json"


def get_order(train: pd.Series, exog: pd.DataFrame, region: str, slug: str) -> tuple:
    """Порядки SARIMAX: кеш → перебор по AIC на хвосте истории.

    ``pmdarima.auto_arima`` в этом окружении неприемлемо медленный, поэтому
    используется эквивалентный по смыслу перебор небольшой сетки через
    ``statsmodels``: d выбирается тестом Дики—Фуллера, D = 1 (как в
    каноническом методе), p/q/P/Q — по минимальному AIC на 28 сутках.
    """
    path = _cache_path(slug)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        print(f"[{region}] порядки из кеша: {tuple(cached['order'])} x "
              f"{tuple(cached['seasonal_order'])}")
        return tuple(cached["order"]), tuple(cached["seasonal_order"])

    from statsmodels.tsa.stattools import adfuller

    lookback = 24 * PARAMS_LOOKBACK_DAYS
    y = train.iloc[-lookback:].astype(float)
    x = exog.iloc[-lookback:]

    try:
        d = 1 if adfuller(y, autolag="AIC")[1] > 0.05 else 0
    except Exception:  # noqa: BLE001
        d = 1
    D = 1

    best_aic = np.inf
    best = (DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER)
    t0 = time.time()
    tried = 0
    stop = False
    for P, Q in SEASONAL_GRID:
        for p, q in ARMA_GRID:
            tried += 1
            try:
                model = SARIMAX(
                    y, exog=x, order=(p, d, q),
                    seasonal_order=(P, D, Q, SEASONALITY_M),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                res = model.fit(disp=False, maxiter=50)
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best_aic = res.aic
                    best = ((p, d, q), (P, D, Q, SEASONALITY_M))
            except Exception:  # noqa: BLE001 - модель может не сойтись
                continue

            if tried % 5 == 0:
                print(f"  [{region}] перебор: {tried} моделей, "
                      f"{time.time() - t0:.0f} c, AIC={best_aic:.1f}")
            if time.time() - t0 > ORDER_SEARCH_BUDGET_S:
                print(f"  [{region}] бюджет перебора исчерпан на {tried} моделях")
                stop = True
                break
        if stop:
            break

    order, seasonal_order = best
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"region": region, "order": list(order),
             "seasonal_order": list(seasonal_order), "aic": best_aic,
             "models_tried": tried},
            ensure_ascii=False, indent=4,
        ),
        encoding="utf-8",
    )
    print(f"[{region}] порядки подобраны за {time.time() - t0:.1f} c "
          f"({tried} моделей): {order} x {seasonal_order}, AIC={best_aic:.1f}")
    return order, seasonal_order


def simulate_top3_probabilities(fc, pred_mean: np.ndarray, n_steps: int,
                                n_sims: int, mode: str = "plain") -> np.ndarray:
    """Вероятность попадания часа в Top-3 по сценариям Монте-Карло.

    ``mode="integrate"`` — прогноз получен в форме с простым дифференцированием:
    ошибки интегрируются к уровню (кумулятивная сумма), а сценарии берутся
    независимыми по часам (диагональ интегральной ковариации).
    """
    sims = None
    try:
        if mode == "integrate":
            se = np.sqrt(np.cumsum(np.asarray(fc.var_pred_mean, dtype=float)))
            sims = np.random.normal(pred_mean, np.clip(se, 1e-6, None),
                                    size=(n_sims, n_steps))
        else:
            cov = fc.cov_pred_mean
            if cov is not None and np.shape(cov) == (n_steps, n_steps):
                cov_mat = np.asarray(cov, dtype=float)
                cov_mat = 0.5 * (cov_mat + cov_mat.T) + np.eye(n_steps) * 1e-6
                sims = np.random.multivariate_normal(pred_mean, cov_mat, size=n_sims)
    except Exception:  # noqa: BLE001 - падаем в независимые ошибки
        sims = None

    if sims is None:
        se = np.sqrt(np.asarray(fc.var_pred_mean, dtype=float))
        sims = np.random.normal(pred_mean, np.clip(se, 1e-6, None),
                                size=(n_sims, n_steps))

    top3_idx = np.argsort(sims, axis=1)[:, -3:]
    return np.bincount(top3_idx.ravel(), minlength=n_steps) / n_sims


def forecast_by_integration(history: pd.Series, history_exog: pd.DataFrame,
                            step_exog: pd.DataFrame, params, order: tuple,
                            seasonal_order: tuple):
    """Прогноз через форму с простым дифференцированием + интеграция к уровню.

    Возвращает ``(mean, forecast_obj, "integrate")``. Средний прогноз
    совпадает с обычной формой (проверено), дисперсии интегрируются
    кумулятивной суммой.
    """
    model = SARIMAX(
        history, exog=history_exog, order=order, seasonal_order=seasonal_order,
        simple_differencing=True,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    res = model.filter(params)
    fc = res.get_forecast(steps=len(step_exog), exog=step_exog)

    y = history.to_numpy(dtype=float)
    steps = len(step_exog)
    s = seasonal_order[3]
    d = order[1]
    D = seasonal_order[1]
    if (d, D) != (1, 1) or s <= 0 or len(y) < s + 1:
        raise ValueError(
            f"интеграция реализована для (1-B)(1-B^s); получено d={d}, D={D}, s={s}"
        )

    # w_T = y_T - y_{T-s};  y_{T+k} = y_{T+k-s} + w_T + sum_{j<=k} z_j
    level_base = np.array([y[len(y) - s + k] for k in range(steps)])
    w_T = y[-1] - y[-1 - s]

    diffs = fc.predicted_mean
    if isinstance(diffs, pd.Series):
        diffs = diffs.to_numpy(dtype=float)
    mean = level_base + w_T + np.cumsum(np.asarray(diffs, dtype=float))
    return mean, fc, "integrate"


def fit_parameters(train: pd.Series, exog: pd.DataFrame, order: tuple,
                   seasonal_order: tuple, region: str,
                   force_simple: bool = False) -> tuple:
    """Оценивает параметры на всей обучающей истории.

    Обычная форма (``simple_differencing=False``) требует массива
    ``k_states x k_states x nobs``: для Челябинска это 2,5 ГБ, для Тюмени —
    1,4 ГБ, что при нескольких процессах приводит к ``MemoryError``.
    Поэтому при превышении бюджета параметры оцениваются в эквивалентной
    форме с простым дифференцированием (набор параметров тот же), а
    прогноз затем строится так же — см. ``forecast_by_integration``.

    Возвращает ``(params, forecast_mode)``.
    """
    t0 = time.time()
    base = SARIMAX(
        train, exog=exog, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    k_states = int(base.k_states)
    need_mb = k_states * k_states * len(train) * 8 / 2 ** 20
    print(f"  оценивание параметров: {k_states} состояний, "
          f"~{need_mb:.0f} МБ рабочей памяти")

    if not force_simple and need_mb <= PARAMS_FIT_MEMORY_LIMIT_MB:
        try:
            res = base.fit(disp=False)
            params = res.params
            del res
            print(f"  параметры оценены на полной истории: "
                  f"{time.time() - t0:.1f} c")
            return params, "plain"
        except (MemoryError, np.core._exceptions._ArrayMemoryError):
            print(f"  [{region}] MemoryError, повторяю в форме "
                  f"simple_differencing")
            gc.collect()
    else:
        print(f"  [{region}] форма слишком требовательна к памяти, "
              f"беру simple_differencing")

    del base
    gc.collect()

    base = SARIMAX(
        train, exog=exog, order=order, seasonal_order=seasonal_order,
        simple_differencing=True,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    res = base.fit(disp=False)
    params = res.params
    del res, base
    gc.collect()
    print(f"  параметры оценены (simple_differencing, полная история): "
          f"{time.time() - t0:.1f} c")
    return params, "integrate"


def run_region(raw_path: Path, *, n_sims: int, limit_steps: int | None,
               seed: int) -> dict | None:
    t_start = time.time()
    series, region = load_series(raw_path)
    slug = region_slug(region, raw_path.name)
    split = train_test_split(series)
    train, test_actual, test_index = split.train, split.test_actual, split.test_index

    print(f"\n=== {region} ({slug}) ===")
    print(f"  ряд: {len(series)} ч, обучение {len(train)} ч, "
          f"средняя нагрузка {series.mean():.0f} МВт·ч")

    exog_train = build_calendar_exog(train.index)
    exog_test = build_calendar_exog(test_index)
    order, seasonal_order = get_order(train, exog_train, region, slug)

    fitted_params, forecast_mode = fit_parameters(
        train, exog_train, order, seasonal_order, region
    )
    print(f"  режим прогноза: {forecast_mode}")

    history_series = train.iloc[-HISTORY_WINDOW_HOURS:].copy()
    history_exog = exog_train.iloc[-HISTORY_WINDOW_HOURS:].copy()

    records: list[dict] = []
    steps = list(iter_forecast_steps(test_index, FORECAST_STEP))
    if limit_steps:
        steps = steps[:limit_steps]

    np.random.seed(seed)
    t0 = time.time()
    for i, step_index in enumerate(steps, start=1):
        step_exog = exog_test.loc[step_index]
        if forecast_mode == "integrate":
            pred_mean, fc, mode = forecast_by_integration(
                history_series, history_exog, step_exog, fitted_params,
                order, seasonal_order,
            )
            pred_mean = pd.Series(pred_mean, index=step_index)
        else:
            model = SARIMAX(
                history_series, exog=history_exog, order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False, enforce_invertibility=False,
            )
            step_res = model.filter(fitted_params)
            fc = step_res.get_forecast(steps=len(step_index), exog=step_exog)
            pred_mean = pd.Series(fc.predicted_mean.values, index=step_index)
            mode = "plain"
        probs = simulate_top3_probabilities(
            fc, pred_mean.to_numpy(), len(step_index), n_sims, mode
        )

        actual_chunk = test_actual.loc[step_index]
        has_fact = bool(actual_chunk.notna().all())
        for h, ts in enumerate(step_index):
            records.append({
                "datetime": ts,
                "date": ts.strftime("%Y-%m-%d"),
                "hour": ts.hour,
                "region": region,
                "forecast_mw": float(pred_mean.iloc[h]),
                "actual_mw": float(actual_chunk.iloc[h]) if has_fact else np.nan,
                "prob_top3": float(probs[h]),
                "is_actual": has_fact,
            })

        history_series = pd.concat(
            [history_series, actual_chunk if has_fact else pred_mean]
        ).iloc[-HISTORY_WINDOW_HOURS:]
        history_exog = pd.concat([history_exog, step_exog]).iloc[-HISTORY_WINDOW_HOURS:]

        if i % 30 == 0:
            spent = time.time() - t0
            eta = spent / i * (len(steps) - i)
            print(f"  {i}/{len(steps)} суток, {spent:.0f} c, осталось ~{eta:.0f} c")

    gc.collect()
    forecast = pd.DataFrame(records)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forecast_path = OUT_DIR / f"{slug}_forecast_hourly.csv"
    forecast.to_csv(forecast_path, index=False, encoding="utf-8-sig")

    metrics = evaluate_forecast(forecast, train_series=train, m=SEASONALITY_M)
    row = make_metrics_row(
        region=region, slug=slug, order=order, seasonal_order=seasonal_order,
        metrics=metrics, mean_load=float(series.mean()), n_sims=n_sims,
        forecast_mode=forecast_mode, elapsed_s=time.time() - t_start,
        forecast_path=forecast_path,
    )
    print(f"  MAE={row['MAE_MWh']:.2f}  MAPE={row['MAPE_pct']:.2f}%  "
          f"R2={row['R2']:.3f}  Top-3={row['Top3_pct']:.1f}%  "
          f"({row['elapsed_s']:.0f} c)")

    if limit_steps:
        return None

    write_metrics(row)
    return row


def make_metrics_row(*, region: str, slug: str, order: tuple,
                     seasonal_order: tuple, metrics: dict,
                     mean_load: float, n_sims: int, forecast_mode: str,
                     elapsed_s: float, forecast_path: Path) -> dict:
    return {
        "region": region,
        "slug": slug,
        "order": str(order),
        "seasonal_order": str(seasonal_order),
        "evaluated_hours": int(metrics["n_obs"]),
        "evaluated_days": int(metrics["n_days"]),
        "MAE_MWh": round(metrics["mae"], 4),
        "RMSE_MWh": round(metrics["rmse"], 4),
        "MASE": round(metrics["mase"], 4),
        "MAPE_pct": round(metrics["mape"], 4),
        "R2": round(metrics["r2"], 4),
        "Top1_pct": round(metrics["top1"], 2),
        "Top3_pct": round(metrics["top3"], 2),
        "Top5_pct": round(metrics["top5"], 2),
        "PeakMAPE_pct": round(metrics["peak_mape"], 4),
        "mean_load_MWh": round(float(mean_load), 1),
        "n_sims": n_sims,
        "forecast_mode": forecast_mode,
        "elapsed_s": round(elapsed_s, 1),
        "forecast_file": forecast_path.relative_to(ROOT).as_posix(),
    }


def write_metrics(row: dict) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (METRICS_DIR / f"{row['slug']}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=4), encoding="utf-8"
    )


def register_from_canonical(raw_path: Path, slug: str, region: str) -> dict | None:
    """Берёт регион из канонического прогона метода, если он уже посчитан.

    Для Челябинской области полный фит SARIMAX (99 состояний, 35 тыс. часов)
    требует ~2,6 ГБ и не проходит по памяти в этом окружении. Канонический
    прогон ``sarima_calendar.py`` использует ровно тот же протокол, поэтому
    его прогноз переиспользуется: цифры совпадают с уже сданными.
    """
    source = CANONICAL_FORECASTS.get(slug)
    if source is None or not source.exists():
        return None

    forecast = pd.read_csv(source, encoding="utf-8-sig", parse_dates=["datetime"])
    if "region" not in forecast.columns:
        forecast.insert(0, "region", region)
    forecast_path = OUT_DIR / f"{slug}_forecast_hourly.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(forecast_path, index=False, encoding="utf-8-sig")

    series, _ = load_series(raw_path)
    train = train_test_split(series).train
    metrics = evaluate_forecast(forecast, train_series=train, m=SEASONALITY_M)

    cache_path = _cache_path(slug)
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        order = tuple(cached["order"])
        seasonal_order = tuple(cached["seasonal_order"])
    else:
        order, seasonal_order = DEFAULT_ORDER, DEFAULT_SEASONAL_ORDER

    row = make_metrics_row(
        region=region, slug=slug, order=order,
        seasonal_order=seasonal_order, metrics=metrics,
        mean_load=float(series.mean()), n_sims=10_000,
        forecast_mode="canonical", elapsed_s=0.0,
        forecast_path=forecast_path,
    )
    write_metrics(row)
    print(f"\n=== {region} ({slug}) ===")
    print(f"  канонический прогноз: {source.relative_to(ROOT).as_posix()}")
    print(f"  MAE={row['MAE_MWh']:.2f}  MAPE={row['MAPE_pct']:.2f}%  "
          f"R2={row['R2']:.3f}  Top-3={row['Top3_pct']:.1f}%  "
          f"({row['evaluated_days']} суток)")
    return row


def aggregate_metrics() -> pd.DataFrame:
    """Собирает ``by_region.csv`` из ``metrics/*.json``."""
    rows = []
    if METRICS_DIR.exists():
        for path in sorted(METRICS_DIR.glob("*.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise SystemExit("Нет ни одного metrics/*.json — сначала запустите прогон")
    df = pd.DataFrame(rows)
    df["_i"] = df["slug"].map(
        lambda s: REGION_ORDER.index(s) if s in REGION_ORDER else 99
    )
    df = df.sort_values("_i").drop(columns="_i")
    df.to_csv(SUMMARY_FILE, index=False, encoding="utf-8-sig")
    return df


def discover() -> list[tuple[Path, str]]:
    """Пары (путь, регион) по всем сырым файлам."""
    pairs = []
    for path in sorted(RAW_DIR.glob("electricity_*.csv")):
        frame = read_raw(path)
        region = str(frame["region_name"].dropna().iloc[0])
        pairs.append((path, region))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="слаги регионов")
    parser.add_argument("--sims", type=int, default=10_000,
                        help="сценариев Монте-Карло на сутки")
    parser.add_argument("--limit-steps", type=int, default=None,
                        help="дым-тест: N суток")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1,
                        help="сколько регионов считать параллельно")
    parser.add_argument("--recompute-canonical", action="store_true",
                        help="не переиспользовать канонический прогноз Челябинска")
    args = parser.parse_args()

    pairs = discover()
    if args.only:
        wanted = set(args.only)
        pairs = [(p, r) for p, r in pairs if region_slug(r, p.name) in wanted]
    if not pairs:
        raise SystemExit("Не найдено ни одного региона в data/raw")

    # Регионы с готовым каноническим прогнозом берём оттуда: повторный фит
    # на полной истории для них либо очень долгий, либо не проходит по памяти.
    reuse: list[tuple[Path, str]] = []
    if not args.recompute_canonical and not args.limit_steps:
        rest = []
        for path, region in pairs:
            slug = region_slug(region, path.name)
            if CANONICAL_FORECASTS.get(slug, Path("missing")).exists():
                reuse.append((path, region))
            else:
                rest.append((path, region))
        pairs = rest

    print(f"Регионов к прогону: {len(pairs)}; Монте-Карло: {args.sims}; "
          f"параллельно: {args.jobs}")
    if reuse:
        print("Из канонического прогона: "
              + ", ".join(region_slug(r, p.name) for p, r in reuse))
        for path, region in reuse:
            slug = region_slug(region, path.name)
            try:
                register_from_canonical(path, slug, region)
            except Exception as exc:  # noqa: BLE001
                print(f"[{region}] ОШИБКА: {type(exc).__name__}: {exc}")
                pairs.append((path, region))

    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(
                    run_region, path, n_sims=args.sims,
                    limit_steps=args.limit_steps, seed=args.seed,
                ): region
                for path, region in pairs
            }
            for future in as_completed(futures):
                region = futures[future]
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[{region}] ОШИБКА: {type(exc).__name__}: {exc}")
    else:
        for path, region in pairs:
            try:
                run_region(path, n_sims=args.sims, limit_steps=args.limit_steps,
                           seed=args.seed)
            except Exception as exc:  # noqa: BLE001
                print(f"[{region}] ОШИБКА: {type(exc).__name__}: {exc}")

    if not args.limit_steps:
        print("\n=== Сводка по регионам ===")
        print(aggregate_metrics().to_string(index=False))


if __name__ == "__main__":
    main()
