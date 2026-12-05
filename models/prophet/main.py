"""Суточный прогноз по каждому региону с проверкой на общих датах."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import prophet_pipeline as B
from lib.metrics import evaluate_frame, save_artifacts
from lib.split import TEST_START, TEST_END, evaluation_dates


def dates_for(loads, start, end):
    calendars = [set(evaluation_dates(y, test_start=start, test_end=end)) for y in loads.values()]
    days = sorted(set.intersection(*calendars))
    if not days:
        raise ValueError(f"Нет общих полных суток за {start} .. {end}")
    return days


def cached_day(y, price, region, day, cps, cache, window_years):
    path = cache / f"{region}_{day:%Y%m%d}_{cps}.csv"
    if not path.exists():
        fc = B.predict_day(y, price, day, cps, window_years)
        fc["y"] = y.reindex(fc.ds).values
        if len(fc) != 24 or fc.isna().any().any():
            raise ValueError(f"Неполный прогноз {region} {day}")
        temp = path.with_suffix(".tmp")
        fc.to_csv(temp, index=False)
        temp.replace(path)
    return pd.read_csv(path, parse_dates=["ds"])


def forecast_days(y, price, region, days, cps, cache, jobs, window_years):
    frames = Parallel(n_jobs=jobs, prefer="processes")(
        delayed(cached_day)(y, price, region, d, cps, cache, window_years) for d in days)
    f = pd.concat(frames, ignore_index=True)
    return f.assign(date=f.ds.dt.normalize(), hour=f.ds.dt.hour,
                    actual_consumption=f.y, predicted_consumption=f.yhat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--test-start", type=pd.Timestamp, default=TEST_START)
    parser.add_argument("--test-end", type=pd.Timestamp, default=TEST_END)
    parser.add_argument("--val-step", type=int, default=10)
    parser.add_argument("-j", "--n-jobs", type=int, default=1)
    parser.add_argument("--window-years", type=int, default=4)
    args = parser.parse_args()
    if args.window_years < 1:
        parser.error("--window-years должен быть положительным")
    if args.val_step < 1 or args.n_jobs == 0:
        parser.error("--val-step должен быть положительным, --n-jobs отличным от нуля")
    loads, prices = B.load_panel(args.data_dir)
    regions = sorted(loads, key=lambda code: (code != "75", code))
    days = dates_for(loads, args.test_start, args.test_end)
    if any(y.index.min() > days[0] - pd.DateOffset(years=args.window_years) for y in loads.values()):
        parser.error("Для первого тестового дня недостаточно истории для полного окна.")
    year = args.test_start.year - 1
    val_start = pd.Timestamp(year, 1, 1)
    val_days = [d for d in dates_for(loads, val_start, pd.Timestamp(year, 12, 31))
                if (d - val_start).days % args.val_step == 0]
    if not val_days or val_days[0] <= max(y.first_valid_index() for y in loads.values()):
        raise ValueError("Недостаточно данных до валидации")
    print(f"Тест: {days[0]:%F} .. {days[-1]:%F}, {len(days)} общих дней; регионы {regions}", flush=True)
    digest = hashlib.sha256()
    here = Path(__file__).parent
    for p in [Path(__file__), Path(B.__file__), here / "requirements.txt",
              *sorted((here / "lib").glob("*.py")), *sorted(args.data_dir.glob("*/electricity_*.csv"))]:
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    out = args.out
    cache = out / "checkpoints" / f"{digest.hexdigest()[:16]}_w{args.window_years}"
    cache.mkdir(parents=True, exist_ok=True)
    (out / "forecasts").mkdir(exist_ok=True)
    pd.DataFrame({"date": days}).to_csv(out / "test_dates.csv", index=False)
    pd.DataFrame({"date": val_days}).to_csv(out / "validation_dates.csv", index=False)
    totals, validation, forecast = [], [], {}
    for region in regions:
        y = loads[region]
        price = prices[region]
        candidates = []
        for cps in B.GRID:
            print(f"Валидация: регион {region}, cps={cps}", flush=True)
            valid = forecast_days(y, price, region, val_days, cps, cache, args.n_jobs, args.window_years)
            _, m = evaluate_frame(valid)
            score = m["MAPE"] + m["Peak_MAPE"]
            candidates.append((score, abs(cps - B.BASE_CPS), cps))
            validation.append(dict(region=region, cps=cps, MAPE=m["MAPE"],
                                   Peak_MAPE=m["Peak_MAPE"], criterion=score))
        chosen = min(candidates)[2]
        for name, cps in [("prophet_base", B.BASE_CPS), ("prophet", chosen)]:
            print(f"Тест: {region}, {name}, cps={cps}", flush=True)
            frame = forecast_days(y, price, region, days, cps, cache, args.n_jobs, args.window_years)
            frame = frame.assign(region=region, method=name)
            _, _, summary, _ = save_artifacts(frame, output_dir=out / region / name,
                                               region=region, approach=name)
            totals.append(dict(region=region, method=name, cps=cps, window_years=args.window_years, **summary))
            forecast.setdefault(name, []).append(frame)
    for name, frames in forecast.items():
        pd.concat(frames).to_csv(out / "forecasts" / f"{name}.csv", index=False)
    pd.DataFrame(validation).to_csv(out / "validation.csv", index=False)
    metrics = pd.DataFrame(totals)
    metrics.to_csv(out / "metrics.csv", index=False)
    keys = ["MAE", "RMSE", "MAPE", "R2", "Top1_hit", "Top3_hit", "Top5_hit", "Peak_MAPE"]
    by_region = metrics.set_index(["region", "method"])[keys]
    delta = by_region.xs("prophet", level="method") - by_region.xs("prophet_base", level="method")
    delta.to_csv(out / "change_vs_base.csv")
    print(f"Результаты: {out.resolve()}")


if __name__ == "__main__":
    main()


