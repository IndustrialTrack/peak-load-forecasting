"""Проверка пикового режима по сохранённому прогнозу.

Запуск:

    python models/metod3/peaks_checks.py [путь_к_forecast.csv]

По умолчанию проверяется improved-прогноз. Результат — ``results/peaks_check.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:  # общий lib команды
    from lib.metrics import peak_hour_mape, top_n_hit_rate  # noqa: E402
except ImportError:  # у lib в репозитории другой API — берём копию из _lib
    from _lib.metrics import peak_hour_mape, top_n_hit_rate  # noqa: E402

DEFAULT_FORECAST = ROOT / "models" / "metod3" / "results" / "forecast_2026_improved_hourly.csv"
OUT_PATH = ROOT / "models" / "metod3" / "results" / "peaks_check.csv"


def main() -> None:
    forecast_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FORECAST
    if not forecast_path.is_absolute():
        forecast_path = ROOT / forecast_path
    if not forecast_path.exists():
        raise SystemExit(f"Не найден прогноз: {forecast_path}")

    forecast = pd.read_csv(forecast_path, encoding="utf-8-sig")
    rows: list[dict[str, object]] = []
    for n in (1, 3, 5):
        rate, hits, total = top_n_hit_rate(forecast, n)
        rows.append(
            {
                "source": forecast_path.relative_to(ROOT).as_posix(),
                "top_n": n,
                "hits": hits,
                "total": total,
                "hit_rate_pct": round(rate, 2),
                "peak_mape_top3_pct": round(peak_hour_mape(forecast, 3), 4),
            }
        )
        print(
            f"Top-{n}: {hits}/{total} = {rate:.2f}% | "
            f"MAPE фактических Top-3: {peak_hour_mape(forecast, 3):.2f}%"
        )

    result = pd.DataFrame(rows)
    result.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"Сохранено: {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
