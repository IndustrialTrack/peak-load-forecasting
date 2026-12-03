"""Региональные источники для LightGBM."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "clean"

REGION = "Челябинская область"
# Код выгрузки СО ЕЭС, широта и долгота административного центра.
REGIONS = {
    "Кировская область": ("33", 58.604, 49.668),
    "Пермский край": ("57", 58.011, 56.250),
    "Тюменская область": ("71", 57.153, 65.535),
    REGION: ("75", 55.164, 61.437),
    "Удмуртская Республика": ("94", 56.853, 53.207),
}


def load_data(region=REGION):
    code = REGIONS[region][0]
    data = pd.read_csv(CLEAN / f"electricity_{code}.csv", parse_dates=["ds"])
    data["unique_id"] = region
    return data
