"""Reconstruct the pre-euro German spot quote from the BIS national daily series."""
from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import pandas as pd

URL = ("https://stats.bis.org/api/v1/data/WS_XRU/D.DE.EUR.A"
       "?startPeriod=1984-01-01&endPeriod=1991-07-19")
DEM_PER_EUR = 1.95583


def parse_spot(payload):
    root = ET.fromstring(payload)
    series = root.findall(".//{*}Series")
    if len(series) != 1 or any(series[0].get(k) != v for k, v in
                               {"FREQ":"D", "REF_AREA":"DE", "CURRENCY":"EUR",
                                "COLLECTION":"A", "UNIT_MULT":"0"}.items()):
        raise ValueError("Unexpected BIS series key or unit multiplier")
    rows = [(obs.attrib["TIME_PERIOD"], float(obs.attrib["OBS_VALUE"]))
            for obs in series[0].findall("{*}Obs") if obs.get("OBS_STATUS") != "M"]
    frame = pd.DataFrame(rows, columns=["date", "eur_per_usd"]).sort_values("date")
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.empty or frame.date.duplicated().any() or not (frame.eur_per_usd > 0).all():
        raise ValueError("Empty, duplicate, or nonpositive BIS observations")
    frame["usd_per_dm"] = 1 / (DEM_PER_EUR * frame.eur_per_usd)
    return frame


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    raw = args.data_dir / "raw/bis/germany.xml"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists():
        frame = parse_spot(raw.read_bytes())
    else:
        with urlopen(URL, timeout=60) as response:
            payload = response.read()
        frame = parse_spot(payload)
        temp = raw.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(raw)
    cache = args.data_dir / "cache/dm_spot.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    print(f"{len(frame)} daily spot quotes written to {cache}")


if __name__ == "__main__":
    main()
