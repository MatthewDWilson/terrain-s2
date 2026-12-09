#!/usr/bin/env python
"""The honest and burned 1 m DEMs of a catchment after stage A (``dem_conditioning.run``; integration plan §8.2-8.4).

    python scripts/dem_conditioning.py --catchment sh12_v2cp
    python scripts/dem_conditioning.py --catchment sh12_v2cp --param burn_min_width_m=0 --param below_min=narrow

``--catchment``: a folder name under ``<TERRAIN_DATA_DIR>/catchments``, or a path. Writes ``<catchment>/dem/``:
``dem_raw.tif``, ``dem_honest.tif``, ``dem_burned.tif``, ``dem_burned_narrow.tif``, ``modification_<variant>.tif``,
``conditioning.gpkg`` (structures with their burn outcome and routing check per DEM; repairs) and
``conditioning.json``.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catchment", required=True)
    ap.add_argument("--bundles")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()
    from terrain_s2 import dem_conditioning as D
    from terrain_s2.acquire.elevation import default_data_dir
    data = default_data_dir()
    cd = Path(a.catchment)
    if not (cd / "network_a.gpkg").exists():
        cd = data / "catchments" / a.catchment
    params = {k: _value(v) for k, v in (kv.split("=", 1) for kv in a.param)}
    s = D.run(cd, a.bundles or data / "tiles", params=params)
    print(json.dumps({k: s[k] for k in ("flows_raw", "bridges", "repairs", "variants")}, indent=1))
    print(f"\n-> {cd / 'dem'}")


if __name__ == "__main__":
    main()
