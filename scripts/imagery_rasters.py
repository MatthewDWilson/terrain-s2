#!/usr/bin/env python
"""Aerial imagery on each tile's grid, for the imagery test (stage 2: the U-Net with RGB bands, ``ml_rgb.tif`` in the
run) or for open water (13 Dec: ``imagery.tif`` in the tile bundle, ``--to-bundle``).

    python scripts/imagery_rasters.py --manifest ml/manifests/wave1.csv ml/manifests/wave2.csv ml/manifests/wave3.csv
    python scripts/imagery_rasters.py --catchments waitaha_1580_m otaki_2380_m --to-bundle --res 0.5 --nir

For each tile (from manifests, or the ``tiles`` layer of catchment folders under ``<data>/catchments``): LINZ aerial
imagery (``acquire.imagery``), the survey closest to the tile's LiDAR capture (``--prefer newest`` for the newest;
``--fine-gsd`` 0.3: a newer survey at that resolution or finer before a coarser one closest in time, Matt 13 Dec),
read at ``--res`` m on the run's grid (``features.tif``; else the tile's DEM) and written as 8-bit RGB (and NIR with
``--nir`` where the survey has it; 0 = no data) with a ``.json`` record (surveys used, their capture, resolution and
share, valid share). Tiles already done are skipped (``--rerun`` to redo). Prints a line per tile and a summary;
failures are listed, not fatal.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _one(job):
    tile, runs, bundles, prefer, res, fine, out, nir = job
    from terrain_s2.ml.chips import imagery_raster
    try:
        return tile, imagery_raster(Path(runs) / tile, Path(bundles) / tile, prefer=prefer, res=res, fine_gsd=fine,
                                    out=out, nir=nir), None
    except Exception as e:  # noqa: BLE001 - recorded per tile
        return tile, None, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", nargs="+")
    ap.add_argument("--catchments", nargs="+", help="catchment folders (names under <data>/catchments, or paths)")
    ap.add_argument("--runs")
    ap.add_argument("--bundles")
    ap.add_argument("--prefer", choices=["lidar", "newest"], default="lidar")
    ap.add_argument("--fine-gsd", type=float, default=None)
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--nir", action="store_true")
    ap.add_argument("--to-bundle", action="store_true", help="write <bundle>/imagery.tif (else <run>/ml_rgb.tif)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()
    import geopandas as gpd
    import pandas as pd

    from terrain_s2.acquire.elevation import default_data_dir
    data = default_data_dir()
    runs = Path(a.runs or data / "runs")
    bundles = Path(a.bundles or data / "tiles")
    ids = []
    if a.manifest:
        ids += list(pd.concat([pd.read_csv(f) for f in a.manifest], ignore_index=True).tile_id)
    for c in a.catchments or []:
        p = Path(c) if Path(c).exists() else data / "catchments" / c
        ids += list(gpd.read_file(p / "catchment.gpkg", layer="tiles").tile_id)
    tiles = list(dict.fromkeys(ids))
    if not tiles:
        ap.error("no tiles: give --manifest or --catchments")
    ok = [t for t in tiles if (runs / t / "features.tif").exists() or (a.to_bundle and (bundles / t / "dem.tif").exists())]
    target = (lambda t: bundles / t / "imagery.tif") if a.to_bundle else (lambda t: runs / t / "ml_rgb.tif")
    todo = [t for t in ok if a.rerun or not target(t).exists()]
    print(f"{len(tiles)} tiles: {len(ok)} with a grid, {len(todo)} to do")
    bad, low = [], []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(_one, (t, str(runs), str(bundles), a.prefer, a.res, a.fine_gsd,
                                 str(target(t)) if a.to_bundle else None, a.nir)) for t in todo]
        for i, f in enumerate(as_completed(futs), 1):
            t, rec, err = f.result()
            if err:
                bad.append((t, err))
                print(f"[{i}/{len(todo)}] {t}: FAILED {err}", flush=True)
                continue
            if rec["valid"] < 0.9:
                low.append((t, rec["valid"]))
            sv = "; ".join(f"{s['survey']} ({s['share']:.0%})" for s in rec.get("survey_records", [])) \
                or ", ".join(rec["surveys"]) or "no imagery"
            print(f"[{i}/{len(todo)}] {t}: {sv}; LiDAR {rec.get('lidar_capture')}; valid {rec['valid']:.0%}", flush=True)
    print(f"\ndone; {len(bad)} failed, {len(low)} under 90 % covered" + (f" (e.g. {low[:3]})" if low else ""))
    sys.exit(1 if len(bad) > 0.05 * max(len(todo), 1) else 0)


if __name__ == "__main__":
    main()