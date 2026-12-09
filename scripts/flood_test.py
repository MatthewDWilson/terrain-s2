"""The hydraulic test of the conditioned DEMs (9 Dec 2026): FloodA5 runs on the raw, honest and burned DEMs of a
catchment, under constant rainfall, compared at the structures.

  prep     <catchment>/hydraulic/dem<k>_<variant>.tif: exact k x k block means of ``dem/dem_<variant>.tif`` (NaN where
           a block has any NODATA, so the domain ends at the data); with --box x0,y0,x1,y1 a 1 m crop instead
           (``dem1box_<variant>.tif``).
  compare  reads each run's ``/statistics/max_water_depth`` (FloodA5 HDF5), writes ``maxdepth_<run>.tif`` on the
           model grid and, per structure (``dem/conditioning.gpkg``), the maximum depth within ``--ponding-m`` upstream
           and downstream of the cutline's ends on each run (``flood_test_<k>.gpkg`` and ``.csv``).

FloodA5 (github.com/MatthewDWilson/FloodA5) runs separately: a raster-aligned Cartesian mesh from each DEM, NODATA
cells dropped (``cases/scripts/drop_nodata_cells.jl``, so the edge of the data is an open boundary), standard flow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

VARIANTS = ("raw", "honest", "burned")


def block_mean(z, k):
    """Exact k x k block means from the array's origin (rows/cols past the last whole block dropped); NaN where any
    pixel of the block is NaN."""
    ny, nx = (z.shape[0] // k) * k, (z.shape[1] // k) * k
    b = z[:ny, :nx].reshape(ny // k, k, nx // k, k)
    return b.mean(axis=(1, 3))


def prep(cdir, k, box, variants):
    import rasterio
    from affine import Affine
    from rasterio.windows import from_bounds
    out = cdir / "hydraulic"
    out.mkdir(exist_ok=True)
    for v in variants:
        src = cdir / "dem" / f"dem_{v}.tif"
        with rasterio.open(src) as s:
            prof = s.profile.copy()
            if box:
                w = from_bounds(*box, transform=s.transform).round_offsets().round_lengths()
                z = s.read(1, window=w, boundless=True, fill_value=s.nodata).astype(np.float32)
                T = s.window_transform(w)
                name = f"dem1box_{v}.tif"
            else:
                z = s.read(1).astype(np.float32)
                T = s.transform
                name = f"dem{k}_{v}.tif"
            z[z == s.nodata] = np.nan
        if not box:
            z = block_mean(z, k).astype(np.float32)
            T = T * Affine.scale(k)
        prof.update(height=z.shape[0], width=z.shape[1], transform=T, dtype="float32", nodata=np.nan,
                    compress="deflate", tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(out / name, "w", **prof) as d:
            d.write(z, 1)
        print(out / name, z.shape, int(np.isfinite(z).sum()), "cells with data")


def _ends(line):
    return line.coords[0][:2], line.coords[-1][:2]


def compare(cdir, k, runs, ponding_m):
    import geopandas as gpd
    import h5py
    import rasterio
    out = cdir / "hydraulic"
    S = gpd.read_file(cdir / "dem" / "conditioning.gpkg", layer="structures")
    rows = {i: {} for i in S.index}
    summary = {}
    for name, (h5, grid) in runs.items():
        with h5py.File(h5, "r") as f:
            hmax = f["statistics/max_water_depth"][()].astype(np.float32)
            lon, lat = f["mesh/center_lons"][()], f["mesh/center_lats"][()]
            summ = dict(f["summary"].attrs) if "summary" in f else {}
        with rasterio.open(grid) as g:
            prof, T, shape, crs = g.profile.copy(), g.transform, g.shape, g.crs
        from pyproj import Transformer
        x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        r = np.floor((T.f - y) / -T.e).astype(int)
        c = np.floor((x - T.c) / T.a).astype(int)
        D = np.full(shape, np.nan, np.float32)
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        D[r[ok], c[ok]] = hmax[ok]
        prof.update(dtype="float32", nodata=np.nan)
        with rasterio.open(out / f"maxdepth_{name}.tif", "w", **prof) as d:
            d.write(D, 1)
        summary[name] = {kk: (vv.item() if hasattr(vv, "item") else vv) for kk, vv in summ.items()}
        rad = max(int(np.ceil(ponding_m / abs(T.a))), 1)
        for i, row in S.iterrows():
            g = row.geometry
            if g is None or g.is_empty:
                continue
            for end, (px, py) in zip(("up", "dn"), _ends(g)):
                rr, cc = int((T.f - py) // -T.e), int((px - T.c) // T.a)
                w = D[max(rr - rad, 0):rr + rad + 1, max(cc - rad, 0):cc + rad + 1]
                rows[i][f"h_{end}_{name}"] = float(np.nanmax(w)) if np.isfinite(w).any() else np.nan
    for i, d in rows.items():
        for kk, vv in d.items():
            S.loc[i, kk] = vv
    keep = [c for c in S.columns if c in ("id", "class", "tier", "channel_class", "channel_width", "burn_burned",
                                          "flows_raw", "flows_honest", "flows_burned") or c.startswith("h_")]
    S[keep + ["geometry"]].to_file(out / f"flood_test_{k}.gpkg", layer="structures", driver="GPKG")
    S[keep].to_csv(out / f"flood_test_{k}.csv", index=False)
    (out / f"flood_test_{k}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(out / f"flood_test_{k}.gpkg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prep", "compare"))
    ap.add_argument("--catchment", required=True, type=Path)
    ap.add_argument("--k", type=int, default=5, help="block size (m) for prep; the tag for compare")
    ap.add_argument("--box", help="x0,y0,x1,y1: a 1 m crop instead of block means")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--run", action="append", default=[], help="compare: name=run.h5=grid.tif")
    ap.add_argument("--ponding-m", type=float, default=15.0)
    a = ap.parse_args()
    if a.cmd == "prep":
        box = tuple(float(v) for v in a.box.split(",")) if a.box else None
        prep(a.catchment, a.k, box, a.variants.split(","))
    else:
        runs = {n: (Path(h), Path(g)) for n, h, g in (r.split("=") for r in a.run)}
        compare(a.catchment, a.k, runs, a.ponding_m)


if __name__ == "__main__":
    main()
