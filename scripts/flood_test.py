"""The hydraulic test of the conditioned DEMs (9 Dec 2026): FloodA5 runs on the raw, honest and burned DEMs of a
catchment, under constant rainfall, compared at the structures.

  prep     <catchment>/hydraulic/dem<k>_<variant>.tif: exact k x k block means of ``dem/dem_<variant>.tif`` (NaN where
           a block has any NODATA, so the domain ends at the data); with --box x0,y0,x1,y1 a 1 m crop instead
           (``dem1box_<variant>.tif``).
  inflows  from a coarser run (--h5), the hydrographs entering the --box, as CSVs and FloodA5 ``--inflow-point``
           arguments (``inflow_<tag>.args``), so a finer run over the box gets the flow from upstream.
  compare  reads each run's ``/statistics/max_water_depth`` (FloodA5 HDF5), writes ``maxdepth_<run>.tif`` and the
           maximum water level ``maxwl_<run>.tif`` (bed + depth, where deeper than 2 cm) on the model grid, their
           differences from the raw DEM's run (``*_minus_raw.tif``; a burn deepens the water over the lowered bed, so
           the water level is the measure) and, per structure (``dem/conditioning.gpkg``), at each cutline end the
           maximum water level ``wl_`` and depth ``h_`` of the lowest wet cell within ``--ponding-m`` (the channel)
           (``flood_test_<k>.gpkg`` and ``.csv``).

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


def inflows(h5, box, outdir, tag, min_peak=0.05, inset_m=10.0, share=0.1):
    """Hydrographs entering the box ``(x0, y0, x1, y1)`` (NZTM) in a coarser run: on each side, the cells whose
    centres lie within one cell inside the edge, inward discharge per cell ``h * v.n * dx`` (negative counted as
    0), grouped into runs of cells with any inflow (gaps of up to 2 cells joined). Each group whose peak exceeds
    ``min_peak`` m3/s becomes hydrographs ``<outdir>/inflow_<tag>_<k>.csv`` (``t_s,Q_m3s``), one per main cell (peak
    at least ``share`` of the group's largest; the group's total kept), ``inset_m`` inside the edge; returns ``[(lat, lon, csv, peak)]`` and the peak and volume of the groups left out."""
    import h5py
    from pyproj import Transformer
    with h5py.File(h5, "r") as f:
        lon, lat = f["mesh/center_lons"][()], f["mesh/center_lats"][()]
        area = f["mesh/cell_area"][()]
        t = f["results/t"][()]
        x, y = Transformer.from_crs(4326, 2193, always_xy=True).transform(lon, lat)
        dx = float(np.sqrt(np.median(area)))
        x0, y0, x1, y1 = box
        inside = (x > x0) & (x < x1) & (y > y0) & (y < y1)
        sides = [("W", inside & (x - x0 < dx), (1, 0), y, lambda s: (x0 + inset_m, s)),
                 ("E", inside & (x1 - x < dx), (-1, 0), y, lambda s: (x1 - inset_m, s)),
                 ("S", inside & (y - y0 < dx), (0, 1), x, lambda s: (s, y0 + inset_m)),
                 ("N", inside & (y1 - y < dx), (0, -1), x, lambda s: (s, y1 - inset_m))]
        cells = np.unique(np.concatenate([np.nonzero(m)[0] for _, m, _, _, _ in sides]))
        h = f["results/water_depth"][:, cells]
        u = f["results/vel_u"][:, cells]
        v = f["results/vel_v"][:, cells]
    pos = {c: i for i, c in enumerate(cells)}
    back = Transformer.from_crs(2193, 4326, always_xy=True)
    out, left_peak, left_vol, k = [], 0.0, 0.0, 0
    for name, m, (nx, ny), along, place in sides:
        idx = np.nonzero(m)[0]
        idx = idx[np.argsort(along[idx])]
        j = np.array([pos[c] for c in idx])
        q = np.clip(np.nan_to_num(h[:, j] * (u[:, j] * nx + v[:, j] * ny)) * dx, 0.0, None)   # (frames, cells)
        wet = q.max(axis=0) > 1e-4
        groups, cur, gap = [], [], 0
        for i, w in enumerate(wet):
            if w:
                cur.append(i)
                gap = 0
            elif cur:
                gap += 1
                if gap > 2:
                    groups.append(cur)
                    cur, gap = [], 0
        if cur:
            groups.append(cur)
        for g in groups:
            Q = q[:, g].sum(axis=1)
            if Q.max() < min_peak:
                left_peak = max(left_peak, float(Q.max()))
                left_vol += float(((Q[1:] + Q[:-1]) / 2 * np.diff(t)).sum())
                continue
            # spread over the group's main cells (peak >= share of the largest), so a fine grid does not get the
            # whole flow in one cell; the rest of the group's flow goes to them pro rata, frame by frame
            pk = q[:, g].max(axis=0)
            main = [c for c, p in zip(g, pk) if p >= share * pk.max()]
            qm = q[:, main]
            scale = np.divide(Q, qm.sum(axis=1), out=np.zeros_like(Q), where=qm.sum(axis=1) > 0)
            for c, col in zip(main, (qm * scale[:, None]).T):
                px, py = place(float(along[idx[c]]))
                lo, la = back.transform(px, py)
                csv = Path(outdir) / f"inflow_{tag}_{k}.csv"
                with open(csv, "w") as fh:
                    fh.write("t_s,Q_m3s\n")
                    for tt, qq in zip(t, col):
                        fh.write(f"{tt:.1f},{qq:.4f}\n")
                out.append((la, lo, str(csv), float(col.max()), name))
                k += 1
    return out, left_peak, left_vol


def _ends(line):
    return line.coords[0][:2], line.coords[-1][:2]


def compare(cdir, k, runs, ponding_m, wet_m=0.02):
    import geopandas as gpd
    import h5py
    import rasterio
    out = cdir / "hydraulic"
    S = gpd.read_file(cdir / "dem" / "conditioning.gpkg", layer="structures")
    rows = {i: {} for i in S.index}
    summary, maps = {}, {}
    for name, (h5, grid) in runs.items():
        with h5py.File(h5, "r") as f:
            hmax = f["statistics/max_water_depth"][()].astype(np.float32)
            lon, lat = f["mesh/center_lons"][()], f["mesh/center_lats"][()]
            elev = f["mesh/elevations"][()].astype(np.float32)
            summ = dict(f["summary"].attrs) if "summary" in f else {}
        with rasterio.open(grid) as g:
            prof, T, shape, crs = g.profile.copy(), g.transform, g.shape, g.crs
        from pyproj import Transformer
        x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
        r = np.floor((T.f - y) / -T.e).astype(int)
        c = np.floor((x - T.c) / T.a).astype(int)
        D = np.full(shape, np.nan, np.float32)
        E = np.full(shape, np.nan, np.float32)
        ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
        D[r[ok], c[ok]] = hmax[ok]
        E[r[ok], c[ok]] = elev[ok]
        W = np.where(D > wet_m, D + E, np.nan).astype(np.float32)     # maximum water level (standard flow: depth
        prof.update(dtype="float32", nodata=np.nan)                    # is above the cell's bed)
        with rasterio.open(out / f"maxdepth_{name}.tif", "w", **prof) as d:
            d.write(D, 1)
        with rasterio.open(out / f"maxwl_{name}.tif", "w", **prof) as d:
            d.write(W, 1)
        summary[name] = {kk: (vv.item() if hasattr(vv, "item") else vv) for kk, vv in summ.items()}
        cell = abs(T.a * T.e)
        summary[name].update({f"area_km2_over_{d}m": float((D > d).sum() * cell / 1e6) for d in (0.1, 0.3, 1.0)})
        maps[name] = (D, W, prof)
        rad = max(int(np.ceil(ponding_m / abs(T.a))), 1)
        for i, row in S.iterrows():
            g = row.geometry
            if g is None or g.is_empty:
                continue
            for end, (px, py) in zip(("up", "dn"), _ends(g)):
                rr, cc = int((T.f - py) // -T.e), int((px - T.c) // T.a)
                win = np.s_[max(rr - rad, 0):rr + rad + 1, max(cc - rad, 0):cc + rad + 1]
                w, e = W[win], np.where(np.isfinite(W[win]), E[win], np.nan)
                # the water level at the lowest wet cell near the end (the channel), and the depth there
                if np.isfinite(e).any():
                    j = np.unravel_index(np.nanargmin(e), e.shape)
                    rows[i][f"wl_{end}_{name}"] = float(w[j])
                    rows[i][f"h_{end}_{name}"] = float(D[win][j])
                else:
                    rows[i][f"wl_{end}_{name}"] = rows[i][f"h_{end}_{name}"] = np.nan
    if "raw" in maps:                                  # where conditioning changed the maximum depth and water level
        D0, W0, _ = maps["raw"]
        for name, (D, W, prof) in maps.items():
            if name != "raw" and D.shape == D0.shape:
                with rasterio.open(out / f"maxdepth_{name}_minus_raw.tif", "w", **prof) as d:
                    d.write(np.nan_to_num(D) - np.nan_to_num(D0), 1)
                with rasterio.open(out / f"maxwl_{name}_minus_raw.tif", "w", **prof) as d:
                    d.write((W - W0).astype(np.float32), 1)            # NaN unless wet in both
    for i, d in rows.items():
        for kk, vv in d.items():
            S.loc[i, kk] = vv
    keep = [c for c in S.columns if c in ("id", "class", "tier", "channel_class", "channel_width", "burn_burned",
                                          "flows_raw", "flows_honest", "flows_burned") or c.startswith(("h_", "wl_"))]
    S[keep + ["geometry"]].to_file(out / f"flood_test_{k}.gpkg", layer="structures", driver="GPKG")
    S[keep].to_csv(out / f"flood_test_{k}.csv", index=False)
    (out / f"flood_test_{k}.json").write_text(json.dumps(summary, indent=1, default=str))
    print(out / f"flood_test_{k}.gpkg")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prep", "inflows", "compare"))
    ap.add_argument("--h5", type=Path, help="inflows: the coarser run")
    ap.add_argument("--tag", default="raw", help="inflows: name of the hydrograph set")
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
    elif a.cmd == "inflows":
        box = tuple(float(v) for v in a.box.split(","))
        out = a.catchment / "hydraulic"
        pts, lp, lv = inflows(a.h5, box, out, a.tag)
        (out / f"inflow_{a.tag}.args").write_text(
            " ".join(f"--inflow-point {la:.7f},{lo:.7f},{csv}" for la, lo, csv, _, _ in pts) + "\n")
        for la, lo, csv, pk, side in pts:
            print(side, f"{la:.6f},{lo:.6f}", f"peak {pk:.2f} m3/s", csv)
        print(f"left out: largest peak {lp:.3f} m3/s, total volume {lv:.0f} m3")
    else:
        runs = {n: (Path(h), Path(g)) for n, h, g in (r.split("=") for r in a.run)}
        compare(a.catchment, a.k, runs, a.ponding_m)


if __name__ == "__main__":
    main()
