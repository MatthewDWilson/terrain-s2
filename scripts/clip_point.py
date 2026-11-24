#!/usr/bin/env python
"""Clip every layer and raster of a catchment's run around a point, into one small folder to look at or send.

    python scripts/clip_point.py --catchment ~/terrain_data/catchments/sh12_v3 --runs ~/terrain_data/runs_c2 \\
        --xy 1642255.6 6075854.7 --radius 300

For diagnosing one place (SH12's main culvert, missed by stage A, 23 Nov): writes ``<catchment>/clip_<x>_<y>/`` with
``layers.gpkg`` (stage C channels ``c_channels`` and crossing candidates ``c_crossings``; stage B channels
``b_channels``; OSM waterways ``osm_waterways``; roads; stage A ``a_channels``, ``a_mapped``, ``a_crossings``,
``a_outlet``; each with the tile it came from) and the rasters ``dem.tif`` (1 m), ``channel_prob.tif`` (the U-Net, 0-250)
and ``dem_routed.tif`` (stage A's conditioned 5 m DEM), all within ``--radius`` m of the point (a square). Zip the
folder to send it.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _layers(f):
    import pyogrio
    f = Path(f)
    return [n for n, _ in pyogrio.list_layers(f)] if f.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catchment", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--bundles")
    ap.add_argument("--xy", nargs=2, type=float, required=True, metavar=("X", "Y"))
    ap.add_argument("--radius", type=float, default=300.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    import geopandas as gpd
    import pandas as pd
    import rasterio
    from rasterio.windows import from_bounds
    from shapely.geometry import box

    from terrain_s2.acquire.elevation import default_data_dir
    data = default_data_dir()
    cd = Path(a.catchment)
    bundles = Path(a.bundles or data / "tiles")
    x, y, r = a.xy[0], a.xy[1], a.radius
    win = box(x - r, y - r, x + r, y + r)
    out = Path(a.out or cd / f"clip_{x:.0f}_{y:.0f}")
    out.mkdir(parents=True, exist_ok=True)
    tiles = list(gpd.read_file(cd / "catchment.gpkg", layer="tiles").tile_id)
    tiles = [t for t in tiles if (bundles / t / "aoi.geojson").exists()
             and gpd.read_file(bundles / t / "aoi.geojson").to_crs(2193).union_all().intersects(win)]
    print(f"tiles meeting the square: {tiles}")
    parts = {}

    def add(name, f, layer, tile=None):
        if layer not in _layers(f):
            return
        g = gpd.read_file(f, layer=layer, bbox=win.bounds)
        if g.crs is not None and g.crs.to_epsg() != 2193:
            g = g.to_crs(2193)
        g = g[g.intersects(win)]
        if len(g):
            parts.setdefault(name, []).append(g.assign(tile=tile) if tile else g)
    for t in tiles:
        add("c_channels", Path(a.runs) / t / "network.gpkg", "channels", t)
        add("c_crossings", Path(a.runs) / t / "network.gpkg", "crossings", t)
        add("b_channels", Path(a.runs) / t / "network_b.gpkg", "channels", t)
        add("osm_waterways", bundles / t / "context.gpkg", "osm_waterways", t)
        rl = _layers(bundles / t / "roads.gpkg")
        if rl:
            add("roads", bundles / t / "roads.gpkg", rl[0], t)
    for name, layer in (("a_channels", "channels"), ("a_mapped", "mapped"), ("a_crossings", "crossings"),
                        ("a_outlet", "outlet"), ("a_joins", "joins")):
        add(name, cd / "network_a.gpkg", layer)
    f = out / "layers.gpkg"
    if f.exists():
        f.unlink()
    for name, gs in parts.items():
        g = gpd.GeoDataFrame(pd.concat(gs, ignore_index=True), geometry="geometry", crs=2193)
        for c in g.columns:                              # GeoPackage: keep simple column types
            if c != "geometry" and g[c].dtype == object:
                g[c] = g[c].astype(str)
        g.to_file(f, layer=name, driver="GPKG")
        print(f"  {name}: {len(g)}")

    def clip_raster(src, dst):
        if not Path(src).exists():
            return False
        with rasterio.open(src) as s:
            w = from_bounds(*win.bounds, s.transform).round_offsets().round_lengths()
            arr = s.read(window=w, boundless=True, fill_value=s.nodata if s.nodata is not None else 0)
            prof = dict(s.profile, height=arr.shape[1], width=arr.shape[2], transform=s.window_transform(w),
                        driver="GTiff", compress="deflate")
            prof.pop("blockxsize", None)
            prof.pop("blockysize", None)
            prof["tiled"] = False
            with rasterio.open(dst, "w", **prof) as d:
                d.write(arr)
        return True
    own = next((t for t in tiles if gpd.read_file(bundles / t / "aoi.geojson").to_crs(2193).union_all()
                .contains(box(x - 1, y - 1, x + 1, y + 1))), tiles[0] if tiles else None)
    if own:
        print(f"  dem.tif: {clip_raster(bundles / own / 'dem.tif', out / 'dem.tif')}; channel_prob.tif: "
              f"{clip_raster(Path(a.runs) / own / 'channel_prob.tif', out / 'channel_prob.tif')} (tile {own})")
    print(f"  dem_routed.tif: {clip_raster(cd / 'dem_routed.tif', out / 'dem_routed.tif')}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
