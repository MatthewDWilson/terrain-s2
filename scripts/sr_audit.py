#!/usr/bin/env python
"""SR-A0: coverage audit for the super-resolution gap fill (docs: EDDIE_terrain_sr_implementation.md, SR-A0).

Answers, for New Zealand on the LINZ 1:10k map-sheet grid:

1. where land has no LiDAR DEM in LINZ nz-elevation (AWS, STAC), using each survey's capture area where the
   collection publishes one, else the union of its tile footprints;
2. what the gaps look like, from Copernicus GLO-30 (AWS COGs): elevation, relief and slope per tile, against the
   same statistics for LiDAR-covered tiles (the covariate shift the training sampler corrects);
3. which LINZ aerial imagery covers the gaps (nz-imagery STAC on AWS): newest survey, ground sample distance and
   capture year per gap tile;
4. whether OpenTopography lists point clouds over the gaps (otCatalog), including ones not in LINZ nz-elevation.

    python scripts/sr_audit.py --out $TERRAIN_DATA_DIR/sr_audit                          # everything
    python scripts/sr_audit.py --out ... --sheets BW24 BX24 --cop30 stream              # a quick test
    python scripts/sr_audit.py --out ... --land coast.gpkg --no-ot                      # own land polygon

Land: LINZ layer 51153 (Topo50 coastline and island polygons) through the LINZ Data Service WFS
(``LINZ_API_KEY``), or ``--land`` (any polygon file). The Chatham Islands are outside the NZTM sheet grid and are
not audited.

Writes to ``--out``:
  sr_audit.gpkg   layers ``tiles`` (every land tile: land, LiDAR and gap areas, latest survey, GLO-30 statistics,
                  imagery), ``coverage`` (one row per LiDAR survey: capture area), ``gaps`` (dissolved gap areas
                  with their size), ``ot_datasets`` (OpenTopography point clouds per 1:50k sheet with gaps)
  sr_audit.json   totals, area-weighted histograms (LiDAR vs gap) and imagery summaries
  sr_audit.md     the same, readable

Every fetched document is kept in the snapshot store (``<cache>/snapshots``), as elsewhere in terrain-s2.
Network: nz-elevation and nz-imagery S3 (ap-southeast-2), copernicus-dem-30m S3, portal.opentopography.org and
data.linz.govt.nz must be reachable.

Status: written 20 Oct 2026 without network access to these hosts; the offline parts are tested with fakes
(tests/test_sr_audit.py). Check the first real run's log for skipped collections and unparsed slugs.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from terrain_s2 import grid  # noqa: E402

ELEV_ROOT = "https://nz-elevation.s3-ap-southeast-2.amazonaws.com/"
IMAGERY_ROOT = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/"
COP30_ROOT = "https://copernicus-dem-30m.s3.amazonaws.com/"
OT_CATALOG = "https://portal.opentopography.org/API/otCatalog"
NATIONAL = {"new-zealand"}
# Origin of the sheet grid to the bottom of Stewart Island and the east of East Cape (NZTM).
NZ_BOUNDS = (1_012_000.0, 4_700_000.0, 2_120_000.0, 6_234_000.0)
ELEV_COLL = re.compile(r"^\.?/?([^/]+)/([^/]+)/(dem|dsm)_1m/2193/collection\.json$")
IMG_COLL = re.compile(r"^\.?/?([^/]+)/([^/]+)/(rgb|rgbi)/2193/collection\.json$")
GSD = re.compile(r"_(\d+(?:\.\d+)?)m(?:$|_)")
SLOPE_BINS = (0, 2, 5, 15, 30, 90)
ELEV_BINS = (-50, 100, 300, 600, 1000, 1500, 4000)
RELIEF_BINS = (0, 25, 100, 250, 500, 1000, 4000)


# ----------------------------------------------------------------------------------------------- documents --
class Docs:
    """JSON (and GeoJSON) documents through terrain-s2's Http, cached on disk by URL."""

    def __init__(self, http, cache: Path, refresh: bool = False):
        self.http, self.cache, self.refresh = http, Path(cache), refresh

    def json(self, url: str, params: dict | None = None, source: str | None = None):
        from terrain_s2.acquire import cachefile
        key = hashlib.sha256((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()[:24]
        f = self.cache / "json" / f"{key}.json"
        d = None if self.refresh else cachefile.read(f)
        if d is None:
            d = self.http.json(url, params, source=source)
            cachefile.write(f, d)
        return d


def children(docs: Docs, root: str, pattern: re.Pattern, source: str):
    """[(url, match groups)] for the catalogue's child collections matching ``pattern``."""
    cat = docs.json(urljoin(root, "catalog.json"), source=source)
    out = []
    for link in cat.get("links", []):
        if link.get("rel") != "child":
            continue
        m = pattern.match(link.get("href", ""))
        if m:
            out.append((urljoin(root, link["href"][2:] if link["href"].startswith("./") else link["href"]),
                        m.groups()))
    return out


def capture_area_href(coll: dict) -> str | None:
    """The collection's capture-area GeoJSON asset, if it publishes one (key or roles naming 'capture')."""
    for k, a in (coll.get("assets") or {}).items():
        roles = " ".join(a.get("roles") or [])
        if "capture" in k.lower() or "capture" in roles.lower() or "capture-area" in str(a.get("href", "")):
            return a.get("href")
    return None


def item_tiles(coll: dict) -> list[str]:
    return [Path(l["href"]).stem for l in coll.get("links", []) if l.get("rel") == "item"]


def tiles_geometry(tile_ids):
    from shapely import box, union_all
    boxes = []
    for t in tile_ids:
        try:
            boxes.append(box(*grid.tile_bounds(t)))
        except ValueError:
            continue
    return union_all(boxes) if boxes else None


def geojson_to_2193(gj: dict):
    import geopandas as gpd
    from shapely import union_all
    feats = gj.get("features") if gj.get("type") == "FeatureCollection" else [{"type": "Feature", "geometry": gj,
                                                                               "properties": {}}]
    g = gpd.GeoDataFrame.from_features(feats)
    if g.empty:
        return None
    crs = 4326
    b = g.total_bounds
    if max(abs(b[0]), abs(b[2])) > 180:
        crs = 2193
    g = g.set_crs(crs, allow_override=True).to_crs(2193)
    return union_all(list(g.geometry.make_valid()))


def survey_record(docs: Docs, url: str, groups, kind: str, log=print) -> dict | None:
    """One collection: region, slug, dates, geometry in EPSG:2193 and where the geometry came from."""
    region, slug = groups[0], groups[1]
    try:
        c = docs.json(url, source=f"sr-audit-{kind}-collection")
    except Exception as e:  # noqa: BLE001 - one bad collection must not stop the audit
        log(f"  skipped {url}: {e}")
        return None
    interval = (c.get("extent", {}).get("temporal", {}).get("interval") or [[None, None]])[0]
    rec = dict(region=region, slug=c.get("linz:slug") or slug, folder=slug, url=url, title=c.get("title"),
               start=(interval[0] or "")[:10], end=(interval[1] or "")[:10], updated=c.get("updated"),
               licence=c.get("license"), n_tiles=len(item_tiles(c)), geometry=None, geometry_source=None)
    href = capture_area_href(c)
    if href:
        try:
            rec["geometry"] = geojson_to_2193(docs.json(urljoin(url, href), source=f"sr-audit-{kind}-capture"))
            rec["geometry_source"] = "capture_area"
        except Exception as e:  # noqa: BLE001
            log(f"  {rec['slug']}: capture area unreadable ({e}); using tile footprints")
    if rec["geometry"] is None:
        rec["geometry"] = tiles_geometry(item_tiles(c))
        rec["geometry_source"] = "tiles" if rec["geometry"] is not None else None
    if kind == "imagery":
        m = GSD.search(slug)
        gsd = c.get("gsd") or (c.get("summaries", {}).get("gsd") or [None])[0]
        rec["gsd_m"] = float(gsd) if gsd else (float(m.group(1)) if m else None)
        rec["product"] = groups[2]
    return rec


def surveys(docs: Docs, root: str, pattern, kind: str, workers: int, log=print, keep=None) -> list[dict]:
    cols = [(u, g) for u, g in children(docs, root, pattern, f"sr-audit-{kind}-catalog")
            if g[0] not in NATIONAL and (keep is None or keep(g))]
    log(f"{kind}: {len(cols)} collections")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(lambda ug: survey_record(docs, ug[0], ug[1], kind, log), cols))
    recs = [r for r in recs if r and r["geometry"] is not None]
    n_ca = sum(r["geometry_source"] == "capture_area" for r in recs)
    log(f"{kind}: {len(recs)} with a footprint ({n_ca} capture areas, {len(recs) - n_ca} from tile footprints)")
    return recs


# ---------------------------------------------------------------------------------------------------- land --
def load_land(path, http, store, sheets=None, log=print):
    """Land polygons (EPSG:2193), dissolved: ``path`` or LINZ 51153 over the audit window."""
    import geopandas as gpd
    from shapely import union_all
    window = audit_window(sheets)
    if path:
        g = gpd.read_file(path).to_crs(2193)
        log(f"land: {len(g)} polygons from {path}")
    else:
        from terrain_s2.acquire import linz_wfs
        g, info = linz_wfs.get_layer(http, 51153, window, store=store, source="linz-51153")
        log(f"land: LINZ 51153, {info.get('count')} polygons")
    from shapely import box
    return union_all(list(g.geometry.make_valid())).intersection(box(*window))


def audit_window(sheets=None):
    if not sheets:
        return NZ_BOUNDS
    bs = [grid.tile_bounds(s) for s in sheets]
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


# ----------------------------------------------------------------------------------------------- the tiles --
def land_tiles(land, scale: int = 10000, min_land_m2: float = 1.0) -> dict:
    """{tile id: {sheet, land_m2, geometry (land part)}} for every grid tile meeting land."""
    from shapely import box, prepare
    prepare(land)
    out = {}
    for t in grid.NZSheetGrid(scale).tiles(land.bounds):
        b = box(*grid.tile_bounds(t))
        if not land.intersects(b):
            continue
        part = land.intersection(b)
        if part.area >= min_land_m2:
            out[t] = dict(sheet=grid.parse(t)[0], land_m2=part.area, land=part)
    return out


def add_coverage(tiles: dict, recs: list[dict], prefix: str = "lidar") -> None:
    """Per tile: covered land area, the newest survey (by capture end) and the number of surveys."""
    from shapely import STRtree, union_all
    geoms = [r["geometry"] for r in recs]
    tree = STRtree(geoms)
    for t, a in tiles.items():
        idx = tree.query(a["land"], predicate="intersects")
        hits = [recs[i] for i in idx]
        if not hits:
            a.update({f"{prefix}_m2": 0.0, f"{prefix}_n": 0, f"{prefix}_latest": None, f"{prefix}_latest_end": None})
            if prefix == "lidar":
                a["gap_geom"] = a["land"]
            continue
        cov = union_all([recs[i]["geometry"] for i in idx]).intersection(a["land"])
        latest = max(hits, key=lambda r: r["end"] or "")
        a.update({f"{prefix}_m2": cov.area, f"{prefix}_n": len(hits), f"{prefix}_latest": latest["slug"],
                  f"{prefix}_latest_end": latest["end"]})
        if prefix == "lidar":
            a["gap_geom"] = a["land"].difference(cov)


def add_imagery(tiles: dict, recs: list[dict], max_gsd: float = 1.0) -> None:
    """Per tile with a gap: the newest imagery survey meeting the gap, its GSD and capture year, and the finest
    GSD among all surveys meeting it (surveys coarser than ``max_gsd`` m are ignored: satellite basemaps)."""
    from shapely import STRtree
    recs = [r for r in recs if r.get("gsd_m") is None or r["gsd_m"] <= max_gsd]
    tree = STRtree([r["geometry"] for r in recs])
    for a in tiles.values():
        g = a.get("gap_geom")
        a.update(img_latest=None, img_latest_year=None, img_latest_gsd_m=None, img_finest_gsd_m=None, img_n=0)
        if g is None or g.is_empty:
            continue
        hits = [recs[i] for i in tree.query(g, predicate="intersects")]
        if not hits:
            continue
        latest = max(hits, key=lambda r: r["end"] or "")
        gsds = [r["gsd_m"] for r in hits if r.get("gsd_m")]
        a.update(img_latest=latest["slug"], img_latest_year=(latest["end"] or "")[:4] or None,
                 img_latest_gsd_m=latest.get("gsd_m"), img_finest_gsd_m=min(gsds) if gsds else None, img_n=len(hits))


# ------------------------------------------------------------------------------------------------- GLO-30 --
def cop30_name(lat_sw: int, lon_sw: int) -> str:
    """Copernicus GLO-30 tile name for the 1 x 1 degree cell with south-west corner (lat_sw, lon_sw)."""
    ns = "N" if lat_sw >= 0 else "S"
    ew = "E" if lon_sw >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_sw):02d}_00_{ew}{abs(lon_sw):03d}_00_DEM"


def cop30_cells(bounds_2193) -> list[tuple[int, int]]:
    from rasterio.warp import transform_bounds
    w, s, e, n = transform_bounds("EPSG:2193", "EPSG:4326", *bounds_2193, densify_pts=21)
    return [(la, lo) for la in range(math.floor(s), math.floor(n) + 1) for lo in range(math.floor(w), math.floor(e) + 1)]


def cop30_path(cell, mode: str, cache: Path, http=None):
    """/vsicurl URL (``stream``) or a local copy (``download``); None where there is no tile (sea)."""
    name = cop30_name(*cell)
    url = f"{COP30_ROOT}{name}/{name}.tif"
    if mode == "stream":
        return "/vsicurl/" + url
    f = cache / "cop30" / f"{name}.tif"
    if f.exists():
        return str(f) if f.stat().st_size else None
    f.parent.mkdir(parents=True, exist_ok=True)
    try:
        f.write_bytes(http.get(url, ext="tif"))
    except IOError:
        f.write_bytes(b"")                      # no tile here (all sea): remembered as empty
        return None
    return str(f)


def terrain_stats(z, res: float = 30.0) -> dict:
    """Elevation, relief and slope statistics of a GLO-30 window (NaN = no data; cells at or below 0 m, mostly
    sea, are left out)."""
    import numpy as np
    v = np.isfinite(z) & (z > 0)
    if v.sum() < 4:
        return dict(cop_valid=float(v.mean()) if z.size else 0.0)
    zz = np.where(v, z, np.nan)
    gy, gx = np.gradient(zz, res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    s = slope[np.isfinite(slope)]
    e = zz[v]
    p5, p95 = np.percentile(e, [5, 95])
    return dict(cop_valid=float(v.mean()), elev_mean=float(e.mean()), elev_max=float(e.max()),
                relief_p95_p5=float(p95 - p5),
                slope_mean=float(s.mean()) if s.size else None,
                slope_gt15=float((s > 15).mean()) if s.size else None,
                slope_gt30=float((s > 30).mean()) if s.size else None)


def add_cop30(tiles: dict, mode: str, cache: Path, http, workers: int, log=print) -> None:
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from rasterio.vrt import WarpedVRT
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MULTIRANGE="YES")
    cells = sorted({c for t in tiles for c in cop30_cells(grid.tile_bounds(t))})
    log(f"GLO-30: {len(cells)} 1-degree tiles ({mode})")
    with ThreadPoolExecutor(max_workers=min(workers, 8)) as ex:
        paths = dict(zip(cells, ex.map(lambda c: cop30_path(c, mode, cache, http), cells)))

    def one(t):
        b = grid.tile_bounds(t)
        srcs = [p for c in cop30_cells(b) if (p := paths.get(c))]
        if not srcs:
            return t, dict(cop_valid=0.0)
        with rasterio.Env(**env):
            dss = [rasterio.open(p) for p in srcs]
            try:
                vrts = [WarpedVRT(d, crs="EPSG:2193", resampling=Resampling.bilinear, nodata=np.nan,
                                  dtype="float32") for d in dss]
                z, _ = merge(vrts, bounds=b, res=30.0, nodata=np.nan)
                for v in vrts:
                    v.close()
            finally:
                for d in dss:
                    d.close()
        return t, terrain_stats(z[0])
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for t, st in ex.map(one, sorted(tiles)):
            tiles[t].update(st)
            done += 1
            if done % 500 == 0:
                log(f"  GLO-30 statistics: {done}/{len(tiles)} tiles")


# ---------------------------------------------------------------------------------------- OpenTopography --
def ot_query(docs: Docs, bounds_ll, federated: bool) -> dict:
    x0, y0, x1, y1 = bounds_ll
    params = {"productFormat": "PointCloud", "minx": x0, "miny": y0, "maxx": x1, "maxy": y1, "detail": "true",
              "outputFormat": "json", "include_federated": str(federated).lower()}
    return docs.json(OT_CATALOG, params, source="sr-audit-otcatalog")


def add_ot(tiles: dict, docs: Docs, linz_slugs: set, pause_s: float = 1.0, log=print) -> list[dict]:
    """otCatalog per 1:50k sheet with gaps (bounds of the sheet's gap areas). Rows: sheet, dataset, whether
    OpenTopography hosts it, and whether a LINZ survey has the same name (a candidate not in nz-elevation)."""
    from rasterio.warp import transform_bounds
    from shapely import union_all

    from terrain_s2.stage1.catalogue import parse
    by_sheet = defaultdict(list)
    for a in tiles.values():
        g = a.get("gap_geom")
        if g is not None and not g.is_empty:
            by_sheet[a["sheet"]].append(g)
    rows = []
    for i, (sheet, gs) in enumerate(sorted(by_sheet.items())):
        u = union_all(gs)
        ll = transform_bounds("EPSG:2193", "EPSG:4326", *u.bounds, densify_pts=21)
        for fed in (False, True):
            try:
                ds = parse(ot_query(docs, ll, fed))
            except Exception as e:  # noqa: BLE001
                log(f"  otCatalog {sheet} (federated={fed}): {e}")
                continue
            for d in ds:
                rows.append(dict(sheet=sheet, federated_query=fed, name=d.name, title=d.title, ot_id=d.id,
                                 hosted=d.hosted, survey_start=d.survey_start, survey_end=d.survey_end,
                                 url=d.url, in_linz=_norm(d.name) in linz_slugs or _norm(d.title) in linz_slugs))
            time.sleep(pause_s)
        if (i + 1) % 25 == 0:
            log(f"  otCatalog: {i + 1}/{len(by_sheet)} sheets")
    seen, out = set(), []
    for r in rows:                              # a dataset found by both queries is kept once per sheet
        k = (r["sheet"], r["name"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


# ---------------------------------------------------------------------------------------------- summaries --
def histogram(tiles: dict, field: str, bins, weight: str) -> list[dict]:
    """Area-weighted histogram (km2) of a tile statistic, weighted by ``weight`` (lidar_m2 or gap_m2)."""
    out = [dict(lo=bins[i], hi=bins[i + 1], km2=0.0) for i in range(len(bins) - 1)]
    for a in tiles.values():
        v, w = a.get(field), a.get(weight) or 0.0
        if v is None or not w:
            continue
        for b in out:
            if b["lo"] <= v < b["hi"]:
                b["km2"] += w / 1e6
                break
    tot = sum(b["km2"] for b in out) or 1.0
    for b in out:
        b["share"] = round(b["km2"] / tot, 4)
        b["km2"] = round(b["km2"], 1)
    return out


def summarise(tiles: dict, ot_rows: list, lidar_recs: list, img_recs: list) -> dict:
    land = sum(a["land_m2"] for a in tiles.values()) / 1e6
    lidar = sum(a["lidar_m2"] for a in tiles.values()) / 1e6
    gap_tiles = [a for a in tiles.values() if a["gap_m2"] > 0]
    full_gap = [a for a in tiles.values() if a["gap_m2"] >= 0.99 * a["land_m2"]]
    img = defaultdict(float)
    year = defaultdict(float)
    for a in gap_tiles:
        g = a.get("img_latest_gsd_m")
        img["none" if g is None else f"{g:g} m"] += a["gap_m2"] / 1e6
        year[a.get("img_latest_year") or "none"] += a["gap_m2"] / 1e6
    hist = {f: {w: histogram(tiles, f, bins, w) for w in ("lidar_m2", "gap_m2")}
            for f, bins in (("slope_mean", SLOPE_BINS), ("elev_mean", ELEV_BINS), ("relief_p95_p5", RELIEF_BINS))}
    ot_new = sorted({(r["name"], r["title"]) for r in ot_rows if not r["in_linz"]})
    return dict(
        created=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        land_km2=round(land, 1), lidar_km2=round(lidar, 1), gap_km2=round(land - lidar, 1),
        lidar_share=round(lidar / land, 4) if land else None,
        n_land_tiles=len(tiles), n_tiles_with_gap=len(gap_tiles), n_tiles_all_gap=len(full_gap),
        n_lidar_surveys=len(lidar_recs), n_imagery_surveys=len(img_recs),
        lidar_geometry_sources={s: sum(r["geometry_source"] == s for r in lidar_recs) for s in ("capture_area", "tiles")},
        gap_km2_by_imagery_gsd={k: round(v, 1) for k, v in sorted(img.items())},
        gap_km2_by_imagery_year={k: round(v, 1) for k, v in sorted(year.items())},
        histograms=hist, ot_sheets_queried=len({r["sheet"] for r in ot_rows}),
        ot_datasets_not_in_linz=[dict(name=n, title=t) for n, t in ot_new])


def markdown(s: dict) -> str:
    L = ["# SR-A0 coverage audit", "", f"Created {s['created']}.", "",
         "| | km² | share |", "|---|---|---|",
         f"| Land (audited) | {s['land_km2']:,} | 1 |",
         f"| LiDAR DEM | {s['lidar_km2']:,} | {s['lidar_share']} |",
         f"| Gap | {s['gap_km2']:,} | {round(1 - (s['lidar_share'] or 0), 4)} |", "",
         f"Tiles (1:10k) on land: {s['n_land_tiles']}; with a gap: {s['n_tiles_with_gap']}; "
         f"entirely gap: {s['n_tiles_all_gap']}.",
         f"LiDAR surveys: {s['n_lidar_surveys']} (footprints: {s['lidar_geometry_sources']}).", ""]
    for f, d in s["histograms"].items():
        L += [f"## {f} (area-weighted)", "", "| bin | LiDAR km² | LiDAR share | gap km² | gap share |",
              "|---|---|---|---|---|"]
        for a, b in zip(d["lidar_m2"], d["gap_m2"]):
            L.append(f"| {a['lo']}–{a['hi']} | {a['km2']:,} | {a['share']} | {b['km2']:,} | {b['share']} |")
        L.append("")
    L += ["## Imagery over the gaps (newest survey)", "", "| GSD | gap km² |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in s["gap_km2_by_imagery_gsd"].items()]
    L += ["", "| capture year | gap km² |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in s["gap_km2_by_imagery_year"].items()]
    L += ["", f"## OpenTopography ({s['ot_sheets_queried']} sheets queried)", "",
          "Point clouds over gap sheets whose name matches no LINZ survey (check each: a different name for a "
          "LINZ survey, or data LINZ does not hold):", ""]
    L += [f"- `{d['name']}`: {d['title']}" for d in s["ot_datasets_not_in_linz"]] or ["- none"]
    return "\n".join(L) + "\n"


def write_outputs(out: Path, tiles: dict, lidar_recs, ot_rows, summary) -> dict:
    import geopandas as gpd
    from shapely import box, union_all
    out.mkdir(parents=True, exist_ok=True)
    gpkg = out / "sr_audit.gpkg"
    keep = sorted({k for a in tiles.values() for k in a} - {"land", "gap_geom"})
    ids = sorted(tiles)
    t = gpd.GeoDataFrame([dict({"tile_id": i}, **{k: tiles[i].get(k) for k in keep}) for i in ids],
                         geometry=[box(*grid.tile_bounds(i)) for i in ids], crs=2193)
    for c in ("land_m2", "lidar_m2", "gap_m2"):
        if c in t:
            t[c.replace("_m2", "_km2")] = t.pop(c) / 1e6
    t.to_file(gpkg, layer="tiles", driver="GPKG")
    cov = gpd.GeoDataFrame([{k: r[k] for k in ("region", "slug", "title", "start", "end", "updated", "n_tiles",
                                               "geometry_source")} for r in lidar_recs],
                           geometry=[r["geometry"] for r in lidar_recs], crs=2193)
    cov.to_file(gpkg, layer="coverage", driver="GPKG")
    gaps = [a["gap_geom"] for a in tiles.values() if a.get("gap_geom") is not None and not a["gap_geom"].is_empty]
    if gaps:
        g = gpd.GeoDataFrame(geometry=[union_all(gaps)], crs=2193).explode(index_parts=False).reset_index(drop=True)
        g["km2"] = g.area / 1e6
        g.sort_values("km2", ascending=False).to_file(gpkg, layer="gaps", driver="GPKG")
    if ot_rows:
        sheets = {r["sheet"] for r in ot_rows}
        o = gpd.GeoDataFrame(ot_rows, geometry=[box(*grid.tile_bounds(r["sheet"])) for r in ot_rows], crs=2193)
        o.to_file(gpkg, layer="ot_datasets", driver="GPKG")
        summary["ot_sheets_with_results"] = len(sheets)
    (out / "sr_audit.json").write_text(json.dumps(summary, indent=1))
    (out / "sr_audit.md").write_text(markdown(summary), encoding="utf-8")
    return dict(gpkg=str(gpkg), json=str(out / "sr_audit.json"), md=str(out / "sr_audit.md"))


# ---------------------------------------------------------------------------------------------------- main --
def run(args, http=None, log=print) -> dict:
    from terrain_s2.acquire.snapshot import SnapshotStore
    cache = Path(args.cache)
    store = SnapshotStore(cache / "snapshots")
    if http is None:
        from terrain_s2.acquire.http import Http
        http = Http(store=store)
    docs = Docs(http, cache, refresh=args.refresh)
    sheets = args.sheets or None
    land = load_land(args.land, http, store, sheets, log)
    tiles = land_tiles(land)
    log(f"land: {len(tiles)} 1:10k tiles, {sum(a['land_m2'] for a in tiles.values()) / 1e6:,.0f} km2")
    lidar = surveys(docs, args.elevation_root, ELEV_COLL, "elevation", args.workers, log,
                    keep=lambda g: g[2] == "dem")
    add_coverage(tiles, lidar, "lidar")
    for a in tiles.values():
        a["gap_m2"] = max(a["land_m2"] - a["lidar_m2"], 0.0)
        a["gap_share"] = a["gap_m2"] / a["land_m2"] if a["land_m2"] else 0.0
    img = []
    if args.imagery:
        img = surveys(docs, args.imagery_root, IMG_COLL, "imagery", args.workers, log)
        add_imagery(tiles, img, args.max_gsd)
    if args.cop30 != "none":
        add_cop30(tiles, args.cop30, cache, http, args.workers, log)
    ot_rows = []
    if args.ot:
        slugs = {_norm(r["slug"]) for r in lidar} | {_norm(r["title"]) for r in lidar}
        ot_rows = add_ot(tiles, docs, slugs, args.ot_pause, log)
    summary = summarise(tiles, ot_rows, lidar, img)
    summary["arguments"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    paths = write_outputs(Path(args.out), tiles, lidar, ot_rows, summary)
    log(f"gap: {summary['gap_km2']:,} km2 of {summary['land_km2']:,} km2 land "
        f"(LiDAR share {summary['lidar_share']}); wrote {paths['gpkg']}")
    return dict(summary=summary, paths=paths)


def parser():
    import os
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = Path(os.environ.get("TERRAIN_DATA_DIR") or Path.home() / "terrain_data")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--cache", default=str(data / "sr_audit_cache"), help="document cache and snapshots")
    ap.add_argument("--land", help="land polygons (any OGR file); default LINZ 51153 via WFS (LINZ_API_KEY)")
    ap.add_argument("--sheets", nargs="*", help="limit to these 1:50k sheets (e.g. BW24), for testing")
    ap.add_argument("--cop30", default="download", choices=["none", "stream", "download"],
                    help="GLO-30 statistics: none, stream (HTTP range reads) or download whole tiles to the cache")
    ap.add_argument("--no-imagery", dest="imagery", action="store_false")
    ap.add_argument("--no-ot", dest="ot", action="store_false", help="skip OpenTopography")
    ap.add_argument("--ot-pause", type=float, default=1.0, help="seconds between otCatalog requests")
    ap.add_argument("--max-gsd", type=float, default=1.0, help="ignore imagery coarser than this (m)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--refresh", action="store_true", help="re-read cached STAC and API documents")
    ap.add_argument("--elevation-root", default=ELEV_ROOT)
    ap.add_argument("--imagery-root", default=IMAGERY_ROOT)
    return ap


def main(argv=None) -> int:
    run(parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
