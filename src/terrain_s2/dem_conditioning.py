"""The honest and burned 1 m DEMs of a catchment (integration plan §8.2-8.4; Stage 2 design §6.1), from stage A.

Inputs: a catchment folder after stage A (``network_a.gpkg``: ``structures``, ``channels``, ``catchment``;
``catchment.gpkg``: ``tiles``) and the tile bundles' 1 m ``dem.tif``. The DEM is mosaicked from each tile's core,
over the catchment buffered by ``clip_buffer_m`` (cells further out are NODATA). Every modification writes
``min(z, new)`` (the DEM is never raised) and only within its corridor. Each cell's ``modification_source`` code:

====  ==============================  =======  =======  ===========================================================
code  modification                    honest   burned   method
====  ==============================  =======  =======  ===========================================================
0     unmodified                      yes      yes      -
1     unremoved bridge deck removed   yes      yes      a deck is where the cutline's own profile stands at least
                                                        ``deck_min_m`` above the line between its ends (else
                                                        ``no_deck``); over that span (+ 2 m) and the channel width,
                                                        each line parallel to the cutline is interpolated between its
                                                        two ends (the terrain either side of the deck). (9 Dec: a test
                                                        on every parallel line found "decks" at 15 of SH12's 19
                                                        bridges, cutting banks where the section changes)
2     culvert burned                  -        yes      bed linear from ``invert_up`` to ``invert_dn`` along the
                                                        cutline, over the burn width
3     channel obstruction breached    yes      yes      not available yet (needs 1 m breach paths)
4     continuity repair               yes      yes      stage A's joins (``channel_source == "join"``) that do not
                                                        cross a structure's cutline: bed linear between the beds at
                                                        their two ends, over the adjoining channel's width
====  ==============================  =======  =======  ===========================================================

Which culverts are burned (§8.3; ``DEFAULTS``): class ``culvert`` with a tier of at least ``min_tier``, or a recorded
structure (``recorded_always``); never one on a stopbank or without a cutline, and not one whose channel is a drain
(``channel_class``; ``burn_drains``, off: drains are not burned; 9 Dec, Matt doubted a culvert burn on a drain at
SH12). The burn width is the channel width
when it is at least ``burn_min_width_m`` (an open channel); below that, ``below_min`` decides: ``none`` (the structure
only, not burned), ``narrow`` (the opening, else ``narrow_default_m``) or ``full`` (the channel width). A burn cutting
deeper than ``max_cut_m`` below the DEM is not made (``too_deep``). Each structure's outcome per variant goes in
``conditioning.gpkg`` (``burn_<variant>``), with a routing check: on a window around the cutline, does D8 flow on the
filled DEM, from the upstream end, reach the downstream end, within ``check_reach_m`` + half the channel width
(``flows_<dem>``: ``yes``; ``reversed`` when only the other way, from the downstream end to the upstream one, so the
cutline's direction is in doubt; ``no``)? That is acceptance test 2 of §8.4. A structure blocked on every DEM, burned
or not, usually has a cutline that does not follow the channel: one to review.

Variants (``VARIANTS``): ``honest`` (codes 1, 3, 4), ``burned`` (the §8.3 defaults) and ``burned_narrow`` (narrow
culverts burned at their opening: the open question of §8.3). Outputs, in ``<catchment>/dem/``: ``dem_raw.tif`` (the
mosaic), ``dem_<variant>.tif``, ``modification_<variant>.tif`` (uint8 codes; 255 NODATA), ``conditioning.gpkg``
(``structures``, with ``end_offset_m``: the larger distance from a cutline end to the nearest channel line, so burns
off the channel can be found; ``repairs``) and ``conditioning.json`` (parameters, counts per code and outcome,
version).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NODATA = -9999.0
MOD_NODATA = 255
TIER_RANK = {"low": 1, "medium": 2, "high": 3, "bridge": 3, "bridge_or_open": 3}

DEFAULTS = dict(
    min_tier="medium",           # high | medium | low
    classes=("culvert",),        # classes eligible for burning
    recorded_always=True,        # recorded structures always included
    burn_drains=False,           # culverts on a drain (channel_class) are not burned (rule: drains are not burned)
    burn_min_width_m=4.0,        # channel width at or above which a culvert is burned as an open channel
    below_min="none",            # none | narrow | full
    narrow_default_m=1.0,        # 'narrow' width when no opening is recorded
    max_cut_m=15.0,              # deeper burns are not made (flagged too_deep)
    bridges="remove_deck",       # remove_deck | none
    deck_min_m=0.5,              # a deck is present where the interpolation lowers the DEM by this much somewhere
    repairs=True,
    repair_max_cut_m=1.0,        # a repair cutting deeper is not made (flagged too_deep)
    repair_width_default_m=1.0,  # when the adjoining channel has no width
    repair_width_max_m=5.0,
    end_radius_m=2.0,            # a repair's end bed: the lowest DEM within this distance of the end
    clip_buffer_m=200.0,         # around the catchment; None: the whole bounding box
    check_window_m=60.0,         # routing check: window around the cutline
    check_reach_m=5.0,           # flow reaches the downstream end within this + half the channel width (the
                                 # inverts are the lowest DEM within 5 m of each end)
)
VARIANTS = {"honest": None, "burned": {}, "burned_narrow": {"below_min": "narrow"}}


# --- the DEM mosaic -----------------------------------------------------------------------------------------------

def mosaic(tiles, bundles, bounds):
    """1 m DEM over ``bounds`` (x0, y0, x1, y1, snapped outwards to whole metres) from each tile's core: (z, T, crs);
    NaN where no tile."""
    import geopandas as gpd
    import rasterio
    from affine import Affine
    from rasterio.windows import from_bounds
    x0, y0, x1, y1 = np.floor(bounds[0]), np.floor(bounds[1]), np.ceil(bounds[2]), np.ceil(bounds[3])
    T = Affine(1.0, 0.0, x0, 0.0, -1.0, y1)
    z = np.full((int(y1 - y0), int(x1 - x0)), np.nan, np.float32)
    crs = None
    for t in tiles:
        f = Path(bundles) / t / "dem.tif"
        if not f.exists():
            continue
        cx0, cy0, cx1, cy1 = gpd.read_file(Path(bundles) / t / "aoi.geojson").to_crs(2193).total_bounds
        a, b = max(x0, np.floor(cx0)), max(y0, np.floor(cy0))
        c, d = min(x1, np.ceil(cx1)), min(y1, np.ceil(cy1))
        if c <= a or d <= b:
            continue
        with rasterio.open(f) as s:
            crs = crs or s.crs
            w = s.read(1, window=from_bounds(a, b, c, d, s.transform), out_shape=(int(d - b), int(c - a)),
                       boundless=True, fill_value=np.nan).astype(np.float32)
            if s.nodata is not None:
                w[w == s.nodata] = np.nan
        r0, c0 = int(y1 - d), int(a - x0)
        sub = z[r0:r0 + w.shape[0], c0:c0 + w.shape[1]]
        fill = np.isnan(sub) & np.isfinite(w)
        sub[fill] = w[fill]
    return z, T, crs


# --- corridors ----------------------------------------------------------------------------------------------------

def corridor(line, width, T, shape):
    """Cells within ``width / 2`` of ``line`` (flat ends; at least the cells the line touches): (rows, cols, s, o),
    ``s`` the fraction along the line (0 at its start), ``o`` the signed offset from it (m, left positive)."""
    import shapely
    from rasterio.features import rasterize
    half = max(float(width), 0.0) / 2.0
    shp = [(line, 1)]
    if half > 0.5:
        poly = line.buffer(half, cap_style="flat")
        if not poly.is_empty:
            shp.append((poly, 1))
    m = rasterize(shp, out_shape=shape, transform=T, fill=0, all_touched=True, dtype="uint8") > 0
    rr, cc = np.nonzero(m)
    if not len(rr):
        return rr, cc, np.zeros(0), np.zeros(0)
    x = T.c + (cc + 0.5) * T.a
    y = T.f + (rr + 0.5) * T.e
    pts = shapely.points(x, y)
    L = max(line.length, 1e-9)
    d = shapely.line_locate_point(line, pts)
    s = np.clip(d / L, 0.0, 1.0)
    # signed distance from the line itself (it may bend): left of the local direction is positive
    p0 = shapely.line_interpolate_point(line, np.clip(d - 0.5, 0.0, L))
    p1 = shapely.line_interpolate_point(line, np.clip(d + 0.5, 0.0, L))
    tx, ty = shapely.get_x(p1) - shapely.get_x(p0), shapely.get_y(p1) - shapely.get_y(p0)
    q = shapely.line_interpolate_point(line, d)
    side = np.sign(tx * (y - shapely.get_y(q)) - ty * (x - shapely.get_x(q)))
    o = side * shapely.distance(line, pts)
    return rr, cc, s, o


def _end_normals(line):
    """Left unit normals of the line's first and last metre: ((nx, ny) at the start, (nx, ny) at the end)."""
    L = line.length
    out = []
    for a, b in ((0.0, min(1.0, L)), (max(L - 1.0, 0.0), L)):
        p, q = line.interpolate(a), line.interpolate(b)
        dx, dy = q.x - p.x, q.y - p.y
        n = np.hypot(dx, dy) or 1.0
        out.append((-dy / n, dx / n))
    return out


def _sample(z, T, x, y, radius=0.0):
    """Lowest finite DEM value within ``radius`` of each point (the nearest cell when 0); NaN if none."""
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    out = np.full(len(x), np.nan)
    k = int(np.ceil(radius))
    for i, (xx, yy) in enumerate(zip(x, y)):
        r, c = int((T.f - yy) // -T.e), int((xx - T.c) // T.a)
        r0, r1, c0, c1 = max(r - k, 0), min(r + k + 1, z.shape[0]), max(c - k, 0), min(c + k + 1, z.shape[1])
        if r1 <= r0 or c1 <= c0:
            continue
        w = z[r0:r1, c0:c1]
        if np.isfinite(w).any():
            out[i] = np.nanmin(w)
    return out


# --- modifications ------------------------------------------------------------------------------------------------

def _lower(z, mod, rr, cc, new, code):
    """Write ``min(z, new)`` at the cells; mark the cells actually lowered (by > 1 mm) with ``code``."""
    cur = z[rr, cc]
    ok = np.isfinite(new) & np.isfinite(cur) & (new < cur - 1e-3)
    z[rr[ok], cc[ok]] = new[ok].astype(np.float32)
    mod[rr[ok], cc[ok]] = code
    return int(ok.sum())


def bridge_plan(z0, T, row, P):
    """Deck removal under a bridge: (rows, cols, new) or None with the reason."""
    w = float(row.channel_width) if np.isfinite(row.channel_width) and row.channel_width > 0 else 0.0
    if row.geometry is None or row.geometry.is_empty:
        return None, "no_cutline"
    line = row.geometry
    rr, cc, s, o = corridor(line, w, T, z0.shape)
    if not len(rr):
        return None, "outside"
    (ax, ay), (bx, by) = line.coords[0][:2], line.coords[-1][:2]
    (nax, nay), (nbx, nby) = _end_normals(line)                    # each cell's line parallel to the cutline
    # the deck: where the cutline's own profile stands at least deck_min_m above the line between its ends
    rc, ccc, sc, _ = corridor(line, 0.0, T, z0.shape)
    za0, zb0 = _sample(z0, T, [ax, bx], [ay, by])
    excess = z0[rc, ccc] - (za0 + (zb0 - za0) * sc)
    if not np.isfinite(excess).any() or np.nanmax(excess) < P["deck_min_m"]:
        return None, "no_deck"
    on = np.nan_to_num(excess) >= P["deck_min_m"] / 2.0
    pad = 2.0 / max(line.length, 1.0)
    s0, s1 = sc[on].min() - pad, sc[on].max() + pad                     # the deck's span along the cutline
    za = _sample(z0, T, ax + o * nax, ay + o * nay)
    zb = _sample(z0, T, bx + o * nbx, by + o * nby)
    new = za + (zb - za) * s
    k = (s >= s0) & (s <= s1)
    return (rr[k], cc[k], new[k]), "deck_removed"


def culvert_width(row, P, below_min):
    """The burn width and the reason (``open_channel`` / ``narrow`` / ``full`` / ``structure_only``)."""
    w = float(row.channel_width) if np.isfinite(row.channel_width) else np.nan
    if np.isfinite(w) and w >= P["burn_min_width_m"]:
        return w, "open_channel"
    if below_min == "narrow":
        op = getattr(row, "opening_estimate", None)
        op = float(op) if op is not None and np.isfinite(float(op)) else P["narrow_default_m"]
        return op, "narrow"
    if below_min == "full" and np.isfinite(w) and w > 0:
        return w, "full"
    return 0.0, "structure_only"


def eligible(row, P):
    """None if the structure may be burned, else why not."""
    if row.geometry is None or row.geometry.is_empty:
        return "no_cutline"
    sb = row.get("on_stopbank")
    if sb is not None and sb == sb and bool(sb):              # null (no stopbank layer yet) is not on a stopbank
        return "on_stopbank"
    if row["class"] == "recorded" and P["recorded_always"]:
        return None
    if row["class"] not in P["classes"]:
        return "class_excluded"
    if not P["burn_drains"] and row.get("channel_class") == "drain":
        return "drain"
    if TIER_RANK.get(row.tier, 0) < TIER_RANK[P["min_tier"]]:
        return "below_tier"
    if not (np.isfinite(row.invert_up) and np.isfinite(row.invert_dn)):
        return "no_invert"
    return None


def culvert_plan(z0, T, row, P, below_min):
    why = eligible(row, P)
    if why:
        return None, why, 0.0
    w, how = culvert_width(row, P, below_min)
    if how == "structure_only":
        return None, how, 0.0
    rr, cc, s, _ = corridor(row.geometry, w, T, z0.shape)
    if not len(rr):
        return None, "outside", w
    new = row.invert_up + (row.invert_dn - row.invert_up) * s
    cut = np.nanmax(z0[rr, cc] - new) if np.isfinite(z0[rr, cc]).any() else 0.0
    if cut > P["max_cut_m"]:
        return None, "too_deep", w
    return (rr, cc, new), how, w


def repair_plan(z0, T, line, width, P):
    rr, cc, s, _ = corridor(line, width, T, z0.shape)
    if not len(rr):
        return None, "outside"
    (ax, ay), (bx, by) = line.coords[0][:2], line.coords[-1][:2]
    za, zb = _sample(z0, T, [ax, bx], [ay, by], P["end_radius_m"])
    if not (np.isfinite(za) and np.isfinite(zb)):
        return None, "no_bed"
    new = za + (zb - za) * s
    cut = np.nanmax(z0[rr, cc] - new) if np.isfinite(z0[rr, cc]).any() else 0.0
    if cut > P["repair_max_cut_m"]:
        return None, "too_deep"
    return (rr, cc, new), "repaired"


# --- the routing check (§8.4, test 2) -----------------------------------------------------------------------------

def flow_check(z, T, line, P, width=0.0):
    """``yes`` if D8 flow passes from the line's start to its end (``flows_through``), ``reversed`` if only from its
    end to its start, ``no`` if neither; None without data at the start."""
    f = flows_through(z, T, line, P, width)
    if f is None or f:
        return None if f is None else "yes"
    from shapely.geometry import LineString
    return "reversed" if flows_through(z, T, LineString(line.coords[::-1]), P, width) else "no"


def flows_through(z, T, line, P, width=0.0):
    """On a window around ``line``, filled (window edges and NODATA are outlets), does D8 flow from the line's start
    reach within ``check_reach_m`` + ``width / 2`` of its end? None if the window has no data at the start."""
    import pyflwdir
    from . import hydro
    b = line.bounds
    pad = P["check_window_m"]
    r0 = max(int((T.f - (b[3] + pad)) // -T.e), 0)
    r1 = min(int((T.f - (b[1] - pad)) // -T.e) + 1, z.shape[0])
    c0 = max(int((b[0] - pad - T.c) // T.a), 0)
    c1 = min(int((b[2] + pad - T.c) // T.a) + 1, z.shape[1])
    w = z[r0:r1, c0:c1].astype(np.float64)
    if w.size == 0:
        return None
    (ax, ay), (bx, by) = line.coords[0][:2], line.coords[-1][:2]
    ra, ca = int((T.f - ay) // -T.e) - r0, int((ax - T.c) // T.a) - c0
    if not (0 <= ra < w.shape[0] and 0 <= ca < w.shape[1]) or not np.isfinite(w[ra, ca]):
        return None
    _, d8 = hydro.fill(w)
    flw = pyflwdir.from_array(d8, ftype="d8", latlon=False)
    ds = flw.idxs_ds
    ncol = w.shape[1]
    i = ra * ncol + ca
    xb, yb = (bx - T.c) / T.a - c0 - 0.5, (T.f - by) / -T.e - r0 - 0.5
    reach = P["check_reach_m"] + (width / 2.0 if np.isfinite(width) else 0.0)
    for _ in range(int(4 * line.length + 4 * pad)):
        r, c = divmod(i, ncol)
        if np.hypot(c - xb, r - yb) <= reach:
            return True
        j = int(ds[i])
        if j == i or j < 0:
            return False
        i = j
    return False


# --- the catchment ------------------------------------------------------------------------------------------------

def _write(path, a, T, crs, nodata, kind):
    import rasterio
    from rasterio.enums import Resampling
    prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype, crs=crs, transform=T,
                nodata=nodata, tiled=True, blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER",
                predictor=3 if kind == "float" else 2)
    with rasterio.open(path, "w", **prof) as d:
        d.write(a, 1)
        d.build_overviews([2, 4, 8, 16, 32], Resampling.average if kind == "float" else Resampling.nearest)


def _counts(s):
    return {str(k): int(v) for k, v in s.value_counts().items()}


def _tier(evidence):
    try:
        return json.loads(evidence).get("tier")
    except (TypeError, ValueError):
        return None


def run(catchment_dir, bundles, params=None, variants=None, write=True, log=print):
    """Write the catchment's honest and burned DEMs (module docstring); returns the summary (``conditioning.json``)."""
    import geopandas as gpd
    import shapely
    from rasterio.features import rasterize
    from . import __version__
    P = dict(DEFAULTS, **(params or {}))
    P["classes"] = tuple(P["classes"]) if not isinstance(P["classes"], str) else tuple(P["classes"].split(","))
    variants = dict(VARIANTS if variants is None else variants)
    cd = Path(catchment_dir)
    net = cd / "network_a.gpkg"
    S = gpd.read_file(net, layer="structures")
    S["tier"] = S.evidence.map(_tier)
    C = gpd.read_file(net, layer="channels")
    cat = gpd.read_file(net, layer="catchment").to_crs(2193).union_all()
    tiles = list(gpd.read_file(cd / "catchment.gpkg", layer="tiles").tile_id)
    area = cat.buffer(P["clip_buffer_m"]) if P["clip_buffer_m"] is not None else cat.envelope
    z0, T, crs = mosaic(tiles, bundles, area.bounds)
    if P["clip_buffer_m"] is not None:
        inside = rasterize([(area, 1)], out_shape=z0.shape, transform=T, fill=0, dtype="uint8") > 0
        z0[~inside] = np.nan
    log(f"{len(tiles)} tiles; DEM {z0.shape[1]} x {z0.shape[0]} m, {np.isfinite(z0).mean():.1%} with data; "
        f"{len(S)} structures, {len(C)} channel lines")
    out = cd / "dem"
    if write:
        out.mkdir(exist_ok=True)
        _write(out / "dem_raw.tif", np.where(np.isfinite(z0), z0, NODATA).astype(np.float32), T, crs, NODATA, "float")

    # the honest DEM: bridges (1) and repairs (4), shared by every variant
    zh = z0.copy()
    mh = np.where(np.isfinite(z0), 0, MOD_NODATA).astype(np.uint8)
    S["bridge"] = None
    if P["bridges"] == "remove_deck":
        for k, row in S[S["class"] == "bridge"].iterrows():
            plan, why = bridge_plan(z0, T, row, P)
            S.loc[k, "bridge"] = why
            if plan:
                _lower(zh, mh, *plan, 1)
    rep = []
    if P["repairs"] and "channel_source" in C:
        J = C[C.channel_source == "join"]
        cuts = shapely.STRtree(S.geometry.buffer(2.0).to_numpy()) if len(S) else None
        others = C[C.channel_source != "join"]
        ot = shapely.STRtree(others.geometry.to_numpy()) if len(others) else None
        for g in J.geometry:
            if g is None or g.is_empty or g.geom_type != "LineString":
                continue
            rec = dict(geometry=g, length_m=round(g.length, 1))
            if cuts is not None and len(cuts.query(g, predicate="intersects")):
                rec.update(outcome="crosses_structure", width_m=np.nan)
                rep.append(rec)
                continue
            w = np.nan
            if ot is not None:
                end = shapely.points(*g.coords[-1][:2])
                i = ot.nearest(end)
                w = float(others.width_m.iloc[i]) if "width_m" in others else np.nan
            w = P["repair_width_default_m"] if not np.isfinite(w) or w <= 0 else min(w, P["repair_width_max_m"])
            plan, why = repair_plan(z0, T, g, w, P)
            rec.update(outcome=why, width_m=round(w, 2))
            if plan:
                rec["cells"] = _lower(zh, mh, *plan, 4)
            rep.append(rec)
    R = gpd.GeoDataFrame(rep, geometry="geometry", crs=2193) if rep else gpd.GeoDataFrame(geometry=[], crs=2193)

    # routing check on the raw DEM
    def check(z):
        return [flow_check(z, T, g, P, w) if g is not None and not g.is_empty else None
                for g, w in zip(S.geometry, S.channel_width.astype(float))]
    S["flows_raw"] = check(z0)
    # how far the cutline's ends are from the network's channel lines: a burn far from them is not on the channel
    chans = C[C.class_v2 != "flow path"] if "class_v2" in C else C
    ct = shapely.STRtree(chans.geometry.to_numpy()) if len(chans) else None

    def end_offset(g):
        if ct is None or g is None or g.is_empty:
            return np.nan
        ends = shapely.points([g.coords[0][:2], g.coords[-1][:2]])
        return round(float(max(chans.geometry.iloc[int(ct.nearest(q))].distance(q) for q in ends)), 1)
    S["end_offset_m"] = [end_offset(g) for g in S.geometry]
    summary = dict(version=__version__, catchment=str(cd), tiles=tiles, params={k: (list(v) if isinstance(v, tuple)
                   else v) for k, v in P.items()}, shape=list(z0.shape), transform=list(T)[:6],
                   bridges={str(k): int(v) for k, v in S.bridge.value_counts().items()},
                   repairs={str(k): int(v) for k, v in R.outcome.value_counts().items()} if len(R) else {},
                   channel_obstructions="not available (no 1 m breach paths yet)", variants={})
    for name, opts in variants.items():
        z, m = zh.copy(), mh.copy()
        if opts is not None:
            below = opts.get("below_min", P["below_min"])
            Q = dict(P, **opts)
            col, wcol = f"burn_{name}", f"burn_width_{name}"
            S[col], S[wcol] = None, np.nan
            for k, row in S.iterrows():
                plan, why, w = culvert_plan(z0, T, row, Q, below)
                if plan:
                    n = _lower(z, m, *plan, 2)
                    why = why if n else "no_change"
                S.loc[k, col], S.loc[k, wcol] = why, w
        S[f"flows_{name}"] = check(z)
        codes, counts = np.unique(m[m != MOD_NODATA], return_counts=True)
        summary["variants"][name] = dict(
            cells_per_code={int(c): int(n) for c, n in zip(codes, counts)},
            burn={str(k): int(v) for k, v in S[f"burn_{name}"].value_counts().items()} if opts is not None else None,
            flows=_counts(S[f"flows_{name}"]), raised=int(np.nansum(z > z0 + 1e-6)))
        log(f"{name}: {summary['variants'][name]}")
        if write:
            _write(out / f"dem_{name}.tif", np.where(np.isfinite(z), z, NODATA).astype(np.float32), T, crs, NODATA,
                   "float")
            _write(out / f"modification_{name}.tif", m, T, crs, MOD_NODATA, "int")
        del z, m
    summary["flows_raw"] = _counts(S.flows_raw)
    if write:
        S.to_file(out / "conditioning.gpkg", layer="structures", driver="GPKG")
        if len(R):
            R.to_file(out / "conditioning.gpkg", layer="repairs", driver="GPKG")
        (out / "conditioning.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary
