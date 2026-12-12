"""The catchment from the LiDAR, starting from MfE's sea-draining catchment (stage A version 4; Matt, 3 Dec 2026).

MfE's catchments are drawn at about 1:50,000 and end at LINZ's mean high water springs line, so near the coast they can
decide where water goes: at SH12 a side channel that drains to the main channel downstream (north) of the boundary was
cut off, and stage A routed it another way. The LiDAR is flown within three hours of low tide, so it carries the
channels below MHWS. Here:

1. **A larger window**: the catchment plus ``window_m``, on stage A's conditioned 5 m DEM (``coarse_dem``: channels
   burned by evidence, culverts cut), enclosed holes filled, breached by least cost.
2. **The exit**: where the main OSM waterway leaves the MfE polygon (``routed_network.osm_outlet``), else the routing's
   mouth (``choose_outlet``), snapped to the routed flow: the cell with the largest upstream area within
   ``exit_snap_m``, inside the polygon where possible (``snap_exit``).
3. **Downstream to below spring high water, along the channel only**: the reference level is the median height of the
   MfE boundary within ``ref_radius_m`` of the exit (about MHWS, the line the boundary follows), or, where the boundary
   there has no DEM (it crosses an estuary's water: the Avon, 11 Dec; Matt's choice), the median of the LiDAR within
   ``ref_radius_m`` of the exit (``ref_source``); the path goes down the
   routed flow from the exit until the ground around it (the median within ``flank_m``) is ``extend_drop_m`` below that
   level, or it reaches open water (a flat surface, within ``flat_m``, below the reference level: hydro-flattened water,
   where the routed path only wanders), or another channel joins it whose own catchment is more than ``join_jump`` of
   what the path already drains and at least ``join_min_km2`` (another river sharing the estuary: stopping there keeps
   the two apart), or ``extend_max_m`` is reached, or the DEM ends.
3b. **Other mouths** (``multi_outlet``; Matt, 12 Dec: NZ rivers often end in several mouths, an oversight of the one
   outlet design): ground of MfE's polygon that drains to another mouth (``other_mouths``: enough of it, mostly from
   the polygon, and at the sea: not ground draining inland off the window) is the same catchment when a channel joins it to the main system (a connected system of mapped
   lines and detected reaches running in both basins); its exit is where its flow leaves the polygon and its path runs
   down the same way, from its own reference level. An exit whose flow reaches the sea at the main mouth (the two
   systems meet beyond the polygon, past the end of the main path: Kaikokopu) has no outlet of its own: the main
   outlet moves down to where it joins (``same_mouth_km2``). Mouths no channel joins are left out (other catchments).
   ``other_outlets`` in the record; stage A routes to every outlet.
3c. **On to the sea along the mapped waterways** (``sea_route``; Kaikokopu, 12 Dec): a path that runs its whole
   ``extend_max_m`` without meeting a stop and never comes within ``sea_route_min_m`` of the sea (OSM coastline and
   tidal areas; drains burned below sea level in a drained lowland: the window's routing takes whichever trench
   reaches an edge, here inland, away from the canal's mouth; a path that comes nearer is left as it is: Waipu's
   ended 56 m from the coastline, in its estuary) goes on by least cost along the OSM rivers, canals and streams
   (within ``sea_route_corridor_m``) to the nearest cell within ``coast_m`` of the sea, up to ``sea_route_max_m``;
   the window is routed again with that end as an outlet (``reroute``), and the steps after use that routing.
   ``sea_route_m`` (or ``sea_route``, why not) in the record.
4. **The catchment from the LiDAR**: every cell of the window whose flow, on the same routing, reaches the new outlet(s),
   with nothing excluded away from the river (Matt, 3 Dec: a corridor of 100 m around the path left a 200 m strip down
   the channel and cut out ground to the north and south that drains through the outlet). ``window_edge_km``: how much
   of the catchment's edge lies on the window's (more than 0: ``window_m`` may be too small there).
5. **Guards**: below ``refine_min_km2`` of MfE area, or when the area changes by more than ``refine_max_change`` or the
   overlap with MfE (intersection over union) falls below ``refine_min_iou``, MfE's polygon is kept and the reason
   reported.

``refine`` returns (polygon or None, outlet (x, y) or None, record, path line or None). The record carries the areas,
the overlap, the levels, the path length and the reason when MfE's polygon is kept; ``_extra`` (popped by the caller)
holds the other outlets' ((x, y), path line).
"""
from __future__ import annotations

import numpy as np

DEFAULTS = dict(refine_catchment=True, window_m=1500.0, extend_max_m=1000.0, extend_drop_m=2.0, ref_radius_m=100.0,
                flank_m=25.0, flat_m=0.02, join_jump=0.2, join_min_km2=0.5, refine_min_km2=0.5, refine_max_change=0.3,
                refine_min_iou=0.7, exit_snap_m=50.0, multi_outlet=True, mouth_min_km2=0.5, mouth_min_share=0.05,
                mouth_inside_share=0.5, link_min_m=200.0, link_tol_m=2.0, link_step_m=5.0, mouth_max_rise_m=2.0,
                sea_route=True, sea_route_min_m=250.0, sea_route_corridor_m=10.0, sea_route_max_m=5000.0)


def _cell(T, shape, x, y):
    r = int(np.clip((T.f - y) // abs(T.e), 0, shape[0] - 1))
    c = int(np.clip((x - T.c) // T.a, 0, shape[1] - 1))
    return r, c


def _xy(T, r, c):
    return float(T.c + (c + 0.5) * T.a), float(T.f + (r + 0.5) * T.e)


def fill_holes(z, nodata):
    """Missing cells enclosed by data (water without ground returns, gaps) filled from their nearest valid cell, so
    the routing passes through them: pyflwdir makes every cell beside missing data an outlet, and one hole in a river
    captured all the drainage above it (catchments 4383 and 8680 kept MfE's polygons, 3 Dec). Missing data open to the
    window's edge (the sea beyond the LiDAR) stays missing. Returns (z, holes filled, cells filled)."""
    from scipy import ndimage as ndi
    valid = z != nodata
    holes = ndi.binary_fill_holes(valid) & ~valid
    if not holes.any():
        return z, 0, 0
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    z = z.copy()
    z[holes] = z[idx[0][holes], idx[1][holes]]
    return z, int(ndi.label(holes)[1]), int(holes.sum())


def confluence_stop(path, upa, outside, P, inside_share=None):
    """The index on ``path`` at which another river joins: the first step (outside MfE's polygon, ``outside``) where the
    upstream area grows by more than ``join_jump`` of what the path drained and by at least ``join_min_km2``, and the
    ground that joins lies mostly outside MfE's polygon (``inside_share(i)`` < 0.5: a channel from inside the polygon
    that joins just outside it is the catchment's own, as SH12's side channel); None when none does."""
    a = np.asarray(upa, float)
    for i in range(1, len(path)):
        if not outside[i]:
            continue
        prev, cur = a[path[i - 1]], a[path[i]]
        if cur - prev >= P["join_min_km2"] * 1e6 and cur > prev * (1.0 + P["join_jump"]):
            if inside_share is not None and inside_share(i) >= 0.5:
                continue
            return i
    return None


def trace_down(idxs_ds, start, max_cells):
    """Linear indices downstream from ``start`` (included) along ``idxs_ds`` (pyflwdir's downstream cell of each cell),
    to a pit or ``max_cells`` steps. (pyflwdir 0.5.12's ``path`` passes the grid's transform to compiled code, which
    numba cannot type: every stage A run failed on Windows, 3 Dec.)"""
    out = [int(start)]
    for _ in range(max_cells):
        nxt = int(idxs_ds[out[-1]])
        if nxt == out[-1] or nxt < 0 or nxt >= len(idxs_ds):
            break
        out.append(nxt)
    return np.asarray(out, int)


def sea_route(path, z0, corridor, near_sea, z_target, res, max_m):
    """The way to the sea along the mapped waterways, for a path the routing left short of it (step 3c): the cheapest
    route through ``corridor`` (cells along OSM rivers, canals and streams) from the first cell of ``path`` in it to a
    cell of ``near_sea``, each step costing its length x (1 + the height of ``z0`` above ``z_target``), so the route keeps
    to the (burned) bed. Returns (index on ``path`` where the route leaves it, the route's cells, from that cell to
    the sea; length in m), or None when no route of at most ``max_m`` exists."""
    from skimage.graph import MCP_Geometric
    ok = corridor & np.isfinite(z0)
    ends = np.flatnonzero((ok & near_sea).ravel())
    if not len(ends) or not ok.ravel()[np.asarray(path, int)].any():
        return None
    cost = np.where(ok, 1.0 + np.clip(np.nan_to_num(z0, nan=0.0) - z_target, 0.0, None), -1.0)
    mcp = MCP_Geometric(cost)
    shape = z0.shape
    cum, _ = mcp.find_costs([divmod(int(e), shape[1]) for e in ends])
    for i, cell in enumerate(np.asarray(path, int)):
        r, c = divmod(int(cell), shape[1])
        if not ok[r, c] or not np.isfinite(cum[r, c]):
            continue
        tr = mcp.traceback((r, c))                     # from the sea to (r, c)
        rr = np.array([p[0] for p in tr[::-1]])
        cc = np.array([p[1] for p in tr[::-1]])
        length = float(np.hypot(np.diff(rr), np.diff(cc)).sum()) * res
        if length > max_m:
            return None
        return i, rr * shape[1] + cc, length
    return None


def reroute(z, nodata, T, pits):
    """The window's routing with the cells ``pits`` outlets as well as its edges (each lowered below the whole DEM, so
    the low ground around it drains there first): after a route to the sea (step 3c)."""
    import pyflwdir
    from . import routed_network as RN
    zz = z.copy()
    low = float(zz[zz != nodata].min()) - 10.0
    zz.ravel()[np.asarray(pits, np.int64)] = low
    idx = np.r_[np.flatnonzero(RN.edge_cells(zz).ravel()), np.asarray(pits, np.int64)]
    d8 = pyflwdir.dem.fill_depressions(zz, nodata=nodata, idxs_pit=np.unique(idx))[1]
    return pyflwdir.from_array(d8, ftype="d8", check_ftype=False, transform=T, latlon=False)


def snap_exit(xy, T, valid, upa, inside, P):
    """The exit cell (row, col) for the point ``xy``: the cell with the largest upstream area (``upa``, on the routing)
    within ``exit_snap_m``, among those inside MfE's polygon (``inside``) if any are, else among all valid cells; a
    pour point snapped to the flow, so the path and the catchment start on the river. The lowest cell near the OSM
    exit missed the Ōtaki's routed channel 20 m away and drained 0.005 km² (11 Dec). None when no cell is valid."""
    r0, c0 = _cell(T, valid.shape, *xy)
    k = max(1, int(np.ceil(P["exit_snap_m"] / abs(T.a))))
    rr, cc = np.mgrid[max(r0 - k, 0):min(r0 + k + 1, valid.shape[0]), max(c0 - k, 0):min(c0 + k + 1, valid.shape[1])]
    x, y = T.c + (cc + 0.5) * T.a, T.f + (rr + 0.5) * T.e
    ok = valid[rr, cc] & (np.hypot(x - xy[0], y - xy[1]) <= P["exit_snap_m"])
    if not ok.any():
        return None
    if (ok & inside[rr, cc]).any():
        ok &= inside[rr, cc]
    a = np.where(ok, upa[rr, cc], -np.inf)
    j = np.unravel_index(int(np.argmax(a)), a.shape)
    return int(rr[j]), int(cc[j])


def other_mouths(flw, upa, valid, cm, o, links, T, shape, res, P, rec=None, zpit=None, z_ref=None):
    """The other exits of the catchment whose outlet is cell ``o`` (see the module docstring, step 3b), on the window's
    routing (``flw``, every edge an outlet): the cells of MfE's polygon (``cm``) whose flow leaves it not through
    ``o``'s basin, grouped by the polygon cell where it leaves; an exit draining at least ``mouth_min_km2`` and
    ``mouth_min_share`` of the polygon is taken when it reaches the sea (it ends at ``o``'s pit, beyond ``o``: Kaikokopu's
    two systems meet past the end of the main path, 12 Dec; or its own pit is no more than ``mouth_max_rise_m`` above
    the main exit's reference level ``z_ref``: ground draining inland off the window, 40 m up at the Avon, is not a
    mouth) and is joined to the main system: at the same pit, or by a channel (one connected system of ``links``, the
    mapped lines and the detected reaches at the evidence threshold, ends within ``link_tol_m``, running at least
    ``link_min_m`` in both basins, or through others so joined). Kaikokopu: 117 and 49 km2 systems, no OSM line between
    them, 29 detected reaches (5.5 km) across the divide. Returns [dict(exit=cell index, inside_km2, link_m, how)],
    largest first; ``rec["mouths"]``: the largest other exits, each with why it was or was not taken."""
    import pandas as pd
    import shapely
    from shapely import STRtree

    from .connectivity import _UF
    ds = np.asarray(flw.idxs_ds, np.int64)
    inpoly = (cm & valid).ravel()
    idx = np.flatnonzero(inpoly)
    down = ds[idx]
    exits = idx[(~inpoly[down]) | (down == idx)]
    main_b = np.asarray(flw.basins(idxs=np.array([o]))).ravel() > 0
    exits = exits[~main_b[exits]]
    if not len(exits):
        if rec is not None:
            rec["mouths_considered"] = 0
        return []
    lab = np.asarray(flw.basins(idxs=np.r_[o, exits].astype(np.int64))).ravel()      # 1: the main outlet's
    n = len(exits) + 2
    cell = res * res
    inside = np.bincount(lab[inpoly], minlength=n) * cell
    amin = max(P["mouth_min_km2"] * 1e6, P["mouth_min_share"] * float(inpoly.sum()) * cell)
    pitlab = np.asarray(flw.basins()).ravel()
    pits = np.asarray(flw.idxs_pit, np.int64)
    pit_cell = {int(pitlab[p]): int(p) for p in pits}
    main_pit = int(pitlab[o])
    zmax = (z_ref + P["mouth_max_rise_m"]) if z_ref is not None else np.inf
    order = [k for k in np.argsort(-inside) if k >= 2 and inside[k] >= amin]
    seen, cand, how = [], [], {}
    for k in order:
        e = int(exits[k - 2])
        pl = int(pitlab[e])
        zp = float(zpit.ravel()[pit_cell[pl]]) if (zpit is not None and pl in pit_cell) else np.nan
        same = pl == main_pit
        why = "" if same or not (zp > zmax) else "not at the sea"
        x_, y_ = _xy(T, *divmod(e, shape[1]))
        seen.append(dict(x=x_, y=y_, inside_km2=round(float(inside[k]) / 1e6, 3), pit_z=round(zp, 2),
                         same_mouth=bool(same), reason=why or "candidate"))
        if not why:
            cand.append(k)
            if same:
                how[k] = "the same mouth"
    seen = seen[:8]
    if rec is not None:
        rec["mouths_considered"] = len(cand)
        rec["mouths"] = seen
    if not cand:
        return []
    ub = _UF(n)
    link = {}
    geoms = np.asarray([g for g in (links if links is not None else []) if g is not None and not g.is_empty], object)
    if len(geoms):
        a, b = STRtree(geoms).query(geoms, predicate="dwithin", distance=P["link_tol_m"])
        uf = _UF(len(geoms))
        for i, j in zip(a, b):
            if i != j:
                uf.union(int(i), int(j))
        comp = np.array([uf.find(k) for k in range(len(geoms))])
        step = P["link_step_m"]
        pts, owner = [], []
        for k, g in enumerate(geoms):
            d = np.arange(step / 2, g.length, step)
            if len(d):
                pts.append(shapely.get_coordinates(shapely.line_interpolate_point(g, d)))
                owner.append(np.full(len(d), k))
        if pts:
            xy, owner = np.vstack(pts), np.concatenate(owner)
            r = ((T.f - xy[:, 1]) // abs(T.e)).astype(int)
            c = ((xy[:, 0] - T.c) // T.a).astype(int)
            ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
            lb = np.zeros(len(xy), int)
            lb[ok] = lab[r[ok] * shape[1] + c[ok]]
            t = pd.DataFrame(dict(comp=comp[owner], lab=lb))
            t = t[t.lab > 0].groupby(["comp", "lab"]).size().mul(step).rename("m").reset_index()
            t = t[t.m >= P["link_min_m"]]
            for _, g in t.groupby("comp"):
                ls = g.lab.to_numpy()
                for k in ls[1:]:
                    ub.union(int(ls[0]), int(k))
                if len(g) > 1:
                    for k, m in zip(g.lab, g.m):
                        link[int(k)] = max(link.get(int(k), 0.0), float(m))
    out = []
    for j, k in enumerate(cand):
        joined = k in how or ub.find(k) == ub.find(1)
        if joined and k not in how:
            how[k] = "a channel"
        for s in seen:
            if (s["x"], s["y"]) == _xy(T, *divmod(int(exits[k - 2]), shape[1])):
                s["reason"] = f"joined ({how[k]})" if joined else "not joined by a channel"
        if joined:
            out.append(dict(exit=int(exits[k - 2]), inside_km2=round(float(inside[k]) / 1e6, 3),
                            link_m=link.get(int(k), 0.0), how=how[k]))
    return sorted(out, key=lambda m: -m["inside_km2"])


def refine(catchment, W, sea, tiles, cores, bundles, E, ev_burn, cross, roads, P, log=print, links=None):
    import pyflwdir
    from rasterio.features import rasterize, shapes
    from scipy import ndimage as ndi
    from shapely.geometry import LineString, shape as to_shape
    from shapely.ops import unary_union

    from . import routed_network as RN
    P = dict(DEFAULTS, **P)
    res = P["res_m"]
    rec = dict(area_mfe_km2=round(catchment.area / 1e6, 4))
    # 1. the window
    window = catchment.buffer(max(P["window_m"], P["extend_max_m"] + 200.0))
    T, shape = RN.grid_for(window, res)
    z = RN.coarse_dem(tiles, cores, bundles, E, ev_burn, cross, T, shape, P, roads=roads)
    win = rasterize([(window, 1)], out_shape=shape, transform=T, fill=0) > 0
    z[~win] = RN.NODATA
    if not (z != RN.NODATA).any():
        return None, None, dict(rec, reason="no DEM in the window"), None
    z, nh, nc = fill_holes(z, RN.NODATA)
    rec.update(holes_filled=nh, hole_cells_filled=nc)
    z0 = z.copy()
    z = RN.breach(z, P)
    valid = z != RN.NODATA
    cm = rasterize([(catchment, 1)], out_shape=shape, transform=T, fill=0) > 0
    # 2. the exit
    zc = np.where(cm, z, RN.NODATA).astype(np.float32)
    oxy, orec = RN.osm_outlet(catchment, W, sea, zc, T, P)
    if oxy is None:
        sea_mask = rasterize([(g, 1) for g in sea], out_shape=shape, transform=T, fill=0, all_touched=True) > 0 \
            if sea else np.zeros(shape, bool)
        idx, _ = RN.choose_outlet(zc, T, sea_mask, P)
        oxy = _xy(T, idx // shape[1], idx % shape[1])
        rec["exit_method"] = "routing"
    else:
        rec["exit_method"] = "osm"
        rec["waterway"] = orec.get("waterway")
    flw = pyflwdir.from_dem(z, nodata=RN.NODATA, transform=T, latlon=False, outlets="edge")
    upa = flw.upstream_area("m2").ravel()
    rc = snap_exit(oxy, T, valid, upa.reshape(shape), cm, P)
    if rc is None:
        return None, None, dict(rec, reason="no DEM at the exit"), None
    r0, c0 = rc
    rec["exit_x"], rec["exit_y"] = _xy(T, r0, c0)
    rec["exit_snapped_m"] = round(float(np.hypot(rec["exit_x"] - oxy[0], rec["exit_y"] - oxy[1])), 1)
    # 3. the reference level and the path downstream
    edge = cm & ndi.binary_dilation(~cm, structure=np.ones((3, 3), bool))
    er, ec = np.nonzero(edge & valid)
    ex, ey = T.c + (ec + 0.5) * res, T.f - (er + 0.5) * res
    vr, vc = np.nonzero(valid)
    vx, vy = T.c + (vc + 0.5) * res, T.f - (vr + 0.5) * res
    fk = max(1, int(round(P["flank_m"] / res)))
    zv = np.where(valid, z0, np.nan)
    with np.errstate(invalid="ignore"):
        rng = ndi.maximum_filter(np.nan_to_num(zv, nan=-1e9), 3) - ndi.minimum_filter(np.nan_to_num(zv, nan=1e9), 3)

    def ref_level(x, y):
        """(level, source) at an exit: MfE's boundary near it, else the LiDAR around it; (None, None) if neither."""
        near = np.hypot(ex - x, ey - y) <= P["ref_radius_m"]
        if near.any():
            return float(np.median(z[er[near], ec[near]])), "boundary"
        around = np.hypot(vx - x, vy - y) <= P["ref_radius_m"]   # the boundary over water (the Avon estuary, 11 Dec)
        if around.any():
            return float(np.median(z0[vr[around], vc[around]])), "around the exit"
        return None, None

    def extend(r0, c0, z_ref):
        """(path, reason it stops, km2 of the channel that joins or None) from the exit cell (see the docstring)."""
        target = z_ref - P["extend_drop_m"]
        path = trace_down(flw.idxs_ds, r0 * shape[1] + c0, int(np.ceil(P["extend_max_m"] / res)) + 1)
        # open water: flat (within flat_m over 3 x 3 cells, on the LiDAR's own surface before breaching) and below the
        # reference level, or beside such cells (the path stops on reaching it, not after running along its shore)
        with np.errstate(invalid="ignore"):
            water = valid & (rng <= P["flat_m"]) & (z0 < z_ref)
        water = ndi.binary_dilation(water, structure=np.ones((3, 3), bool)) & valid
        stop, why = len(path) - 1, "distance or the DEM's edge"
        dist = 0.0
        for i, idx in enumerate(path):
            r, c = divmod(int(idx), shape[1])
            if i:
                pr, pc = divmod(int(path[i - 1]), shape[1])
                dist += res * np.hypot(r - pr, c - pc)
                if dist > P["extend_max_m"]:
                    stop, why = i - 1, "distance"
                    break
            if cm[r, c]:
                continue                              # still inside MfE's polygon
            w = z[max(r - fk, 0):r + fk + 1, max(c - fk, 0):c + fk + 1]
            w = w[w != RN.NODATA]
            if w.size and float(np.median(w)) <= target:
                stop, why = i, "below the target level"
                break
            if water[r, c]:
                stop, why = i, "open water (a flat surface below the reference level)"
                break
        outside = np.array([not cm.ravel()[int(i)] for i in path])

        def inside_share(i):                          # the share of the joining ground inside MfE's polygon
            add = (flw.basins(idxs=np.array([path[i]])) > 0) & ~(flw.basins(idxs=np.array([path[i - 1]])) > 0)
            return float((add & cm).sum()) / max(int(add.sum()), 1)
        j = confluence_stop(path[:stop + 1], upa, outside[:stop + 1], P, inside_share)
        joined = None
        if j is not None:
            joined = round(float(upa[path[j]] - upa[path[j - 1]]) / 1e6, 3)
            stop, why = j - 1, f"another channel joins (+{joined} km2)"
        return path[:stop + 1], why, joined

    z_ref, rsrc = ref_level(rec["exit_x"], rec["exit_y"])
    if z_ref is None:
        return None, None, dict(rec, reason="no DEM near the exit"), None
    rec.update(ref_source=rsrc, z_ref=round(z_ref, 2), z_target=round(z_ref - P["extend_drop_m"], 2))
    path, why, joined = extend(r0, c0, z_ref)
    if joined is not None:
        rec["joined_km2"] = joined
    pts = [_xy(T, *divmod(int(i), shape[1])) for i in path]
    line = LineString(pts) if len(pts) >= 2 else None
    o = int(path[-1])
    oxy2 = _xy(T, *divmod(o, shape[1]))
    rec.update(extend_m=round(float(line.length) if line is not None else 0.0, 1), extend_stop=why,
               outlet_x=oxy2[0], outlet_y=oxy2[1])
    # 3c. a path the routing left short of the sea (it ran its whole distance: drains burned below sea level in a
    # drained lowland, where the window's routing goes any way: Kaikokopu, 12 Dec, 1.3 km inland) goes on along the
    # mapped waterways to the sea, and the window is routed again with its end as an outlet
    if P["sea_route"] and why == "distance" and sea:
        sea_m = rasterize([(g, 1) for g in sea], out_shape=shape, transform=T, fill=0, all_touched=True) > 0
        coast_m = P.get("coast_m", RN.DEFAULTS["coast_m"])
        near_sea = ndi.binary_dilation(sea_m, iterations=max(1, int(np.ceil(coast_m / res)))) & valid
        dsea = ndi.distance_transform_edt(~sea_m) * res          # how near the path comes to the sea
        hit = np.flatnonzero(dsea.ravel()[np.asarray(path, int)] <= P["sea_route_min_m"])
        ranks = list(P.get("waterway_rank", RN.DEFAULTS["waterway_rank"]))
        ww = [g.buffer(P["sea_route_corridor_m"]) for g in W[W.waterway.isin(ranks)].geometry
              if g is not None and not g.is_empty] if (W is not None and len(W) and "waterway" in W) else []
        corridor = (rasterize([(g, 1) for g in ww], out_shape=shape, transform=T, fill=0, all_touched=True) > 0) \
            & valid if ww else np.zeros(shape, bool)
        sr = None if len(hit) else sea_route(path, np.where(valid, z0, np.nan), corridor, near_sea,
                                             z_ref - P["extend_drop_m"], res, P["sea_route_max_m"])
        if sr is not None:                            # (a path that comes near the sea is left as it is)
            i, route_, sr_m = sr
            path = np.r_[path[:i], route_]
            flw = reroute(z, RN.NODATA, T, [int(path[-1])])
            upa = flw.upstream_area("m2").ravel()
            why = f"{why}; then along the mapped waterways to the sea ({sr_m:.0f} m)"
            rec["sea_route_m"] = round(sr_m, 1)
            o = int(path[-1])
            line = LineString([_xy(T, *divmod(int(k), shape[1])) for k in path]) if len(path) >= 2 else None
            oxy2 = _xy(T, *divmod(o, shape[1]))
            rec.update(extend_m=round(float(line.length) if line is not None else 0.0, 1), extend_stop=why,
                       outlet_x=oxy2[0], outlet_y=oxy2[1])
        else:
            rec["sea_route"] = "the path comes near the sea" if len(hit) else "no mapped waterway from the path to the sea"
    # 3b. other mouths (Matt, 12 Dec: NZ rivers often end in several mouths): ground of MfE's polygon draining to
    # another mouth, joined to the main system by a channel, is the same catchment with another outlet
    extra = []
    if P["multi_outlet"]:
        mouths = other_mouths(flw, upa, valid, cm, o, links, T, shape, res, P, rec, zpit=z0, z_ref=z_ref)
        # an exit reaching the sea at the main mouth is no outlet of its own: the main outlet moves down to where its
        # flow joins the main path (Kaikokopu, 12 Dec: a second outlet at the end of its 1 km path sat 1.3 km inland)
        big_ = shape[0] * shape[1]
        main_tr = trace_down(flw.idxs_ds, o, big_)
        pos = {int(cc): i for i, cc in enumerate(main_tr)}
        conf = 0
        for m in mouths:
            if m["how"] == "the same mouth":
                j = next((pos[int(cc)] for cc in trace_down(flw.idxs_ds, m["exit"], big_) if int(cc) in pos), None)
                conf = max(conf, j or 0)
        if conf > 0:
            path = np.r_[path, main_tr[1:conf + 1]]
            p2, why3, _ = extend(*divmod(int(path[-1]), shape[1]), z_ref)     # and on from there, as from an exit
            path = np.r_[path, p2[1:]]
            line = LineString([_xy(T, *divmod(int(i), shape[1])) for i in path])
            o = int(path[-1])
            oxy2 = _xy(T, *divmod(o, shape[1]))
            rec.update(extend_m=round(float(line.length), 1), outlet_x=oxy2[0], outlet_y=oxy2[1],
                       extend_stop=f"{why}; to where the other system joins (the same mouth), then {why3}",
                       same_mouth_km2=round(sum(m["inside_km2"] for m in mouths if m["how"] == "the same mouth"), 3))
        mouths = [m for m in mouths if m["how"] != "the same mouth"]
    else:
        mouths = []
    outs = [o]
    if mouths:
        for m in mouths:
            ex_c = m["exit"]
            zr, rs = ref_level(*_xy(T, *divmod(ex_c, shape[1])))
            if zr is None:
                continue
            pth, why2, _ = extend(*divmod(ex_c, shape[1]), zr)
            o2 = int(pth[-1])
            xy2 = _xy(T, *divmod(o2, shape[1]))
            ln = LineString([_xy(T, *divmod(int(i), shape[1])) for i in pth]) if len(pth) >= 2 else None
            outs.append(o2)
            extra.append(dict(x=xy2[0], y=xy2[1], area_inside_km2=m["inside_km2"], link_m=m["link_m"],
                              extend_m=round(float(ln.length) if ln is not None else 0.0, 1), extend_stop=why2,
                              z_ref=round(zr, 2), ref_source=rs, _line=ln))
    if extra:
        rec["other_outlets"] = [{k: v for k, v in e.items() if k != "_line"} for e in extra]
        rec["_extra"] = [((e["x"], e["y"]), e["_line"]) for e in extra]
        log(f"catchment: {len(extra)} other mouth(s) joined to the main system: "
            + "; ".join(f"{e['x']:.0f}, {e['y']:.0f} ({e['area_inside_km2']} km2 of MfE's, linked by {e['link_m']:.0f} m)"
                        for e in extra))
    # 4. the catchment from the LiDAR: every cell of the window whose flow reaches the new outlet(s)
    basin = flw.basins(idxs=np.array(outs)) > 0
    if not basin.any():
        return None, None, dict(rec, reason="no cells drain to the outlet"), line
    rim = win & ndi.binary_dilation(~win, structure=np.ones((3, 3), bool))
    rec["window_edge_km"] = round(float((basin & rim).sum()) * res / 1000, 3)
    polys = [to_shape(g) for g, v in shapes(basin.astype(np.uint8), mask=basin, transform=T) if v == 1]
    if not polys:
        return None, None, dict(rec, reason="no cells drain to the outlet"), line
    poly = unary_union(polys).buffer(0)
    a_new, a_mfe = poly.area, catchment.area
    iou = poly.intersection(catchment).area / max(poly.union(catchment).area, 1.0)
    change = (a_new - a_mfe) / max(a_mfe, 1.0)
    rec.update(area_km2=round(a_new / 1e6, 4), change=round(change, 4), iou=round(iou, 4),
               gained_km2=round(poly.difference(catchment).area / 1e6, 4),
               lost_km2=round(catchment.difference(poly).area / 1e6, 4))
    rec["_polygon"] = poly                        # the candidate, kept or not, for checking (not in the summary)
    if a_mfe < P["refine_min_km2"] * 1e6:
        return None, None, dict(rec, reason=f"under {P['refine_min_km2']} km2: MfE's polygon kept"), line
    if abs(change) > P["refine_max_change"] or iou < P["refine_min_iou"]:
        return None, None, dict(rec, reason=f"too different from MfE's polygon (area {a_mfe / 1e6:.2f} -> "
                                            f"{a_new / 1e6:.2f} km2, IoU {iou:.2f}): kept MfE's"), line
    log(f"catchment from the LiDAR: {a_mfe / 1e6:.2f} -> {a_new / 1e6:.2f} km2 (IoU {iou:.3f}); outlet moved "
        f"{rec['extend_m']:.0f} m downstream ({why})")
    return poly, oxy2, dict(rec, reason=""), line
