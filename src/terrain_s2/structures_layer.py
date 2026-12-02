"""S2-7, the structures layer (Stage 2 design §6.2), from stage A's road crossings.

One row per place the network crosses a road:

- ``geometry``: the cutline across the barrier, upstream -> downstream: the candidate's own line, else rebuilt across the
  road (``routed_network.cutlines``; for a crossing without a candidate, across the road at the crossing, 15 m + the
  margin either side);
- ``class``: ``bridge`` (candidate tier "bridge"), ``recorded`` (a council or asset structure), ``culvert`` (a candidate),
  ``unknown`` (no candidate: ``needs_structure``);
- ``confidence``: the candidate's ``p_structure`` (a ranking, not a calibrated probability: see DESIGN_NOTES);
- ``invert_up``, ``invert_dn``: the lowest DEM within ``invert_m`` of each end, ``invert_dn <= invert_up`` enforced;
- ``crest_elevation``: the highest DEM along the cutline (the overtopping level); ``barrier_height`` = crest - the
  higher invert; ``barrier_length`` = the candidate's gap (``gap_m``), else the cutline's length;
- ``channel_width``, ``channel_class``, ``upstream_area``: from the network line it is on;
- ``opening_estimate``: null (to be set with the LISFLOOD-FP interface); ``on_stopbank``: null (stopbank layer to come;
  a culvert there is flagged, never burned);
- ``evidence``: JSON (tier, source, recorded, p_structure, distance to the candidate); ``source_version``: the code
  version and the model set; ``id``: a hash of the rounded location (S2-8: ids from location only).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

INVERT_M = 5.0


def _id(x, y):
    return hashlib.sha1(f"{round(x, 0):.0f},{round(y, 0):.0f}".encode()).hexdigest()[:16]


def structures(X, N, crossings, roads, dem_files, P, model_set=None):
    import geopandas as gpd
    from shapely.geometry import LineString

    from . import __version__ as V
    from .catchment_mode import _mosaic
    from .routed_network import cutlines
    if X is None or not len(X):
        return gpd.GeoDataFrame(geometry=[], crs=2193)
    rows = []
    for _, x in X.iterrows():
        p = x.geometry
        k = int(x.get("candidate", -1)) if x.get("candidate", -1) == x.get("candidate", -1) else -1
        cand = crossings.iloc[[k]] if (crossings is not None and k >= 0) else None
        if cand is not None:
            cut = cutlines(cand.assign(p_structure=1.0), roads, dict(P, carve_p=0.0))
        else:
            fake = gpd.GeoDataFrame(dict(p_structure=[1.0]), geometry=[p], crs=2193)
            cut = cutlines(fake, roads, dict(P, carve_p=0.0))
        g = cut[0][0] if cut else LineString([(p.x - 1, p.y), (p.x + 1, p.y)])
        b = g.bounds
        zz, T = _mosaic(dem_files, (np.floor(b[0] - 8), np.floor(b[1] - 8), np.ceil(b[2] + 8), np.ceil(b[3] + 8)))
        inv, crest = [np.nan, np.nan], np.nan
        if zz is not None:
            ys, xs = np.mgrid[0:zz.shape[0], 0:zz.shape[1]]
            cx, cy = T.c + (xs + 0.5) * T.a, T.f + (ys + 0.5) * T.e
            for e, (ex, ey) in enumerate((g.coords[0], g.coords[-1])):
                m = (np.hypot(cx - ex, cy - ey) <= INVERT_M) & np.isfinite(zz)
                inv[e] = float(np.min(zz[m])) if m.any() else np.nan
            prof = [zz[int((T.f - q.y) // abs(T.e)), int((q.x - T.c) // T.a)]
                    for q in (g.interpolate(t) for t in np.linspace(0, g.length, max(int(g.length), 2)))
                    if 0 <= int((T.f - q.y) // abs(T.e)) < zz.shape[0] and 0 <= int((q.x - T.c) // T.a) < zz.shape[1]]
            prof = np.asarray(prof, float)
            crest = float(np.nanmax(prof)) if np.isfinite(prof).any() else np.nan
        if np.isfinite(inv[0]) and np.isfinite(inv[1]) and inv[1] > inv[0]:     # upstream first
            g = LineString(g.coords[::-1])
            inv = inv[::-1]
        up, dn = inv
        if np.isfinite(up) and np.isfinite(dn):
            dn = min(dn, up)
        line = N.iloc[int(x.line)] if "line" in x and int(x.line) < len(N) else None
        tier = str(cand.tier.iloc[0]) if cand is not None and "tier" in cand else None
        cls = ("unknown" if cand is None else "bridge" if tier == "bridge" else
               "recorded" if tier == "recorded" else "culvert")
        gap = float(cand.gap_m.iloc[0]) if cand is not None and "gap_m" in cand and \
            np.isfinite(float(cand.gap_m.iloc[0] if cand.gap_m.iloc[0] is not None else np.nan)) else g.length
        hi = np.nanmax([up, inv[0], inv[1]]) if np.isfinite([up, inv[0], inv[1]]).any() else np.nan
        ev = dict(tier=tier, source=str(cand.source.iloc[0]) if cand is not None and "source" in cand else None,
                  p_structure=None if np.isnan(x.p_structure) else float(x.p_structure),
                  candidate_m=None if np.isnan(x.candidate_m) else float(x.candidate_m))
        rows.append(dict(geometry=g, id=_id(p.x, p.y), **{"class": cls},
                         confidence=None if np.isnan(x.p_structure) else float(x.p_structure),
                         invert_up=round(up, 3) if np.isfinite(up) else None,
                         invert_dn=round(dn, 3) if np.isfinite(dn) else None,
                         crest_elevation=round(crest, 3) if np.isfinite(crest) else None,
                         barrier_height=round(crest - hi, 3) if np.isfinite(crest) and np.isfinite(hi) else None,
                         barrier_length=round(gap, 1),
                         channel_width=None if line is None or "width_m" not in line or line.width_m != line.width_m
                         else round(float(line.width_m), 2),
                         channel_class=None if line is None else line.get("class_v2"),
                         upstream_area=None if line is None or "upa_m2" not in line or line.upa_m2 != line.upa_m2
                         else float(line.upa_m2),
                         opening_estimate=None, on_stopbank=None, needs_structure=bool(x.needs_structure),
                         evidence=json.dumps(ev), source_version=f"terrain-s2 {V}; model set {model_set or '-'}"))
    S = gpd.GeoDataFrame(rows, geometry="geometry", crs=2193)
    return S.drop_duplicates("id").reset_index(drop=True)
