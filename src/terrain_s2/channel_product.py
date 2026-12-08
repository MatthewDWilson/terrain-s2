"""The channel product (design §6.3; Stage 2 next step 1, 8 Dec 2026): stage A's lines smoothed at output and
attributed from cross-sections of the 1 m DEM.

**Smoothing** (``smooth_lines``). Stage A draws its lines as least-cost paths through 1 m cells, so they are blocky.
Each line is resampled every metre and smoothed by a moving average along it (``smooth_window_m``,
``smooth_passes`` passes), between fixed points that never move: its ends, and every point where another line's end
touches it (within ``smooth_node_m``; a join or a tributary meeting it part-way), so shared nodes stay shared and the
topology does not change. A smoothed point must stay in the channel: it may move up to ``smooth_free_m`` freely, up
to ``smooth_max_shift_m`` if the 1 m DEM there is no more than ``smooth_rise_m`` above the raw line's bed at that
point, and otherwise it is pulled back towards the raw point (half, a quarter, then none of the move). The result is
simplified (Douglas-Peucker, ``smooth_simplify_m``) piece by piece, so fixed points are kept. The raw lines are kept
(layers ``channels_raw``, ``mapped_raw``).

**Attributes** (``attributes``), from cross-sections every ``attr_step_m`` (5 m, design §6.3), ``attr_half_m`` either
side (or 0.75 x the reach's width + 10 m, up to ``attr_half_max_m``; widened once where the profile is flat to its
ends or finds no bank):

- ``bed_elevation``: median of the section minima within ``attr_bed_m`` of the line; ``bed_start``, ``bed_end``: a
  straight-line fit of those minima along the line, at its two ends (in the line's drawn direction).
- ``bank_height_m``: median, over the sections with a bank, of the lower bank top (the overtopping level) above that
  section's bed; ``bank_elevation`` = ``bed_elevation`` + ``bank_height_m`` (so never below the bed). On each side
  the bank top is where the profile, having risen ``bank_rise_m`` above the bed, stops rising by ``bank_rise_m`` over
  the next ``bank_run_m``; a side that never rises, or is still rising at the section's end (a valley side), has no
  bank.
- ``hydroflattened``: LINZ flattens rivers 30 m wide and more; a section is flat where the surface round the bed stays
  within ``hf_flat_m`` of it over at least ``hf_min_width_m``; the reach is hydro-flattened when it has at least
  ``hf_min_sections`` valid sections (single sections on flat ground called 1-3 m reaches flat at SH12 and Ashley)
  and at least ``hf_share`` of them are. Then ``bed_elevation`` is the water surface at capture, not the bed, and the
  width becomes the flat surface's where that is wider (``flat_widths``: the width rules read a flat profile as no
  channel and gave 0 m on 4383's estuary reaches).
- ``bed_estimate_method``: ``cross-section minimum``, ``water surface (hydro-flattened)`` or ``none``.
- ``confidence`` (0-1, provisional): of the bed and bank estimates: the share of valid sections x the agreement of the
  section minima with their fitted line (1 - their median absolute departure / the bank height, at least 0.2 m; 0.5
  where no bank is found); at most ``hf_confidence`` on hydro-flattened reaches.
- ``xs_n``, ``xs_valid``, ``flat_width_m``: the number of sections, the share valid (DEM everywhere along them), the
  median flat width of the flat ones.

``DemSampler`` reads each tile's 1 m DEM once per call (points by the tile core that holds them).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULTS = dict(smooth=True, smooth_window_m=7.0, smooth_passes=2, smooth_free_m=0.5, smooth_max_shift_m=1.0,
                smooth_rise_m=0.25, smooth_simplify_m=0.1, smooth_node_m=0.5,
                attr_step_m=5.0, attr_half_m=15.0, attr_half_max_m=150.0, attr_bed_m=2.0, bank_rise_m=0.05,
                bank_run_m=3.0, hf_flat_m=0.02, hf_min_width_m=20.0, hf_share=0.5, hf_min_sections=3,
                hf_confidence=0.25,
                xs_layer=False)
METHODS = ("cross-section minimum", "water surface (hydro-flattened)", "none")


class DemSampler:
    """DEM heights at many points from the tiles' 1 m DEMs (``<bundles>/<tile>/dem.tif``), each point from the tile
    whose core holds it; NaN outside every core or on nodata. Each call reads each tile it needs once."""

    def __init__(self, tiles, cores, bundles):
        self.tiles = [t for t in tiles if (Path(bundles) / t / "dem.tif").exists()]
        self.cores = cores
        self.bundles = Path(bundles)

    def __call__(self, xy):
        import rasterio
        xy = np.asarray(xy, float).reshape(-1, 2)
        z = np.full(len(xy), np.nan)
        if not len(xy):
            return z
        order = np.argsort(xy[:, 0], kind="stable")
        xs = xy[order, 0]
        done = np.zeros(len(xy), bool)
        for t in self.tiles:
            x0, y0, x1, y1 = self.cores[t].bounds
            a, b = np.searchsorted(xs, [x0, x1 + 1e-9])
            if a == b:
                continue
            idx = order[a:b]
            idx = idx[(xy[idx, 1] >= y0) & (xy[idx, 1] <= y1) & ~done[idx]]
            if not len(idx):
                continue
            with rasterio.open(self.bundles / t / "dem.tif") as s:
                zz = s.read(1)
                T = s.transform
                nod = s.nodata
            r = np.floor((T.f - xy[idx, 1]) / abs(T.e)).astype(np.int64)
            c = np.floor((xy[idx, 0] - T.c) / T.a).astype(np.int64)
            ok = (r >= 0) & (r < zz.shape[0]) & (c >= 0) & (c < zz.shape[1])
            v = np.full(len(idx), np.nan)
            v[ok] = zz[r[ok], c[ok]]
            if nod is not None:
                v[v == nod] = np.nan
            z[idx] = v
            done[idx] = True
            del zz
        return z


def _lines(geoms):
    from shapely.geometry import LineString
    return [g if isinstance(g, LineString) and not g.is_empty and g.length > 0 else None for g in geoms]


def fixed_points(geoms, tol):
    """Per line, the distances along it that must not move: its ends, and where another line's end lies within
    ``tol`` of it (a join or a tributary that meets it part-way)."""
    from shapely import STRtree, points
    lines = _lines(geoms)
    out = [np.array([0.0, g.length]) if g is not None else np.zeros(0) for g in lines]
    ok = [i for i, g in enumerate(lines) if g is not None]
    if len(ok) < 2:
        return out
    ends = np.array([[lines[i].coords[0][:2], lines[i].coords[-1][:2]] for i in ok]).reshape(-1, 2)
    owner = np.repeat(np.array(ok), 2)
    tree = STRtree([lines[i] for i in ok])
    pts = points(ends)
    pi, li = tree.query(pts, predicate="dwithin", distance=tol)
    extra = {}
    for p, k in zip(pi, li):
        j = ok[int(k)]
        if owner[p] == j:
            continue
        d = lines[j].project(pts[p])
        if tol < d < lines[j].length - tol:
            extra.setdefault(j, []).append(d)
    for j, ds in extra.items():
        out[j] = np.unique(np.round(np.r_[out[j], ds], 3))
    return out


def _moving_average(xy, h, passes):
    """Moving average over 2h + 1 points, the window shrinking symmetrically towards the ends (which do not move)."""
    n = len(xy)
    if n < 3 or h < 1:
        return xy.copy()
    i = np.arange(n)
    k = np.minimum(np.minimum(i, n - 1 - i), h)
    out = xy.copy()
    for _ in range(max(int(passes), 1)):
        c = np.vstack([np.zeros((1, 2)), np.cumsum(out, axis=0)])
        out = (c[i + k + 1] - c[i - k]) / (2 * k + 1)[:, None]
    return out


def smooth_lines(geoms, sample, P):
    """(smoothed lines, report): see the module docstring. ``sample(xy) -> z`` gives the 1 m DEM's heights (NaN where
    unknown: a point there moves at most ``smooth_free_m``)."""
    import shapely
    from shapely.geometry import LineString
    P = dict(DEFAULTS, **P)
    lines = _lines(geoms)
    fixed = fixed_points(lines, P["smooth_node_m"])
    h = max(int(round(P["smooth_window_m"] / 2.0)), 0)
    pieces = []                                          # (line, raw points, smoothed points)
    for i, g in enumerate(lines):
        if g is None or g.length < 2.0:
            continue
        f = fixed[i]
        for a, b in zip(f[:-1], f[1:]):
            n = max(int(np.ceil((b - a) / 1.0)), 1)
            d = np.linspace(a, b, n + 1)
            raw = shapely.get_coordinates(shapely.line_interpolate_point(g, d))
            pieces.append((i, raw, _moving_average(raw, h, P["smooth_passes"])))
    rep = dict(lines=int(sum(g is not None for g in lines)), points=0, limited_share=0.0, max_shift_m=0.0,
               length_change_pct=0.0, fixed_points=int(sum(max(len(f) - 2, 0) for f in fixed)))
    if not pieces:
        return list(geoms), rep
    raw = np.vstack([p[1] for p in pieces])
    sm = np.vstack([p[2] for p in pieces])
    shift = sm - raw
    ts = (1.0, 0.5, 0.25)
    z = sample(np.vstack([raw] + [raw + t * shift for t in ts]))
    m = len(raw)
    zr = z[:m]
    dist = np.hypot(shift[:, 0], shift[:, 1])
    take = np.zeros(m)                                   # the share of the move kept at each point
    open_ = np.ones(m, bool)
    for k, t in enumerate(ts):
        zs = z[(k + 1) * m:(k + 2) * m]
        dk = dist * t
        with np.errstate(invalid="ignore"):
            ok = (dk <= P["smooth_free_m"]) | ((dk <= P["smooth_max_shift_m"]) & (zs <= zr + P["smooth_rise_m"]))
        sel = open_ & ok
        take[sel] = t
        open_ &= ~ok
    out_xy = raw + take[:, None] * shift
    new = list(geoms)
    parts = {}
    o = 0
    for i, r, _ in pieces:
        seg = out_xy[o:o + len(r)]
        o += len(r)
        if len(seg) > 2 and P["smooth_simplify_m"] > 0:
            seg = np.asarray(LineString(seg).simplify(P["smooth_simplify_m"], preserve_topology=False).coords)[:, :2]
        parts.setdefault(i, []).append(seg)
    before = after = 0.0
    for i, segs in parts.items():
        xy = np.vstack([segs[0]] + [s[1:] for s in segs[1:]])
        g0 = lines[i]
        xy[0], xy[-1] = g0.coords[0][:2], g0.coords[-1][:2]          # the ends exactly as they were
        g1 = LineString(xy)
        before += g0.length
        after += g1.length
        new[i] = g1
    rep.update(points=int(m), limited_share=round(float((take < 1.0).mean()), 4),
               max_shift_m=round(float((take * dist).max()), 3),
               length_change_pct=round(100.0 * (after - before) / before, 3) if before else 0.0)
    return new, rep


def _bank_top(side, bed, rise, run):
    """Height of the bank top on one side of a profile (``side`` from the bed outwards): the first point, after the
    profile has risen ``rise`` above the bed, beyond which it rises less than ``rise`` over ``run`` points; NaN if it
    never rises."""
    n = len(side)
    up = np.flatnonzero(side >= bed + rise)
    if not len(up):
        return np.nan
    for j in range(int(up[0]), n - run):
        if side[j + 1:j + 1 + run].max() - side[j] < rise:
            return float(side[j])
    return np.nan                                        # still rising at the end of the section: no bank top in it


def _sections(g, step):
    """Centres (k, 2), unit normals (k, 2) and distances along ``g`` (k,) of its cross-sections every ``step``."""
    import shapely
    L = g.length
    t = np.arange(step / 2.0, L, step) if L > step else np.array([L / 2.0])
    a = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(t - 1.0, 0, L)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(t + 1.0, 0, L)))
    c = shapely.get_coordinates(shapely.line_interpolate_point(g, t))
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    n[n == 0] = 1.0
    nrm = np.c_[-d[:, 1] / n, d[:, 0] / n]
    return c, nrm, t


def _profile_stats(prof, P):
    """Per section (rows of ``prof``, the bed at the middle column): bed, lower bank top, flat width, flat to the
    ends, valid."""
    k, w = prof.shape
    mid = w // 2
    b = int(round(P["attr_bed_m"]))
    valid = np.isfinite(prof).all(axis=1)
    bed = np.full(k, np.nan)
    bank = np.full(k, np.nan)
    flat = np.zeros(k)
    to_ends = np.zeros(k, bool)
    run = max(int(round(P["bank_run_m"])), 1)
    for i in np.flatnonzero(valid):
        p = prof[i]
        lo = max(mid - b, 0)
        j = lo + int(np.argmin(p[lo:mid + b + 1]))
        zb = float(p[j])
        bed[i] = zb
        near = np.abs(p - zb) <= P["hf_flat_m"]
        l_ = j
        while l_ > 0 and near[l_ - 1]:
            l_ -= 1
        r_ = j
        while r_ < w - 1 and near[r_ + 1]:
            r_ += 1
        flat[i] = float(r_ - l_ + 1)
        to_ends[i] = l_ == 0 and r_ == w - 1
        left = _bank_top(p[:j + 1][::-1], zb, P["bank_rise_m"], run)
        right = _bank_top(p[j:], zb, P["bank_rise_m"], run)
        bank[i] = np.nanmin([left, right]) if np.isfinite([left, right]).any() else np.nan
    return bed, bank, flat, to_ends, valid


def attributes(geoms, widths, sample, P, sections_out=None):
    """Per line, the attributes of the module docstring (a dict of arrays). ``widths`` (NaN where unknown) set each
    line's section half-length. ``sections_out``: a list that receives one dict per section (for a layer)."""
    P = dict(DEFAULTS, **P)
    lines = _lines(geoms)
    n = len(lines)
    out = dict(bed_elevation=np.full(n, np.nan), bed_start=np.full(n, np.nan), bed_end=np.full(n, np.nan),
               bank_elevation=np.full(n, np.nan), bank_height_m=np.full(n, np.nan), hydroflattened=np.zeros(n, bool), flat_width_m=np.full(n, np.nan),
               bed_estimate_method=np.array(["none"] * n, object), confidence=np.zeros(n), xs_n=np.zeros(n, int),
               xs_valid=np.zeros(n))
    widths = np.asarray(widths, float) if widths is not None else np.full(n, np.nan)
    half = np.where(np.isfinite(widths), np.maximum(P["attr_half_m"], 0.75 * np.nan_to_num(widths) + 10.0),
                    P["attr_half_m"])
    half = np.minimum(np.round(half), P["attr_half_max_m"])
    todo = [i for i in range(n) if lines[i] is not None]
    res = {}
    for attempt in range(2):
        if not todo:
            break
        geo, offs, own = [], [], []
        for i in todo:
            c, nrm, t = _sections(lines[i], P["attr_step_m"])
            o = np.arange(-half[i], half[i] + 0.5, 1.0)
            geo.append((c, nrm, t, o))
            pts = c[:, None, :] + o[None, :, None] * nrm[:, None, :]
            offs.append(pts.reshape(-1, 2))
            own.append(i)
        z = sample(np.vstack(offs)) if offs else np.zeros(0)
        p0 = 0
        wider = []
        for i, (c, nrm, t, o) in zip(own, geo):
            cnt = len(c) * len(o)
            prof = z[p0:p0 + cnt].reshape(len(c), len(o))
            p0 += cnt
            st = _profile_stats(prof, P)
            res[i] = (c, nrm, t, o, st)
            bed, bank, flat, to_ends, valid = st
            if attempt == 0 and valid.any() and half[i] < P["attr_half_max_m"] and \
                    (to_ends[valid].mean() >= 0.5 or np.isnan(bank[valid]).mean() >= 0.5):
                wider.append(i)
        for i in wider:
            half[i] = min(half[i] * 3.0, P["attr_half_max_m"])
        todo = wider
    for i, (c, nrm, t, o, st) in res.items():
        bed, bank, flat, to_ends, valid = st
        L = lines[i].length
        out["xs_n"][i] = len(c)
        out["xs_valid"][i] = round(float(valid.mean()), 3) if len(valid) else 0.0
        if sections_out is not None:
            for k in range(len(c)):
                a_, b_ = c[k] - nrm[k] * o[-1], c[k] + nrm[k] * o[-1]
                sections_out.append(dict(line=i, t_m=round(float(t[k]), 1), half_m=float(o[-1]), valid=bool(valid[k]),
                                         bed=bed[k], bank=bank[k], flat_m=flat[k],
                                         x0=a_[0], y0=a_[1], x1=b_[0], y1=b_[1]))
        if not valid.any():
            continue
        bv, kv, tv, fv = bed[valid], bank[valid], t[valid], flat[valid]
        hf = len(fv) >= P["hf_min_sections"] and (fv >= P["hf_min_width_m"]).mean() >= P["hf_share"]
        out["hydroflattened"][i] = bool(hf)
        if (fv >= P["hf_min_width_m"]).any():
            out["flat_width_m"][i] = float(np.median(fv[fv >= P["hf_min_width_m"]]))
        out["bed_elevation"][i] = float(np.median(bv))
        if len(tv) >= 2 and np.ptp(tv) > 0:
            s_, c_ = np.polyfit(tv, bv, 1)
            fit = c_ + s_ * tv
        else:
            s_, c_ = 0.0, float(bv[0])
            fit = np.full(len(bv), c_)
        out["bed_start"][i], out["bed_end"][i] = float(c_), float(c_ + s_ * L)
        hk = (kv - bv)[np.isfinite(kv)]                 # bank heights above the bed, section by section
        height = float(np.median(hk)) if len(hk) else np.nan
        if len(hk):                                      # (medians of banks and beds taken over different sections
            out["bank_height_m"][i] = height             # put the bank below the bed on 157 of SH12's sloping reaches)
            out["bank_elevation"][i] = out["bed_elevation"][i] + height
        mad = float(np.median(np.abs(bv - fit)))
        agree = float(np.clip(1.0 - mad / max(height, 0.2), 0.0, 1.0)) if np.isfinite(height) else 0.5
        conf = float(valid.mean()) * agree
        if hf:
            conf = min(conf, P["hf_confidence"])
        out["confidence"][i] = round(conf, 3)
        out["bed_estimate_method"][i] = METHODS[1] if hf else METHODS[0]
    return out


def flat_widths(width, source, hydroflattened, flat_width):
    """(width, source) with the flat water surface's width on hydro-flattened reaches where the width found otherwise
    is narrower or missing (``width_source`` ``flat water surface``); the flat width is a lower bound where the surface
    runs to the sections' ends."""
    width = np.asarray(width, float).copy()
    source = np.asarray(source, object).copy()
    fw = np.asarray(flat_width, float)
    with np.errstate(invalid="ignore"):
        use = np.asarray(hydroflattened, bool) & np.isfinite(fw) & ~(width >= fw)
    width[use] = fw[use]
    source[use] = "flat water surface"
    return width, source
