"""Centrelines from the 1 m LiDAR (step 5, first part; Matt, 10 Dec 2026): stage A's lines follow the bed's lowest
path (the thalweg), which wanders from bank to bank and, on a braided river, follows one braid. Matt asked for the
centreline of open channels, and the centre of the braidplain on braided rivers (the braids move too much to be worth
mapping). Imagery (open water, the active braid) is the later part of step 5.

Each line of a class in ``cl_classes`` (flow paths keep their line) is cut by sections every ``cl_step_m``, and
each section's extent found on the 1 m DEM:

- **Braided** (lines of a class in ``braid_classes``, or with ``upa_m2`` at least ``braid_min_area_m2`` when set),
  on chains of those lines joined end to end (strokes: at a node, the two lines continuing each other most nearly
  straight are joined), longest first, from ``braid_min_chain_m`` long; a chain lying mostly (``braid_absorb_share``)
  inside a braidplain already found is a braid, not a river of its own. The thalweg wanders
  across the bed, so the sections are square to an axis, the chain smoothed over ``braid_axis_m`` (sections square
  to the thalweg ran along the Ashley where its line crossed the bed, 10 Dec), ``braid_half_m`` either side, every
  ``braid_step_m``, against the bed along the thalweg (its lowest points within ``cl_bed_m``, the 20th percentile over
  ``braid_bed_window_m``). From the axis, each side runs out over the active bed (no more than ``braid_active_m``
  above that bed), across bars and islands up to ``braid_gap_m`` wide, and stops at a barrier (a stopbank or
  terrace: more than ``braid_barrier_m`` above the bed); the extent is the outermost active bed either side. The
  threads are the low points within it at least ``braid_thread_m`` below the ground either side
  (``scipy.signal.find_peaks`` prominence, on the profile smoothed over 3 m). A section is braided where, within
  ``braid_window_m`` along the chain, at least ``braid_share`` of the valid sections are ``braid_min_width_m`` wide or
  more with ``braid_threads`` threads or more, where the bed falls at least ``braid_min_slope`` over that window (a
  braided river is a steep gravel bed: 0.002-0.009 on the Waimakariri, Ashley, Ōtaki and Waitaha; the lower Avon's
  flat floodplain with its ponds passed the width and thread tests with no fall at all, 11 Dec). The chain's new line runs through the centres of the braided sections
  (the thalweg elsewhere), smoothed over ``braid_smooth_m``, and is cut back into the chain's lines; a line goes to
  it where at least half of its sections are braided.
- **Braids absorbed:** the braids are not mapped (Matt, 10 Dec): any other line, of any class, with at least
  ``braid_absorb_share`` of its length inside a braidplain (its extent buffered by ``braid_absorb_buffer_m``) is
  dropped (``absorbed``; stage A writes them as the layer ``braids``); the lines that met it are joined to the
  nearest point of the braidplain centrelines. A braidplain centreline's loose end inside a braidplain is extended
  to the nearest other braidplain centreline within ``braid_join_m`` (one river whose mapped pieces did not meet:
  the Ashley's OSM pieces 12 and 18 m apart, 75 m once the braid between them was absorbed).
- **Braids kept as routes** (Matt, 13 Dec): a kept line that ends on an absorbed braid reaches the river through the
  braids, not by a straight step to the centreline (Waitaha's tributaries jumped up to 500 m across ground with no
  channel): the cheapest way over the absorbed braids to a braidplain centreline, the braids' length plus
  ``braid_route_jump_x`` x the straight step from where the route leaves them (``_braid_routes``). The braids on a
  route are kept (cut to the part it uses; ``braid_route``), the rest absorbed. This is the fallback: where the
  braidplain is mapped from the imagery (``braidplain``), the braids it holds are absorbed and **braid connections**
  are made instead (Matt, 13 Dec; ``_connections``): a line whose end reaches the plain is cut where it enters it and
  joined straight across it to the braidplain centreline, at the point that costs least for the distance, the turn
  from the line's own heading (a channel bends, it does not corner: ``bc_turn_m``) and the angle at which it meets the
  centreline (never upstream: ``bc_join_m``, ``bc_max_join_deg``); class ``braid connection``, a channel. It stays on
  the plain and turns at most ``bc_max_turn_deg`` where any point allows. A line flowing out of the plain from an
  absorbed braid keeps its course and is joined from upstream the same way. Only beside a braided centreline
  (``braidplain.braided_reach``); a line left on an absorbed braid more than ``cl_max_jump_m`` from the centreline
  stays there (``unjoined``) rather than jump.
- **Open channel** (every other line): sections ``cl_half_m`` either side (or the width + 10 m, up to
  ``cl_half_max_m``, widened x 3 once where fewer than ``cl_min_valid`` of them hold the channel), the bed the lowest
  point within ``cl_bed_m`` of the line, a bank top either side as in ``channel_product`` (the profile, having risen
  ``cl_bank_rise_m``, rises less than that over the next ``cl_bank_run_m``); the extent runs from the lower bank top
  to where the other side reaches the same height (the channel full to the lower bank). A section is valid where both
  banks are found within it and the extent is at least ``cl_min_width_m`` wide (below that the thalweg is the centre).
  A hydro-flattened river (flat water) has its flat surface between the banks, so its centre is the water's.

A line is moved only where at least ``cl_min_valid`` of its sections are valid; elsewhere along it the offset is
interpolated from the valid ones. The centres (absolute positions) are smoothed along the line by a moving average
over ``cl_smooth_m`` (``braid_smooth_m`` on braided lines); a moved line that loops on itself, or an open channel's
line that would be more than ``cl_max_stretch`` times as long as the thalweg (a zigzag: the 1 % of lines 1.4-1.5 times
as long at the first run), is left as it was.
**Connections are kept:** the ends meeting at a node move together (to the mean of the moved ends); a node on another
line part-way (a tributary meeting it) goes to the nearest point of that line as drawn now (moved or not); a line
that did not move is extended by a straight piece to its node's new position.

Outputs (``centrelines``): the lines; per line ``centreline`` (``braidplain centre``, ``channel centre`` or
``unchanged``), ``braided``, ``absorbed``, ``centre_shift_m`` (median distance moved), ``extent_width_m`` (median width of the
extent), ``braid_threads`` (median); the extents as polygons (for review); a report.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = dict(centreline=True, cl_classes=("river", "stream", "drain"), cl_step_m=2.0, cl_half_m=20.0,
                cl_half_max_m=150.0, cl_bed_m=2.0, cl_bank_rise_m=0.1, cl_bank_run_m=3.0, cl_min_width_m=3.0,
                cl_min_valid=0.5, cl_smooth_m=20.0, cl_max_stretch=1.15, cl_node_m=0.5,
                braid_classes=("river",), braid_min_area_m2=None, braid_step_m=10.0, braid_half_m=600.0,
                braid_active_m=1.0, braid_barrier_m=2.5, braid_gap_m=50.0, braid_min_width_m=50.0, braid_threads=2,
                braid_thread_m=0.3, braid_share=0.5, braid_bed_window_m=150.0, braid_smooth_m=100.0,
                braid_axis_m=300.0, braid_window_m=500.0, braid_passes=2, braid_min_chain_m=300.0,
                braid_absorb_share=0.9, braid_absorb_buffer_m=5.0, braid_join_m=150.0, braid_min_slope=0.001,
                braid_route_jump_x=3.0, bc_station_m=10.0, bc_heading_m=20.0, bc_free_deg=30.0,
                bc_turn_m=200.0, bc_join_m=200.0, bc_max_join_deg=90.0, bc_max_m=1500.0, bc_near_m=30.0,
                bc_max_turn_deg=90.0, bc_outside_m=10.0, bc_tries=400, cl_max_jump_m=100.0,
                bc_max_x=3.0, bc_max_min_m=150.0)
METHODS = ("braidplain centre", "channel centre", "unchanged")


def _stations(g, step, dir_m=1.0):
    """Distances along ``g`` (its ends included), the points there and unit normals (left of the drawn direction)."""
    import shapely
    L = g.length
    t = np.unique(np.r_[0.0, np.arange(step / 2.0, L, step), L]) if L > step else np.array([0.0, L])
    a = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(t - dir_m, 0, L)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(t + dir_m, 0, L)))
    c = shapely.get_coordinates(shapely.line_interpolate_point(g, t))
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    n[n == 0] = 1.0
    return t, c, np.c_[-d[:, 1] / n, d[:, 0] / n]


def _profiles(lines, step, halves, sample):
    """Per line: (t, centres, normals, offsets, profiles (k, w)) from one call of ``sample``."""
    geo, pts = [], []
    for g, h in zip(lines, halves):
        t, c, nrm = _stations(g, step)
        o = np.arange(-h, h + 0.5, 1.0)
        geo.append((t, c, nrm, o))
        pts.append((c[:, None, :] + o[None, :, None] * nrm[:, None, :]).reshape(-1, 2))
    z = sample(np.vstack(pts)) if pts else np.zeros(0)
    out, p0 = [], 0
    for t, c, nrm, o in geo:
        n = len(c) * len(o)
        out.append((t, c, nrm, o, z[p0:p0 + n].reshape(len(c), len(o))))
        p0 += n
    return out


def _bank_index(side, bed, rise, run):
    """Index of the bank top on one side (``side`` from the bed outwards), as ``channel_product._bank_top``; -1 if
    the profile never rises ``rise`` above the bed or is still rising at the section's end."""
    n = len(side)
    up = np.flatnonzero(side >= bed + rise)
    if not len(up):
        return -1
    for j in range(int(up[0]), n - run):
        if side[j + 1:j + 1 + run].max() - side[j] < rise:
            return j
    return -1


def channel_extent(p, P):
    """(left, right) indices of an open channel's extent on profile ``p`` (the line at the middle), or None: from the
    lower bank top to where the other side first reaches its height."""
    w = len(p)
    if not np.isfinite(p).all():
        return None
    mid = w // 2
    b = int(round(P["cl_bed_m"]))
    lo = max(mid - b, 0)
    j = lo + int(np.argmin(p[lo:mid + b + 1]))
    zb = p[j]
    run = max(int(round(P["cl_bank_run_m"])), 1)
    li = _bank_index(p[:j + 1][::-1], zb, P["cl_bank_rise_m"], run)
    ri = _bank_index(p[j:], zb, P["cl_bank_rise_m"], run)
    if li < 0 or ri < 0:
        return None
    zl, zr = p[j - li], p[j + ri]
    if zl <= zr:
        left = j - li
        right = j + int(np.flatnonzero(p[j:j + ri + 1] >= zl)[0])
    else:
        right = j + ri
        left = j - int(np.flatnonzero(p[:j + 1][::-1][:li + 1] >= zr)[0])
    if right - left < P["cl_min_width_m"]:
        return None
    return left, right


def braid_extent(p, zb, P):
    """(left, right, threads) of the active bed around the middle of profile ``p``, against bed height ``zb``."""
    from scipy.signal import find_peaks
    w = len(p)
    mid = w // 2
    rem = p - zb
    gap = int(round(P["braid_gap_m"]))

    def walk(d):
        last, k = mid, mid
        while 0 <= k + d < w:
            k += d
            r = rem[k]
            if not np.isfinite(r) or r > P["braid_barrier_m"]:
                break
            if r <= P["braid_active_m"]:
                last = k
            elif abs(k - last) > gap:
                break
        return last
    left, right = walk(-1), walk(1)
    seg = p[left:right + 1]
    threads = 0
    if right - left >= 3 and np.isfinite(seg).all():
        ps = np.convolve(np.r_[seg[0], seg, seg[-1]], np.ones(3) / 3.0, mode="valid")
        pk, _ = find_peaks(-ps, prominence=P["braid_thread_m"])
        threads = int((rem[left:right + 1][pk] <= P["braid_active_m"]).sum())
    return left, right, threads


def _moving_average(xy, h, passes=2):
    from .channel_product import _moving_average as ma
    return ma(xy, h, passes)


def _centre_line(t, c, nrm, off, valid, h):
    """The moved line: offsets interpolated where not valid, centres smoothed (window 2h + 1 stations)."""
    from shapely.geometry import LineString
    tv = t[valid]
    o = np.interp(t, tv, off[valid]) if len(tv) > 1 else np.full(len(t), off[valid][0])
    xy = _moving_average(c + o[:, None] * nrm, h)
    g = LineString(xy).simplify(0.1, preserve_topology=False)
    return g, np.hypot(*(xy - c).T)


def _chains(lines, ids, tol, dir_m=20.0, max_turn_deg=60.0):
    """The lines ``ids`` joined end to end into strokes: where two meet they are joined; where more meet, the two
    that continue each other most nearly straight (turning by at most ``max_turn_deg``, the straightest pair first),
    the others ending there. Lists of (line, reversed) in order, longest first."""
    import shapely
    from scipy.spatial import cKDTree
    from .connectivity import _UF
    ids = [int(i) for i in ids]
    if not ids:
        return []
    ends = np.array([[lines[i].coords[0][:2], lines[i].coords[-1][:2]] for i in ids]).reshape(-1, 2)
    uf = _UF(len(ends))
    for a, b in cKDTree(ends).query_pairs(tol):
        uf.union(a, b)
    node = np.array([uf.find(k) for k in range(len(ends))]).reshape(-1, 2)
    away = np.zeros((len(ids), 2, 2))                    # unit direction leaving each end into its line
    for k, i in enumerate(ids):
        g = lines[i]
        d = min(dir_m, g.length)
        p = shapely.get_coordinates(shapely.line_interpolate_point(g, [0.0, d, g.length - d, g.length]))
        for e, v in ((0, p[1] - p[0]), (1, p[2] - p[3])):
            nv = np.hypot(*v)
            away[k, e] = v / nv if nv > 0 else 0.0
    at = {}
    for k in range(len(ids)):
        for e in (0, 1):
            at.setdefault(node[k, e], []).append((k, e))
    pair = {}
    cmax = -np.cos(np.radians(max_turn_deg))             # leaving directions nearly opposite: dot <= cmax
    for nd, mem in at.items():
        if len(mem) == 2 and mem[0][0] != mem[1][0]:     # only two meet: always one chain, whatever the turn
            pair[mem[0]], pair[mem[1]] = mem[1], mem[0]
            continue
        cand = sorted((float(away[a][ea] @ away[b][eb]), (a, ea), (b, eb))
                      for x, (a, ea) in enumerate(mem) for (b, eb) in mem[x + 1:] if a != b)
        used = set()
        for dot, m1, m2 in cand:
            if dot > cmax:
                break
            if m1 in used or m2 in used:
                continue
            pair[m1], pair[m2] = m2, m1
            used |= {m1, m2}
    seen = np.zeros(len(ids), bool)
    out = []

    def walk(k, e_in):
        chain = []
        while True:
            seen[k] = True
            chain.append((ids[k], e_in == 1))
            nxt = pair.get((k, 1 - e_in))
            if nxt is None or seen[nxt[0]]:
                return chain
            k, e_in = nxt
    for k in range(len(ids)):                            # from ends that are not joined on
        for e in (0, 1):
            if not seen[k] and (k, e) not in pair:
                out.append(walk(k, e))
    for k in range(len(ids)):                            # loops
        if not seen[k]:
            out.append(walk(k, 0))
    return sorted(out, key=lambda ch: -sum(lines[i].length for i, _ in ch))


def _braided_chain(lines, chain, sample, P):
    """[(line, new geometry, attributes)] for the braided lines of one chain (see the module docstring)."""
    import shapely
    from shapely.geometry import LineString, Polygon
    from shapely.ops import substring
    xy, cuts = [], [0.0]
    for i, rev in chain:
        c = np.asarray(lines[i].coords)[:, :2]
        c = c[::-1] if rev else c
        xy.append(c if not xy else c[1:])
        cuts.append(cuts[-1] + lines[i].length)
    Pth = LineString(np.vstack(xy))
    Lp = Pth.length
    if Lp < 2 * P["braid_step_m"]:
        return []
    cuts = np.array(cuts) * (Lp / cuts[-1])
    # the bed along the thalweg
    (tq, _, _, _, zq), = _profiles([Pth], 5.0, [P["cl_bed_m"]], sample)
    with np.errstate(all="ignore"):
        zmin = np.nanmin(zq, axis=1)
    h_axis = max(int(round(P["braid_axis_m"] / 20.0)), 0)
    h_cen = max(int(round(P["braid_smooth_m"] / (2.0 * P["braid_step_m"]))), 0)
    hw = max(int(round(P["braid_window_m"] / (2.0 * P["braid_step_m"]))), 0)
    # the axis: the thalweg resampled every 10 m and smoothed over braid_axis_m; then (braid_passes) the centreline
    # found on it, smoothed the same way (straighter than the thalweg where that crosses the bed)
    s = np.unique(np.r_[np.arange(0.0, Lp, 10.0), Lp])
    ax = _moving_average(shapely.get_coordinates(shapely.line_interpolate_point(Pth, s)), h_axis)
    for it in range(max(int(P["braid_passes"]), 1)):
        A = LineString(ax)
        t, c, nrm = _stations(A, P["braid_step_m"], dir_m=10.0)
        tp = shapely.line_locate_point(Pth, shapely.points(c))
        tp = np.maximum.accumulate(tp)
        tp[0], tp[-1] = 0.0, Lp
        zb = np.full(len(t), np.nan)
        for k in range(len(t)):
            v = zmin[np.abs(tq - tp[k]) <= P["braid_bed_window_m"] / 2.0]
            v = v[np.isfinite(v)]
            if len(v):
                zb[k] = np.percentile(v, 20)
        (_, _, _, o, z), = _profiles([A], P["braid_step_m"], [P["braid_half_m"]], sample)
        mid = len(o) // 2
        L = np.full(len(t), mid)
        R = np.full(len(t), mid)
        th = np.zeros(len(t), int)
        with np.errstate(invalid="ignore"):
            fin = np.isfinite(zb) & (z[:, mid] - zb <= P["braid_barrier_m"])
        for k in np.flatnonzero(fin):
            L[k], R[k], th[k] = braid_extent(z[k], zb[k], P)
        bounded = fin & (L > 0) & (R < len(o) - 1)       # an extent running to a section's end: oblique or open
        wid = (R - L).astype(float)
        k = np.arange(len(t))
        a_, b_ = np.maximum(k - hw, 0), np.minimum(k + hw + 1, len(t))
        # the bed's fall over the window: a braided river is a steep gravel bed; a lowland river in a flat floodplain
        # with ponds (the lower Avon, 11 Dec) has two "threads" in a wide extent but no fall
        # (the bed of each section: its lowest point within its extent; the thalweg's bed is flat where it crosses
        # the bed, so is not used here)
        zs = np.full(len(t), np.nan)
        for k_ in np.flatnonzero(fin):
            with np.errstate(all="ignore"):
                zs[k_] = np.nanmin(z[k_, L[k_]:R[k_] + 1]) if np.isfinite(z[k_, L[k_]:R[k_] + 1]).any() else np.nan
        okz = np.isfinite(zs)
        w_ = okz.astype(float)
        zi = np.where(okz, zs, 0.0)
        cs = lambda v: np.r_[0.0, np.cumsum(v)]                   # least-squares slope of the bed over the window
        n_, st, sz, stz, stt = cs(w_)[b_] - cs(w_)[a_], cs(t * w_), cs(zi), cs(t * zi), cs(t * t * w_)
        n_ = np.maximum(n_, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            num = (stz[b_] - stz[a_]) - (st[b_] - st[a_]) * (sz[b_] - sz[a_]) / n_
            den = (stt[b_] - stt[a_]) - (st[b_] - st[a_]) ** 2 / n_
            fall = np.abs(np.where(den > 0, num / den, 0.0))
        ok = bounded & (wid >= P["braid_min_width_m"]) & (th >= P["braid_threads"]) & (fall >= P["braid_min_slope"])
        cs_ok = np.r_[0, np.cumsum(ok)]
        cs_fin = np.r_[0, np.cumsum(fin)]
        nf = cs_fin[b_] - cs_fin[a_]
        with np.errstate(invalid="ignore", divide="ignore"):
            braid = fin & ((cs_ok[b_] - cs_ok[a_]) / nf >= P["braid_share"])
        use = braid & bounded
        if not use.any():
            return []
        off = np.interp(t, t[use], ((o[L] + o[R]) / 2.0)[use])
        thal = shapely.get_coordinates(shapely.line_interpolate_point(Pth, tp))
        cen = _moving_average(np.where(braid[:, None], c + off[:, None] * nrm, thal), h_cen)
        if it + 1 < max(int(P["braid_passes"]), 1):
            C0 = LineString(cen)
            s = np.unique(np.r_[np.arange(0.0, C0.length, 10.0), C0.length])
            ax = _moving_average(shapely.get_coordinates(shapely.line_interpolate_point(C0, s)), h_axis)
    wid = np.where(bounded, wid, np.nan)
    C = LineString(cen)
    sc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(cen, axis=0).T))]
    shift = np.hypot(*(cen - thal).T)
    out = []
    for j, (i, rev) in enumerate(chain):
        a, b = cuts[j], cuts[j + 1]
        inn = (tp >= a) & (tp <= b)
        if not inn.any():
            mid_t = (a + b) / 2.0
            inn = np.abs(tp - mid_t) == np.abs(tp - mid_t).min()
        if braid[inn].mean() < 0.5:
            continue
        sa, sb = np.interp([a, b], tp, sc)
        if sb - sa < 0.5:
            continue
        g = substring(C, sa, sb)
        if not isinstance(g, LineString) or g.is_empty:
            continue
        if rev:
            g = g.reverse()
        sel = inn & use
        ext = None
        if sel.sum() >= 2:
            pl = c[sel] + o[L[sel], None] * nrm[sel]
            pr = c[sel] + o[R[sel], None] * nrm[sel]
            ext = Polygon(np.vstack([pl, pr[::-1]])).buffer(0)
            ext = None if ext.is_empty else ext
        out.append((i, g, dict(threads=int(np.median(th[sel])) if sel.any() else 0,
                               width=float(np.nanmedian(wid[sel])) if sel.any() else float("nan"),
                               shift=float(np.median(shift[inn])), extent=ext)))
    return out


def centrelines(geoms, cls, widths, upa, sample, P, plain_fn=None):
    """(lines, attributes, extents, report): see the module docstring. ``sample(xy) -> z`` gives the 1 m DEM;
    ``plain_fn(braided centrelines, the LiDAR's braidplain, lines=thalwegs, reach_lines=candidates) -> (polygon or None,
    record)`` maps the braidplain from the imagery (``braidplain.braidplain``): with it, lines reaching the plain get braid connections (``_connections``;
    ``rep["_connections"]``, ``rep["_braidplain"]``), else braids are kept as routes (``_braid_routes``)."""
    from shapely.geometry import LineString, Polygon
    from .channel_product import _lines
    P = dict(DEFAULTS, **P)
    lines = _lines(geoms)
    n = len(lines)
    cls = np.asarray(cls, object)
    widths = np.asarray(widths, float) if widths is not None else np.full(n, np.nan)
    upa = np.asarray(upa, float) if upa is not None else np.full(n, np.nan)
    att = dict(centreline=np.array([METHODS[2]] * n, object), braided=np.zeros(n, bool),
               centre_shift_m=np.zeros(n), extent_width_m=np.full(n, np.nan), braid_threads=np.zeros(n, int))
    new = list(geoms)
    extents = []
    rep = dict(lines=n, moved=0, braided=0, looped=0)
    if not P["centreline"] or not n:
        return new, att, extents, rep
    ok = np.array([g is not None and g.length >= 1.0 for g in lines])
    elig = ok & np.isin(cls, list(P["cl_classes"]))
    cand = elig & np.isin(cls, list(P["braid_classes"]))
    if P.get("braid_min_area_m2"):
        with np.errstate(invalid="ignore"):
            cand |= elig & (upa >= P["braid_min_area_m2"])
    moved = np.zeros(n, bool)
    gone = np.zeros(n, bool)                             # braids absorbed by a braidplain centreline
    att["absorbed"] = gone
    span = {}                                            # line -> (centres, normals, offsets of the edges, valid)
    # braided: the active bed between barriers, on chains of the candidate lines (sections square to a smooth axis),
    # longest first; a chain inside a braidplain already found is a braid, left to be absorbed
    plain = None

    def inside(ii):
        import shapely
        if plain is None or not len(ii):
            return np.zeros(len(ii))
        g = np.array([lines[i] for i in ii], object)
        return shapely.length(shapely.intersection(g, plain)) / shapely.length(g)
    for chain in _chains(lines, np.flatnonzero(cand), P["cl_node_m"]):
        ii = [i for i, _ in chain]
        if sum(lines[i].length for i in ii) < P["braid_min_chain_m"]:
            continue
        if plain is not None and inside(ii).mean() >= P["braid_absorb_share"]:
            continue
        found = []
        for i, g, a in _braided_chain(lines, chain, sample, P):
            new[i] = g
            att["braided"][i] = True
            att["centreline"][i] = METHODS[0]
            att["braid_threads"][i], att["extent_width_m"][i], att["centre_shift_m"][i] = a["threads"], a["width"], \
                a["shift"]
            if a["extent"] is not None:
                extents.append(dict(line=int(i), kind="braidplain", width_m=a["width"], geometry=a["extent"]))
                found.append(a["extent"])
            moved[i] = True
        if found:
            from shapely.ops import unary_union
            plain = unary_union(found + ([plain] if plain is not None else [])).buffer(P["braid_absorb_buffer_m"])
    # the braidplain from the imagery (``plain_fn``: ``braidplain.braidplain``), where it is mapped
    bp = None
    if plain_fn is not None and (moved & att["braided"]).any():
        bp, bp_rec = plain_fn([new[i] for i in np.flatnonzero(moved & att["braided"])], plain,
                              lines=[lines[i] for i in np.flatnonzero(ok)],           # the bed: thalwegs on gravel
                              reach_lines=[lines[i] for i in np.flatnonzero(cand)])
        rep["braidplain"] = bp_rec
        if bp is not None and bp_rec.get("source") == "imagery":
            from .braidplain import braided_reach
            rep["_braidplain"] = bp                      # the product: the whole plain
            bp = braided_reach(bp, [new[i] for i in np.flatnonzero(moved & att["braided"])], P)
            plain = bp.buffer(P["braid_absorb_buffer_m"])   # absorbed and joined only beside a braided centreline
        else:
            bp = None
    # braids: any other line (of any class) mostly inside a braidplain
    rest = np.flatnonzero(ok & ~moved)
    gone[rest[inside(rest) >= P["braid_absorb_share"]]] = True
    # open channels: bank to bank
    ids = np.flatnonzero(elig & ~moved & ~gone)
    half = np.where(np.isfinite(widths), np.maximum(P["cl_half_m"], np.nan_to_num(widths) + 10.0), P["cl_half_m"])
    half = np.minimum(np.round(half), P["cl_half_max_m"])
    best = {}
    for attempt in range(2):
        if not len(ids):
            break
        prof = _profiles([lines[i] for i in ids], P["cl_step_m"], [half[i] for i in ids], sample)
        retry = []
        for i, (t, c, nrm, o, z) in zip(ids, prof):
            ext = [channel_extent(z[k], P) for k in range(len(t))]
            valid = np.array([e is not None for e in ext])
            if i not in best or valid.mean() > best[i][-1].mean():
                lo = np.array([o[e[0]] if e else 0.0 for e in ext])
                hi = np.array([o[e[1]] if e else 0.0 for e in ext])
                best[i] = (t, c, nrm, lo, hi, valid)
            if attempt == 0 and valid.mean() < P["cl_min_valid"] and half[i] < P["cl_half_max_m"]:
                retry.append(i)
        for i in retry:
            half[i] = min(half[i] * 3.0, P["cl_half_max_m"])
        ids = np.array(retry, int)
    h = max(int(round(P["cl_smooth_m"] / (2.0 * P["cl_step_m"]))), 0)
    for i, (t, c, nrm, lo, hi, valid) in best.items():
        if not valid.any() or valid.mean() < P["cl_min_valid"]:
            continue
        g, d = _centre_line(t, c, nrm, (lo + hi) / 2.0, valid, h)
        if g.length > P["cl_max_stretch"] * lines[i].length:      # a centreline longer than the thalweg: zigzag
            rep["stretched"] = rep.get("stretched", 0) + 1
            continue
        span[i] = (c, nrm, lo, hi, valid, "channel")
        att["extent_width_m"][i] = float(np.median((hi - lo)[valid]))
        new[i], att["centre_shift_m"][i] = g, float(np.median(d))
        att["centreline"][i] = METHODS[1]
        moved[i] = True
    for i in np.flatnonzero(moved):                      # a loop: left as it was
        if not new[i].is_simple or new[i].is_empty:
            new[i], moved[i] = lines[i], False
            att["centreline"][i], att["braided"][i], att["centre_shift_m"][i] = METHODS[2], False, 0.0
            att["braid_threads"][i], att["extent_width_m"][i] = 0, np.nan
            span.pop(i, None)
            rep["looped"] += 1
    extents = [e for e in extents if moved[e["line"]]]
    raw = [g if g is not None and g.geom_type == "LineString" and not g.is_empty else None for g in geoms]
    done = set()
    if bp is not None:                                   # the braidplain mapped: lines reaching it are connected
        conns, done = _connections(raw, new, gone, moved & att["braided"], bp, P)
        for i, _ in done:
            raw[i] = new[i]                              # cut where it enters the plain: its end is there
        routed = np.zeros(n, bool)
        rep["_connections"] = conns
        rep["braid_connections"] = len(conns)
        rep["braid_connections_km"] = round(sum(c["geometry"].length for c in conns) / 1000, 3)
    else:
        routed = _braid_routes(raw, new, gone, moved & att["braided"], P)
        for i in np.flatnonzero(routed):
            raw[i] = new[i]                              # a braid kept as a route: its ends are where the route runs
        rep["braid_routes"] = int(routed.sum())
        rep["braid_routes_km"] = round(float(sum(new[i].length for i in np.flatnonzero(routed))) / 1000, 3)
    att["braid_route"] = routed
    new = _reconnect(raw, new, moved, P["cl_node_m"], gone=gone, braided=att["braided"], routed=routed, skip=done,
                     max_jump=P["cl_max_jump_m"] if bp is not None else np.inf, rep=rep)
    rep["braid_joins"] = _join_braided(new, moved & att["braided"], gone, plain, P) if plain is not None else 0
    for i, (c, nrm, lo, hi, valid, kind) in span.items():
        if valid.sum() < 2:
            continue
        a = c[valid] + lo[valid, None] * nrm[valid]
        b = c[valid] + hi[valid, None] * nrm[valid]
        poly = Polygon(np.vstack([a, b[::-1]])).buffer(0)
        if not poly.is_empty:
            extents.append(dict(line=int(i), kind=kind, width_m=att["extent_width_m"][i], geometry=poly))
    km = lambda m: round(float(sum(lines[i].length for i in np.flatnonzero(m) if lines[i] is not None)) / 1000, 3)
    rep.update(moved=int(moved.sum()), braided=int(att["braided"].sum()), absorbed=int(gone.sum()),
               absorbed_km=round(float(sum(g.length for g, x in zip(geoms, gone) if x)) / 1000, 3),
               km={k: km(att["centreline"] == k) for k in METHODS}, braided_km=km(att["braided"]),
               shift_median_m={k: round(float(np.median(att["centre_shift_m"][att["centreline"] == k])), 2)
                               for k in METHODS[:2] if (att["centreline"] == k).any()})
    return new, att, extents, rep


def _join_braided(new, braided, gone, plain, P):
    """A braided line's loose end inside a braidplain (no other line within ``cl_node_m``) is extended to the nearest
    other braided line within ``braid_join_m``: one river, whose mapped pieces did not meet. In place; the count."""
    from shapely.geometry import LineString, Point
    bl = [i for i in np.flatnonzero(braided) if isinstance(new[i], LineString)]
    kept = [i for i, g in enumerate(new) if isinstance(g, LineString) and not g.is_empty and not gone[i]]
    joins = 0
    for i in bl:
        for e in (0, -1):
            p = Point(new[i].coords[e])
            if not plain.contains(p):
                continue
            if any(new[j].distance(p) <= P["cl_node_m"] for j in kept if j != i):
                continue
            best = None
            for j in bl:
                if j == i:
                    continue
                d = new[j].distance(p)
                if d <= P["braid_join_m"] and (best is None or d < best[0]):
                    best = (d, j)
            if best is None:
                continue
            q = new[best[1]].interpolate(new[best[1]].project(p))
            cs = [tuple(c[:2]) for c in new[i].coords]
            new[i] = LineString([(q.x, q.y)] + cs if e == 0 else cs + [(q.x, q.y)])
            joins += 1
    return joins


def _connections(lines, new, gone, braided, plain, P):
    """Braid connections (Matt, 13 Dec): a line whose downstream end reaches the braidplain (``plain``, from the
    imagery: ``braidplain``) is cut where it last enters it, and from there a straight ``braid connection`` runs across
    the plain to the braidplain centreline (``new`` of the ``braided`` lines). Its end is the centreline point (every
    ``bc_station_m``) that costs least: the distance plus ``bc_turn_m`` x the turn from the line's own heading (its last
    ``bc_heading_m``) beyond ``bc_free_deg`` (a channel bends, it does not corner) plus ``bc_join_m`` x the angle at
    which it meets the centreline beyond ``bc_free_deg`` (scaled to ``bc_max_join_deg``, beyond which a point is not
    taken: never upstream), within ``bc_max_m`` and ``bc_max_x`` x the distance to the nearest centreline point (at least
    ``bc_max_min_m``: on the Otaki, lines leaving the plain fanned 800 m from one point). The connection must stay on the plain (at most ``bc_outside_m`` of it
    off it: not across a bush island or a bank), and turns no more than ``bc_max_turn_deg`` unless no point allows
    that (then the cheapest on the plain). Lines whose end continues a braided line (the river itself) are left
    to ``_reconnect``. The line's end counts as reaching the plain where it lies in it, or within ``bc_near_m`` of it on
    an absorbed braid or the river's old line. A line flowing out of the plain (its start on an absorbed braid there,
    where its starts had jumped across the plain to the centreline) keeps its own course and is joined from a
    centreline point upstream by the same rules, mirrored. An end that meets another kept line is connected through
    it, and is left. Cuts ``new`` in place; returns
    (connections [dict(geometry, line, flow, turn, join)], the ends {(line, end)} connected: 1 in, 0 out)."""
    from shapely import STRtree
    from shapely.geometry import LineString, Point
    from shapely.ops import substring
    n = len(lines)
    tol = P["cl_node_m"]
    C = [j for j in np.flatnonzero(braided) if isinstance(new[j], LineString) and new[j].length > 0]
    if not C or plain is None or plain.is_empty:
        return [], set()
    st = []
    for j in C:
        g = new[j]
        for d in np.arange(0.0, g.length + 1e-9, P["bc_station_m"]):
            p, a, b = g.interpolate(d), g.interpolate(max(d - 10.0, 0.0)), g.interpolate(min(d + 10.0, g.length))
            v = np.array([b.x - a.x, b.y - a.y])
            if np.hypot(*v) > 0:
                st.append((p.x, p.y, *(v / np.hypot(*v))))
    st = np.asarray(st)
    if not len(st):
        return [], set()
    ends_b = [Point(g.coords[k]) for j in C for g in (new[j], lines[j]) if isinstance(g, LineString) for k in (0, -1)]
    etree = STRtree(ends_b)
    gl = [lines[i] for i in range(n) if (gone[i] or braided[i]) and isinstance(lines[i], LineString)]
    gtree = STRtree(gl) if gl else None
    kl = [i for i in range(n) if not gone[i] and not braided[i] and isinstance(lines[i], LineString)]
    ktree = STRtree([lines[i] for i in kl]) if kl else None
    conns, done = [], set()
    free = P["bc_free_deg"]
    for i in range(n):
        if gone[i] or braided[i] or not isinstance(new[i], LineString) or not isinstance(lines[i], LineString):
            continue
        for e in (1, 0):            # 1: flowing into the plain; 0: out of it (the same, mirrored: reversed lines)
            g, g0 = (new[i], lines[i]) if e == 1 else (new[i].reverse(), lines[i].reverse())
            if g.length < 1.0:
                break
            pend, rend = Point(g.coords[-1]), Point(g0.coords[-1])
            if len(etree.query(rend, predicate="dwithin", distance=tol)) or \
                    len(etree.query(pend, predicate="dwithin", distance=tol)):
                continue                                  # the river itself, going on
            def carries_on(j):                            # a kept line taking the flow on (in) / feeding it (out)
                q = lines[j]
                a, b = Point(q.coords[0]).distance(rend) <= tol, Point(q.coords[-1]).distance(rend) <= tol
                return (a if e == 1 else b) or not (a or b)          # or met part-way
            if ktree is not None and any(kl[int(j)] != i and carries_on(kl[int(j)])
                                         for j in ktree.query(rend, predicate="dwithin", distance=tol)):
                continue                                  # connected through that line
            inside = plain.contains(pend)
            on_old = gtree is not None and len(gtree.query(rend, predicate="dwithin", distance=tol)) > 0
            if not ((inside and (e == 1 or on_old)) or (on_old and plain.distance(pend) <= P["bc_near_m"])):
                continue                                  # (a line starting in the plain on no braid: a source)
            entry, h = pend, g
            if inside and e == 1:                         # flowing out: its own course kept, joined where it starts
                x = g.intersection(plain)
                last = [q for q in getattr(x, "geoms", [x]) if q.geom_type == "LineString"
                        and Point(q.coords[-1]).distance(pend) < 1e-6]
                s = g.project(Point(last[0].coords[0])) if last else 0.0
                if s >= 1.0:                              # cut where it last enters the plain
                    h = substring(g, 0.0, s)
                    entry = Point(h.coords[-1])
            a = h.interpolate(max(h.length - P["bc_heading_m"], 0.0))
            hin = np.array([entry.x - a.x, entry.y - a.y])
            hin = hin / np.hypot(*hin) if np.hypot(*hin) > 0 else None
            dv = st[:, :2] - np.array([entry.x, entry.y])
            d = np.hypot(dv[:, 0], dv[:, 1])
            if d.min() < 2.0:
                continue                                  # on the centreline already: as before
            u = dv / np.maximum(d, 1e-9)[:, None]
            sd = st[:, 2:] if e == 1 else -st[:, 2:]      # leaving: from upstream of where it leaves
            join = np.degrees(np.arccos(np.clip((u * sd).sum(axis=1), -1, 1)))
            turn = np.degrees(np.arccos(np.clip(u @ hin, -1, 1))) if hin is not None else np.zeros(len(d))
            cost = d + P["bc_turn_m"] * np.clip((turn - free) / (180.0 - free), 0, 1) \
                + P["bc_join_m"] * np.clip((join - free) / (P["bc_max_join_deg"] - free), 0, 1)
            dmax = min(P["bc_max_m"], max(P["bc_max_x"] * d.min(), P["bc_max_min_m"]))   # no long detour (Otaki)
            cost[(d > dmax) | (join > P["bc_max_join_deg"])] = np.inf
            k = None
            for cap in (P["bc_max_turn_deg"], 180.0):     # no corner if any point allows; else the least one
                for k_ in np.argsort(cost)[:P["bc_tries"]]:
                    if not np.isfinite(cost[k_]):
                        break
                    if turn[k_] > cap:
                        continue
                    seg = LineString([(entry.x, entry.y), tuple(st[k_, :2])])
                    if any(seg.crosses(c_["geometry"]) for c_ in conns):
                        continue                          # no two connections crossing (Waitaha: in and out in an X)
                    if seg.difference(plain).length <= P["bc_outside_m"]:   # across the plain, not islands
                        k = int(k_)
                        break
                if k is not None:
                    break
            if k is None:
                continue
            new[i] = h if e == 1 else h.reverse()
            seg = [(entry.x, entry.y), tuple(st[k, :2])]
            conns.append(dict(geometry=LineString(seg if e == 1 else seg[::-1]), line=int(i),
                              flow="into the plain" if e == 1 else "out of the plain",
                              turn=round(float(turn[k]), 1), join=round(float(join[k]), 1)))
            done.add((int(i), e))
    return conns, done


def _braid_routes(lines, new, gone, braided, P):
    """The braids a kept line reaches the river through (Matt, 13 Dec: Waitaha's tributaries met the braids at the edge
    of the braidplain, and with the braids absorbed, their ends jumped up to 500 m in a straight line to the braidplain
    centreline). Over the absorbed braids (``gone``; their own lines ``lines``, split where they meet each other or a
    kept line's end), the cheapest way from each kept line's end on them to a braidplain centreline (``new`` of the
    ``braided`` lines): the braids' length plus ``braid_route_jump_x`` x the straight step from where it leaves them to
    the nearest point of a centreline (so the straight step from the line's own end, as before, when no braid leads
    nearer). The braids on a route are kept (``gone`` cleared, in place), each cut to the part the route uses;
    returns the mask of them."""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from shapely import STRtree
    from shapely.geometry import LineString, Point
    from shapely.ops import linemerge, nearest_points, substring
    from .connectivity import _UF
    n = len(lines)
    routed = np.zeros(n, bool)
    tol = P["cl_node_m"]
    G = [i for i in np.flatnonzero(gone) if isinstance(lines[i], LineString) and lines[i].length > 0]
    C = [new[j] for j in np.flatnonzero(braided) if isinstance(new[j], LineString) and not new[j].is_empty]
    if not G or not C:
        return routed
    centre = shapely.union_all(C)
    gtree = STRtree([lines[i] for i in G])
    cuts = {i: {0.0, lines[i].length} for i in G}
    a_, b_ = gtree.query([lines[i] for i in G], predicate="dwithin", distance=tol)
    for a, b in zip(a_, b_):                              # where braids meet (crossing, or an end on another)
        if a >= b:
            continue
        ga, gb = lines[G[a]], lines[G[b]]
        x = ga.intersection(gb)
        pts = [p for p in getattr(x, "geoms", [x]) if p.geom_type == "Point"] if not x.is_empty else []
        for e in (ga.coords[0], ga.coords[-1], gb.coords[0], gb.coords[-1]):
            q = Point(e)
            if ga.distance(q) <= tol and gb.distance(q) <= tol:
                pts.append(q)
        for p in pts:
            cuts[G[a]].add(ga.project(p))
            cuts[G[b]].add(gb.project(p))
    src = []                                              # kept lines' ends on a braid
    for i in range(n):
        g = lines[i]
        if gone[i] or braided[i] or not isinstance(g, LineString) or g.is_empty:
            continue
        for e in (g.coords[0], g.coords[-1]):
            p = Point(e)
            js = gtree.query(p, predicate="dwithin", distance=tol)
            for j in js:
                cuts[G[j]].add(lines[G[j]].project(p))
            if len(js):
                src.append(p)
    if not src:
        return routed
    segs, owner = [], []
    for i in G:
        d = sorted(cuts[i])
        for s0, s1 in zip(d[:-1], d[1:]):
            if s1 - s0 > 1e-6:
                segs.append(substring(lines[i], s0, s1))
                owner.append(i)
    ends = np.array([[s.coords[0][:2], s.coords[-1][:2]] for s in segs]).reshape(-1, 2)
    uf = _UF(len(ends))
    for a, b in cKDTree(ends).query_pairs(max(tol, 1e-3)):
        uf.union(a, b)
    lab = np.array([uf.find(k) for k in range(len(ends))])
    _, node = np.unique(lab, return_inverse=True)
    nn = int(node.max()) + 1
    sink = nn
    pos = np.zeros((nn, 2))
    pos[node] = ends
    w = np.array([s.length for s in segs])
    u, v = node[0::2], node[1::2]
    edge = {}                                             # the shortest braid between two nodes
    for k in range(len(segs)):
        a, b = sorted((int(u[k]), int(v[k])))
        if a != b and ((a, b) not in edge or w[k] < w[edge[(a, b)]]):
            edge[(a, b)] = k
    jump = np.array([centre.distance(Point(p)) for p in pos]) * P["braid_route_jump_x"]
    ea = np.array([a for a, _ in edge], int)
    eb = np.array([b for _, b in edge], int)
    ew = np.array([w[k] for k in edge.values()])
    M = coo_matrix((np.r_[ew, jump] + 1e-9, (np.r_[ea, np.arange(nn)], np.r_[eb, np.full(nn, sink)])),
                   shape=(nn + 1, nn + 1)).tocsr()
    _, pred = dijkstra(M, directed=False, indices=sink, return_predecessors=True)
    ntree = cKDTree(pos)
    use, last = set(), set()
    for p in src:
        d0, k0 = ntree.query([p.x, p.y])
        if d0 > max(tol, 1.0):
            continue
        k = int(k0)
        while pred[k] >= 0 and int(pred[k]) != sink:      # walk to where the route leaves the braids
            q = int(pred[k])
            use.add(edge[tuple(sorted((k, q)))])
            k = q
        if k != int(k0):
            last.add(k)
    by = {}
    for k in use:
        by.setdefault(owner[k], []).append(segs[k])
    for i, parts in by.items():
        g = linemerge(parts) if len(parts) > 1 else parts[0]
        if g.geom_type != "LineString":                   # pieces of it apart: the whole braid
            g = lines[i]
        new[i] = g
        gone[i] = False
        routed[i] = True
    for k in last:                                        # the route's last step: on to the nearest centreline point
        p = Point(pos[k])
        q = nearest_points(centre, p)[0]
        if p.distance(q) <= tol:
            continue
        for i in np.flatnonzero(routed):
            cs = [tuple(c[:2]) for c in new[i].coords]
            if Point(cs[-1]).distance(p) <= max(tol, 1e-3):
                new[i] = LineString(cs + [(q.x, q.y)])
                break
            if Point(cs[0]).distance(p) <= max(tol, 1e-3):
                new[i] = LineString([(q.x, q.y)] + cs)
                break
    return routed


def _reconnect(lines, new, moved, tol, gone=None, braided=None, routed=None, skip=(), max_jump=np.inf, rep=None):
    """Keep the connections after some lines moved and braids were absorbed (``gone``; see the module docstring).
    ``lines`` are the lines as they were (any LineString, zero length included). At each node (ends within ``tol``)
    the lines kept go to: the nearest point of a kept line they meet part-way; else the braided lines' moved ends
    there; else, where they met an absorbed braid, the nearest point of the braidplain centrelines; else the mean
    of the moved ends."""
    from scipy.spatial import cKDTree
    from shapely import STRtree
    from shapely.geometry import LineString, Point
    from .connectivity import _UF
    moved = np.asarray(moved, bool)
    gone = np.zeros(len(lines), bool) if gone is None else np.asarray(gone, bool)
    braided = np.zeros(len(lines), bool) if braided is None else np.asarray(braided, bool) & moved
    ok = [i for i, g in enumerate(lines) if isinstance(g, LineString) and not g.is_empty]
    if not (moved.any() or gone.any()) or not ok:
        return new
    ends = np.array([[lines[i].coords[0][:2], lines[i].coords[-1][:2]] for i in ok]).reshape(-1, 2)
    who = [(i, e) for i in ok for e in (0, 1)]
    uf = _UF(len(ends))
    for a, b in cKDTree(ends).query_pairs(tol):
        uf.union(a, b)
    groups = {}
    for k in range(len(ends)):
        groups.setdefault(uf.find(k), []).append(k)
    tree = STRtree([lines[i] for i in ok])
    bl = [i for i in ok if braided[i]]
    btree = STRtree([new[i] for i in bl]) if bl else None
    coords = {i: [tuple(xy[:2]) for xy in new[i].coords] for i in ok}
    for ks in groups.values():
        pos = ends[ks].mean(axis=0)
        members = [who[k] for k in ks]
        mine = {i for i, _ in members}
        kept = [(i, e) for i, e in members if not gone[i] and (i, e) not in skip]    # skip: braid connections
        if not kept:
            continue
        hosts = [ok[int(h)] for h in tree.query(Point(pos), predicate="dwithin", distance=tol)]
        hosts = [j for j in hosts if j not in mine]
        hosts_kept = [j for j in hosts if not gone[j]]
        mvd = [(i, e) for i, e in kept if moved[i]]
        to_gone = any(gone[i] for i, _ in members) or any(gone[j] for j in hosts)
        if routed is not None and (any(routed[i] for i, _ in kept) or any(routed[j] for j in hosts_kept)):
            to_gone = False                               # on a braid kept as a route: the route carries it on
        if not mvd and not any(moved[j] for j in hosts_kept) and not to_gone:
            continue
        target = None
        for j in sorted(hosts_kept, key=lambda j: not moved[j]):   # met part-way: stay on that line, moved or not
            gj = new[j]
            q = gj.interpolate(gj.project(Point(pos)))
            target = (q.x, q.y)
            break
        bm = [(i, e) for i, e in kept if braided[i]]
        if target is None and bm:
            target = tuple(np.mean([coords[i][0 if e == 0 else -1] for i, e in bm], axis=0))
        if target is None and to_gone and btree is not None:
            j = bl[int(btree.nearest(Point(pos)))]
            q = new[j].interpolate(new[j].project(Point(pos)))
            if q.distance(Point(pos)) <= max_jump:        # no long straight jump: left on its braid
                target = (q.x, q.y)
            elif rep is not None:
                rep["unjoined"] = rep.get("unjoined", 0) + 1
        if target is None and mvd:
            target = tuple(np.mean([coords[i][0 if e == 0 else -1] for i, e in mvd], axis=0))
        if target is None:
            continue
        members = kept
        for i, e in members:
            cs = coords[i]
            if moved[i]:
                cs[0 if e == 0 else -1] = target
            elif np.hypot(cs[0 if e == 0 else -1][0] - target[0], cs[0 if e == 0 else -1][1] - target[1]) > 1e-3:
                if e == 0:
                    cs.insert(0, target)
                else:
                    cs.append(target)
    out = list(new)
    for i in ok:
        if len(coords[i]) >= 2:
            out[i] = LineString(coords[i])
    return out
