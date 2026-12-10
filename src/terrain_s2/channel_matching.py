"""Each channel represented once (step 2 of the network's revision; Matt, 10 Dec 2026).

Stage A used to add a mapped line or a detected reach wherever it lay more than ``evid_dist_m`` (6 m) from the
network, and checked each against the network only, not against the lines added before it. Two copies of one channel
then both went in: an OSM line clipped differently in two tiles' context, council and OSM lines of the same drain
(redrawn onto the same bed), a detected reach beside a routed line. This module decides "the same channel" instead.

- **Matching** (``match_samples``): a line is sampled every ``match_step_m``; a sample matches a target line when it
  lies within ``match_dist_m`` of it and the two run in the same direction there (within ``match_angle_deg``,
  either way along): a tributary meeting a channel at an angle is not matched to it. Directions are taken over
  ``match_dir_m`` (stage B's reaches follow the 1 m raster in steps: over +-1 m their direction differed from the
  routed line beside them by 30 degrees at the median, SH12); a line shorter than that has no direction worth
  testing and is matched on distance alone.
- **The same bed** (``zfun``, a DEM sampler; Matt, 10 Dec: at the Saltwater and Stony Creek confluence, Ashley 655,
  beds 15-25 m wide between stopbanks carried detected and council lines 8-12 m from the routed line, each kept as a
  channel of its own). A sample with no match so far also matches the nearest of its ``match_bed_tries`` nearest
  targets within ``match_bed_max_m``, in any direction (council lines cross a confluence pool at their own angle), when both lie in one bed on the 1 m
  DEM (``same_bed``): heights within ``match_bed_dz_m``, no ground between them more than ``match_bed_rise_m`` above
  the higher, and a bank (``match_bed_bank_m``) within ``match_bed_search_m`` outside each. Two lines in one bed,
  whatever its width, but not two drains with a paddock or a road between them, a toe drain behind a stopbank, nor
  two lines on an open slope or plain.
- **Priority** (``src_rank`` / ``tgt_rank``): within one set of lines (the mapped lines, say), a line is matched
  only against lines ranked before it, so of two copies the first is kept: OSM first (OSM primacy, Matt 10 Dec),
  rivers before streams before drains, longer first, then council lines.
- **Unmatched parts** (``unmatched_parts``): the runs of a line with no match, runs shorter than ``match_min_m``
  merged into their neighbours; a part that ends where a matched run begins is extended to the line it matched,
  so it stays connected.
- **Fragments** (``prune_fragments``): a chain of removable pieces (detected reaches and their joins) from a loose
  end to the first junction, shorter than ``fragment_min_m`` in all, is dropped (about 20 m; Matt, 10 Dec: right,
  though any hard value has its failures).
- **Sources as attributes** (``source_shares``): for each line kept, the share of its length along which each
  source (OSM, council, detected) runs, and which line it follows most; the other copies are recorded, not drawn.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = dict(match_dist_m=6.0, match_angle_deg=30.0, match_dir_m=10.0, match_step_m=2.0, match_min_m=20.0,
                fragment_min_m=20.0, end_tol_m=1.0, match_bed=True, match_bed_max_m=25.0, match_bed_rise_m=0.25,
                match_bed_step_m=1.0, match_bed_search_m=20.0, match_bed_bank_m=0.3, match_bed_dz_m=0.5,
                match_bed_tries=3)


def _arr(geoms):
    return np.asarray(list(geoms), dtype=object)


def _samples(geoms, step, h=1.0):
    """Sample points every ``step`` along each line: owner, distance along, xy, unit tangent (over +-``h`` m)."""
    import shapely
    geoms = _arr(geoms)
    if not len(geoms):
        return np.zeros(0, int), np.zeros(0), np.zeros((0, 2)), np.zeros((0, 2))
    L = shapely.length(geoms)
    n = np.maximum((L // step).astype(int), 1)
    owner = np.repeat(np.arange(len(geoms)), n + 1)
    d = np.concatenate([np.linspace(0.0, l_, k + 1) for l_, k in zip(L, n)])
    g = geoms[owner]
    xy = shapely.get_coordinates(shapely.line_interpolate_point(g, d))
    a = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(d - h, 0.0, L[owner])))
    b = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(d + h, 0.0, L[owner])))
    return owner, d, xy, _unit(b - a)


def _unit(v):
    n = np.hypot(v[:, 0], v[:, 1])
    out = np.zeros_like(v)
    ok = n > 1e-9
    out[ok] = v[ok] / n[ok, None]
    return out


def same_bed(a, b, zfun, P=None):
    """For point pairs ``a`` -> ``b`` ((n, 2) arrays): True where both lie in one bed. On the profile through them
    (every ``match_bed_step_m``): the two differ in height by at most ``match_bed_dz_m`` (a drain's bed and a flow
    path over the paddock beside it are not one bed), no ground between them stands more than ``match_bed_rise_m``
    above the higher, and on both sides, within ``match_bed_search_m`` beyond them, the ground rises at least
    ``match_bed_bank_m`` above it (a bank either side: two lines on an open slope or plain are not one bed). False
    where the DEM between them is missing."""
    P = dict(DEFAULTS, **(P or {}))
    a = np.asarray(a, float).reshape(-1, 2)
    b = np.asarray(b, float).reshape(-1, 2)
    if not len(a):
        return np.zeros(0, bool)
    step, e = P["match_bed_step_m"], P["match_bed_search_m"]
    L = np.hypot(*(b - a).T)
    u = np.divide(b - a, L[:, None], out=np.zeros_like(a), where=L[:, None] > 0)
    m = max(int(np.ceil(e / step)), 1)
    out_t = np.arange(1, m + 1) * (e / m)
    n = np.maximum(np.ceil(L / step).astype(int), 1) + 1
    ts = [np.r_[-out_t[::-1], np.linspace(0.0, l_, k_), l_ + out_t] for l_, k_ in zip(L, n)]
    cnt = np.array([len(t) for t in ts])
    k = np.repeat(np.arange(len(a)), cnt)
    t = np.concatenate(ts)
    z = zfun(a[k] + u[k] * t[:, None])
    s0 = np.r_[0, np.cumsum(cnt)[:-1]]                 # outer a: s0 .. s0+m-1; inner: i0 .. i1; outer b: i1+1 ..
    i0 = s0 + m
    i1 = i0 + n - 1
    fin = np.isfinite(z)
    zf = np.where(fin, z, -np.inf)
    inner_bad = np.array([not fin[p:q + 1].all() for p, q in zip(i0, i1)])
    ref = np.maximum(zf[i0], zf[i1])
    inner_max = np.array([zf[p:q + 1].max() for p, q in zip(i0, i1)])
    bank_a = np.array([zf[p:p + m].max() for p in s0])
    bank_b = np.array([zf[q + 1:q + 1 + m].max() for q in i1])
    bank = P["match_bed_bank_m"]
    with np.errstate(invalid="ignore"):                  # -inf - -inf where the DEM is missing: inner_bad anyway
        return ~inner_bad & (np.abs(zf[i0] - zf[i1]) <= P["match_bed_dz_m"]) & \
            (inner_max - ref <= P["match_bed_rise_m"]) & (bank_a >= ref + bank) & (bank_b >= ref + bank)


def match_samples(geoms, targets, P=None, src_rank=None, tgt_rank=None, same=False, zfun=None):
    """Which samples of ``geoms`` run along a target line.

    Returns ``owner`` (line index), ``d`` (m along), ``matched`` (bool) and ``which`` (the target matched, -1 if
    none). With ``src_rank`` and ``tgt_rank``, a sample may match only a target ranked before its line; ``same``:
    the targets are the lines themselves (a line never matches itself); ``zfun`` (xy -> DEM height): samples beyond
    ``match_dist_m`` match in the same bed (``same_bed``), up to ``match_bed_max_m``."""
    import shapely
    from shapely import STRtree
    P = dict(DEFAULTS, **(P or {}))
    h = P["match_dir_m"] / 2.0
    bed = zfun is not None and P["match_bed"] and P["match_bed_max_m"] > P["match_dist_m"]
    owner, d, xy, t = _samples(geoms, P["match_step_m"], h)
    short = (shapely.length(_arr(geoms)) < P["match_dir_m"])[owner] if len(owner) else np.zeros(0, bool)
    matched = np.zeros(len(owner), bool)
    which = np.full(len(owner), -1)
    targets = _arr(targets)
    if not len(owner) or not len(targets):
        return owner, d, matched, which
    pts = shapely.points(xy)
    pi, tj = STRtree(targets).query(pts, predicate="dwithin",
                                    distance=P["match_bed_max_m"] if bed else P["match_dist_m"])
    ok = np.ones(len(pi), bool)
    if same:
        ok &= owner[pi] != tj
    if src_rank is not None:
        ok &= np.asarray(tgt_rank)[tj] < np.asarray(src_rank)[owner[pi]]
    pi, tj = pi[ok], tj[ok]
    if not len(pi):
        return owner, d, matched, which
    tg = targets[tj]
    s = shapely.line_locate_point(tg, pts[pi])
    tl = shapely.length(tg)
    a = shapely.get_coordinates(shapely.line_interpolate_point(tg, np.clip(s - h, 0.0, tl)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(tg, np.clip(s + h, 0.0, tl)))
    u = _unit(b - a)
    cos = np.abs((u * t[pi]).sum(1))
    good = ((cos >= np.cos(np.radians(P["match_angle_deg"]))) & (np.hypot(*u.T) > 0) & (np.hypot(*t[pi].T) > 0)) | \
        short[pi]
    # the closest good target for each sample, within match_dist_m
    dist = shapely.distance(tg, pts[pi])
    near = dist <= P["match_dist_m"]
    order = np.lexsort((dist, pi))
    pi_o, tj_o, g_o, n_o = pi[order], tj[order], good[order], near[order]
    sel = g_o & n_o
    pi_g, tj_g = pi_o[sel], tj_o[sel]
    first = np.r_[True, pi_g[1:] != pi_g[:-1]] if len(pi_g) else np.zeros(0, bool)
    matched[pi_g[first]] = True
    which[pi_g[first]] = tj_g[first]
    if bed:
        # samples still unmatched: the closest target (any direction: in a pool or a wide bed, lines cross it at any
        # angle), if it lies in the same bed
        # (the match_bed_tries nearest, nearest first)
        sel = ~matched[pi_o]
        k_ = np.flatnonzero(sel)
        if len(k_):
            pi_f = pi_o[k_]
            new = np.r_[True, pi_f[1:] != pi_f[:-1]]
            rank_in = np.arange(len(k_)) - np.maximum.accumulate(np.where(new, np.arange(len(k_)), 0))
            k_ = k_[rank_in < P["match_bed_tries"]]
            kk = order[k_]                                  # back to the unsorted pair index
            q = shapely.get_coordinates(shapely.line_interpolate_point(tg[kk], s[kk]))
            ok = same_bed(xy[pi[kk]], q, zfun, P)
            for k2 in np.flatnonzero(ok):                   # nearest passing target first (kk is nearest first)
                if not matched[pi[kk[k2]]]:
                    matched[pi[kk[k2]]] = True
                    which[pi[kk[k2]]] = tj[kk[k2]]
    return owner, d, matched, which


def runs(d, ind, min_m):
    """[(start m, end m, flag)] of contiguous samples, runs shorter than ``min_m`` merged into a neighbour."""
    if not len(d):
        return []
    out = []
    s0 = 0
    for k in range(1, len(d) + 1):
        if k == len(d) or ind[k] != ind[s0]:
            out.append([float(d[s0]), float(d[k - 1]) if k < len(d) else float(d[-1]), bool(ind[s0])])
            s0 = k
    for j in range(len(out) - 1):
        out[j][1] = out[j + 1][0]
    changed = True
    while changed and len(out) > 1:
        changed = False
        ln = [r[1] - r[0] for r in out]
        j = int(np.argmin(ln))                          # the shortest run first, into its longer neighbour
        if ln[j] < min_m:
            nbs = [x for x in (j - 1, j + 1) if 0 <= x < len(out)]
            nb = max(nbs, key=lambda x: ln[x])
            a, b = sorted((j, nb))
            out[a] = [out[a][0], out[b][1], out[nb][2]]
            del out[b]
            changed = True
        k = 0
        while k < len(out) - 1:                         # neighbours with the same flag become one run
            if out[k][2] == out[k + 1][2]:
                out[k][1] = out[k + 1][1]
                del out[k + 1]
                changed = True
            else:
                k += 1
    return [tuple(r) for r in out]


def unmatched_parts(geoms, targets, P=None, src_rank=None, tgt_rank=None, same=False, attach=True, zfun=None):
    """The parts of each line with no match among ``targets`` (see ``match_samples``).

    Returns ``parts`` [(line index, geometry)] and ``matched_m`` (per line, the length matched). A part ending where
    a matched run begins is extended to the nearest point of the line it matched (``attach``)."""
    from shapely.geometry import LineString, Point
    from shapely.ops import substring
    P = dict(DEFAULTS, **(P or {}))
    geoms = _arr(geoms)
    targets = _arr(targets)
    owner, d, m, which = match_samples(geoms, targets, P, src_rank, tgt_rank, same, zfun)
    reach = P["match_bed_max_m"] if (zfun is not None and P["match_bed"]) else P["match_dist_m"]
    parts, matched_m = [], np.zeros(len(geoms))
    starts = np.searchsorted(owner, np.arange(len(geoms) + 1))
    for i, g in enumerate(geoms):
        a0, b0 = starts[i], starts[i + 1]
        dd, mm, ww = d[a0:b0], m[a0:b0], which[a0:b0]
        rr = runs(dd, mm, P["match_min_m"])
        for k, (a, b, f) in enumerate(rr):
            if f:
                matched_m[i] += b - a
                continue
            if b - a <= 0.5:
                continue
            piece = substring(g, a, b) if (a > 0 or b < g.length) else g
            if attach:
                cs = list(piece.coords)
                for end, nb in ((0, k - 1), (1, k + 1)):
                    if not (0 <= nb < len(rr)) or not rr[nb][2]:
                        continue
                    x = b if end else a
                    sel = (dd >= rr[nb][0] - 1e-6) & (dd <= rr[nb][1] + 1e-6) & (ww >= 0)
                    if not sel.any():
                        continue
                    t = int(ww[sel][np.argmin(np.abs(dd[sel] - x))])
                    q = Point(cs[-1] if end else cs[0])
                    tg = targets[t]
                    p = tg.interpolate(tg.project(q))
                    if 0.01 < p.distance(q) <= reach:
                        cs = cs + [p.coords[0]] if end else [p.coords[0]] + cs
                piece = LineString(cs)
            parts.append((i, piece))
    return parts, matched_m


def source_shares(geoms, sources, P=None, zfun=None):
    """For each line, per named source (``{name: targets}``), the share of its length along which that source runs,
    and the target it follows most (index, -1 if none)."""
    P = dict(DEFAULTS, **(P or {}))
    out = {}
    n = len(geoms)
    for name, tg in sources.items():
        owner, d, m, which = match_samples(geoms, tg, P, zfun=zfun)
        cnt = np.bincount(owner, minlength=n).astype(float)
        hit = np.bincount(owner[m], minlength=n).astype(float)
        share = np.divide(hit, cnt, out=np.zeros(n), where=cnt > 0)
        best = np.full(n, -1)
        for i in np.unique(owner[m]):
            w = which[(owner == i) & m]
            best[i] = int(np.bincount(w).argmax())
        out[name] = (share, best)
    return out


def prune_fragments(geoms, removable, P=None):
    """Drop chains of removable pieces from a loose end to the first junction (or to another loose end) shorter than
    ``fragment_min_m`` in all; repeated until nothing changes. An end is loose when no other piece ends or passes
    within ``end_tol_m``. Returns the keep mask and the number of pieces dropped."""
    import shapely
    from shapely import STRtree

    from .catchment_mode import nodes
    P = dict(DEFAULTS, **(P or {}))
    geoms = _arr(geoms)
    removable = np.asarray(removable, bool)
    keep = np.ones(len(geoms), bool)
    while True:
        idx = np.flatnonzero(keep)
        if not len(idx):
            break
        G = geoms[idx]
        ends, xy = nodes(list(G), P["end_tol_m"])
        deg = np.bincount(ends.ravel(), minlength=len(xy))
        ni, li = STRtree(G).query(shapely.points(xy), predicate="dwithin", distance=P["end_tol_m"])
        ending = set(zip(ends[:, 0].tolist(), range(len(G)))) | set(zip(ends[:, 1].tolist(), range(len(G))))
        anchored = np.zeros(len(xy), bool)
        for a, b in zip(ni.tolist(), li.tolist()):
            if (a, b) not in ending:
                anchored[a] = True
        at = [[] for _ in range(len(xy))]
        for k, (a, b) in enumerate(ends):
            at[a].append(k)
            if b != a:
                at[b].append(k)
        L = shapely.length(G)
        drop = set()
        for nd in np.flatnonzero((deg == 1) & ~anchored):
            line, cur, chain, total, ok = at[nd][0], nd, [], 0.0, True
            while True:
                if not removable[idx[line]] or line in chain:
                    ok = False
                    break
                chain.append(line)
                total += L[line]
                if total >= P["fragment_min_m"]:
                    ok = False
                    break
                a, b = ends[line]
                nxt = b if a == cur else a
                other = [x for x in at[nxt] if x != line]
                if deg[nxt] == 2 and not anchored[nxt] and other:
                    line, cur = other[0], nxt
                    continue
                break                                   # a junction, an anchored end or another loose end
            if ok:
                drop.update(chain)
        if not drop:
            break
        keep[idx[sorted(drop)]] = False
    return keep, int((~keep).sum())
