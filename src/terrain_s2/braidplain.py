"""The braidplain of braided rivers, from aerial imagery and the LiDAR (stage A; Matt, 13 Dec 2026).

The LiDAR's braidplain (``centrelines``: the active bed between barriers on cross-sections of the braided chains) is
too narrow in places (the Waitaha's east bank: bare gravel 130 m beyond its edge, and tributaries that reached the
plain there jumped up to 500 m to the centreline). The plain is clear in the imagery: bare gravel and water, with
patches of low vegetation (lupins) encroaching. Here, on a grid of ``bp_res_m`` over the braided centrelines (within
``bp_max_dist_m``) and along the rivers near them (the candidate lines within ``bp_reach_extend_m``, buffered
``bp_reach_m``: tributaries' own gravel beds and the reach to the mouth; ``centrelines`` uses only the part beside the
braided centrelines, ``braided_reach``):

1. **The bed**: stations every ``bp_station_m`` along the braided centrelines, at each the ``bp_bed_pct`` percentile of
   the DEM within ``bp_bed_radius_m``, smoothed (median within ``bp_bed_smooth_m``), and along every other line
   (thalweg) where it runs over gravel (step 2's bare ground or water over at least ``bp_bed_line_gravel`` of the cells
   within ``bp_bed_radius_m``, with the bed's colour from the braided centrelines' first bed), from within
   ``bp_bed_line_radius_m`` (Matt's Waitaha checks, 14 Dec: between braided reaches, in the gorge and on tributaries'
   gravel fans the braided centrelines were up to 1.5 km away, and the bed was metres wrong); every cell's height
   above the bed (``hab``) is its DEM height above the bed interpolated from the stations (a local plane, Gaussian
   weights of sigma ``bp_bed_sigma_m``, on a grid of ``bp_bed_grid_m``, blended where the stations are few into a broad
   plane of sigma ``bp_bed_far_sigma_m``, then bilinear; the nearest station alone gave wedges of 1 m steps across the
   plain, and switching to it 3 sigma from the stations gave straight steps of metres across the bed).
2. **Bare ground and water**: imagery not green (excess green 2G - R - B less than ``bp_bare_exg`` above the bare
   bed nearby: ``bed_greenness``, as the bed's height, since the surveys differ: the bed is 0-4 in the Waitaha's
   imagery, 11-13 in the Ashley's; NDVI below ``bp_ndvi`` where the survey has NIR), not brown (red - blue over
   ``bp_local_m`` less than ``bp_bare_brown`` above the bed's dry cells: ``bed_brownness``; dry and ploughed paddocks
   at the Waitaha's bed level, as grey-green as the bed, are 15-25 above it; the Otaki's bed is brown) and no canopy (DSM - DEM below ``bp_bare_canopy_m``, there and as the median over
   ``bp_local_m``: the gaps in a forest canopy are not gravel, and bluish forest in the Waitaha's imagery is no greener
   than gravel), or water (blue at least green, no canopy, within ``bp_water_hab_m`` of the bed: the Waitaha's grey-blue
   channels are as green as the limit), no higher than ``bp_hab_m`` above the bed, off the roads (buffered ``bp_road_m``). Opened by ``bp_open_m`` (a track or a thin strip
   does not join a patch: on the Waitaha a gravel track joined a rush clearing in the forest), its pieces that touch a
   braided centreline, the LiDAR's braidplain or a river line on gravel, with their edges and narrow channels back, are
   the core (a gravel pit or a bare paddock away from the river is not).
3. **Low vegetation** (lupins, Matt): ground the core closes over within ``bp_grow_m`` (bars and gaps between its
   channels; not a fringe beyond a straight edge, which would take in the pasture along every bank) that is scrub, not
   pasture or bush (over ``bp_local_m``: median canopy below ``bp_veg_canopy_m``, median excess green less than
   ``bp_veg_exg`` above the bed's and NDVI below ``bp_veg_ndvi``; on the Waitaha lupin bars 11, pasture 23) and no higher than
   ``bp_veg_hab_m`` above the bed; holes in the plain up to ``bp_hole_m2`` filled where at least ``bp_hole_veg_share``
   of them is such scrub (an island of bush, and forest and pasture on terraces, stay out).
4. Where a tile has no imagery, the LiDAR's braidplain stands.

``braidplain`` returns (polygon or None, record).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULTS = dict(braidplain=True, bp_res_m=2.0, bp_max_dist_m=1500.0, bp_station_m=10.0, bp_bed_radius_m=40.0,
                bp_bed_pct=5.0, bp_bed_smooth_m=100.0, bp_hab_m=2.0, bp_veg_hab_m=2.5, bp_bare_exg=8.0, bp_ndvi=0.2,
                bp_bare_canopy_m=1.0, bp_veg_canopy_m=2.5, bp_grow_m=15.0, bp_hole_m2=20000.0, bp_road_m=6.0,
                bp_min_area_m2=1000.0, bp_simplify_m=1.0, bp_local_m=10.0, bp_veg_exg=17.0, bp_veg_ndvi=0.5,
                bp_hole_veg_share=0.5, bp_bed_grid_m=20.0, bp_bed_sigma_m=100.0, bp_bed_ridge_m=10.0, bp_open_m=10.0, bp_water_hab_m=1.0,
                bp_bed_exg_pct=25.0, bp_bed_exg_max=20.0, bp_bed_exg_min_cells=50, bp_bed_far_sigma_m=500.0,
                bp_bed_far_grid_m=100.0, bp_bed_blend_w=1.0, bp_bed_line_gravel=0.5, bp_reach_m=300.0,
                bp_reach_extend_m=5000.0, bp_bed_line_radius_m=5.0, bp_bare_brown=15.0)


def read_onto(files, T, shape, bands=1):
    """The rasters ``files`` (first wins) read onto the grid (``T``, ``shape``), averaged; NaN where none covers a cell
    or at their nodata (0 for imagery). Returns (bands, H, W) float32."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    H, W = shape
    res = T.a
    x0, y1 = T.c, T.f
    out = np.full((bands, H, W), np.nan, np.float32)
    for f in files:
        if not Path(f).exists():
            continue
        with rasterio.open(f) as s:
            b = s.bounds
            c0 = max(0, int(np.ceil((b.left - x0) / res - 1e-6)))
            c1 = min(W, int(np.floor((b.right - x0) / res + 1e-6)))
            r0 = max(0, int(np.ceil((y1 - b.top) / res - 1e-6)))
            r1 = min(H, int(np.floor((y1 - b.bottom) / res + 1e-6)))
            if c1 <= c0 or r1 <= r0:
                continue
            win = from_bounds(x0 + c0 * res, y1 - r1 * res, x0 + c1 * res, y1 - r0 * res, s.transform)
            nb = min(bands, s.count)
            v = s.read(list(range(1, nb + 1)), window=win, out_shape=(nb, r1 - r0, c1 - c0),
                       resampling=Resampling.average).astype(np.float32)
            nd = s.nodata
            if nd is not None:
                v[v == nd] = np.nan
            v[v < -1000] = np.nan
            sub = out[:nb, r0:r1, c0:c1]
            free = np.isnan(sub[0]) & np.isfinite(v[0])
            for k in range(nb):
                sub[k][free] = v[k][free]
    return out


def _stations(centres, T, shape, P):
    """Stations every ``bp_station_m`` along the centrelines on the grid: [(x, y, row, col)]."""
    H, W = shape
    res = T.a
    out = []
    for g in centres:
        for d in np.arange(0.0, g.length + 1e-9, P["bp_station_m"]):
            q = g.interpolate(d)
            c, r = int((q.x - T.c) / res), int((T.f - q.y) / res)
            if 0 <= r < H and 0 <= c < W:
                out.append((q.x, q.y, r, c))
    return out


def _fit(nodes, xy, val, sig, reach, ridge_m, plane=True):
    """At each node the value at it of a plane through the stations (``xy``, ``val``) within ``reach`` (Gaussian
    weights, sigma ``sig``; a ridge of ``ridge_m`` on the slopes; ``plane=False``: the weighted mean), and the sum of
    the weights (0 where none is within reach)."""
    from scipy.spatial import cKDTree
    M = cKDTree(nodes).sparse_distance_matrix(cKDTree(xy), reach, output_type="coo_matrix")
    w = np.exp(-0.5 * (M.data / sig) ** 2)
    dx, dy, bb = xy[M.col, 0] - nodes[M.row, 0], xy[M.col, 1] - nodes[M.row, 1], val[M.col]
    S = lambda v: np.bincount(M.row, w * v, minlength=len(nodes))       # noqa: E731
    sw = S(1.0)
    ok = sw > 1e-12
    fit = np.full(len(nodes), np.nan)
    if not ok.any():
        return fit, sw
    if not plane:
        fit[ok] = S(bb)[ok] / sw[ok]
        return fit, sw
    ridge = sw * ridge_m ** 2                           # a lone straight centreline says nothing across it
    A = np.stack([np.stack([sw, S(dx), S(dy)], -1),
                  np.stack([S(dx), S(dx * dx) + ridge, S(dx * dy)], -1),
                  np.stack([S(dy), S(dx * dy), S(dy * dy) + ridge], -1)], -2)
    rhs = np.stack([S(bb), S(dx * bb), S(dy * bb)], -1)
    fit[ok] = np.linalg.solve(A[ok], rhs[ok][..., None])[:, 0, 0]
    return fit, sw


def _bilinear(gb, g, res, H, W, off=0.5):
    """The grid ``gb`` (spacing ``g``, its first node at the top left corner) bilinear onto cells of ``res`` (``off``
    0.5: their centres; 0: their corners)."""
    from scipy.ndimage import map_coordinates
    out = np.full((H, W), np.nan, np.float32)
    cols = (np.arange(W) + off) * res / g
    for r0 in range(0, H, 512):
        rows = (np.arange(r0, min(r0 + 512, H)) + off) * res / g
        R, Cc = np.meshgrid(rows, cols, indexing="ij")
        out[r0:r0 + 512] = map_coordinates(gb, [R, Cc], order=1, mode="nearest")
    return out


def _field(xy, val, T, shape, P, plane=True):
    """Station values ``val`` at ``xy`` onto the grid: on a grid of ``bp_bed_grid_m`` a local plane through the
    stations (Gaussian weights, sigma ``bp_bed_sigma_m``), blended where the stations are few into a broad one (sigma
    ``bp_bed_far_sigma_m`` on a grid of ``bp_bed_far_grid_m``; the nearest station beyond its reach, up to
    ``bp_max_dist_m``), then bilinear onto the cells. The nearest station alone gave wedges of 1 m steps across the
    plain; a weighted mean is biased at the ends of a reach on a slope; switching to the nearest station 3 sigma from
    the stations gave straight steps of metres across the bed (Waitaha, between braided reaches). ``plane=False``:
    weighted means (a quantity without a trend, such as the bed's colour)."""
    from scipy.spatial import cKDTree
    H, W = shape
    res = T.a
    xy, val = np.asarray(xy, float), np.asarray(val, float)

    def nodes_of(g):
        gx = np.arange(T.c, T.c + W * res + g, g)
        gy = np.arange(T.f, T.f - H * res - g, -g)
        GX, GY = np.meshgrid(gx, gy)
        return np.c_[GX.ravel(), GY.ravel()], GX.shape
    gc, sc = P["bp_bed_far_grid_m"], P["bp_bed_far_sigma_m"]
    nc, shc = nodes_of(gc)
    far, swc = _fit(nc, xy, val, sc, 3.0 * sc, P["bp_bed_ridge_m"], plane)
    dn, kn = cKDTree(xy).query(nc, distance_upper_bound=P["bp_max_dist_m"] + gc)
    near = np.where(np.isfinite(dn), val[np.minimum(kn, len(val) - 1)], np.nan)
    far = np.where(swc > 1e-12, far, near).reshape(shc)
    g, sig = P["bp_bed_grid_m"], P["bp_bed_sigma_m"]
    nf, shf = nodes_of(g)
    fine, sw = _fit(nf, xy, val, sig, 4.0 * sig, P["bp_bed_ridge_m"], plane)
    farf = _bilinear(far, gc, g, *shf, off=0.0).ravel()        # the broad plane at the fine nodes
    a = sw / (sw + P["bp_bed_blend_w"])                 # the local plane where stations are near
    gb = np.where(np.isfinite(fine), a * np.nan_to_num(fine) + (1.0 - a) * farf, farf).reshape(shf)
    return _bilinear(gb, g, res, H, W)


def gravel_share(gravel, T, P):
    """The share of the cells within ``bp_bed_radius_m`` (a square) that are ``gravel``."""
    from scipy.ndimage import uniform_filter
    rr = max(1, int(round(P["bp_bed_radius_m"] / T.a)))
    return uniform_filter(gravel.astype(np.float32), size=2 * rr + 1, mode="constant")


def bed_heights(z, T, centres, P, lines=(), gravel=None):
    """The height of each cell above the bed (step 1 of the module docstring): stations on the braided centrelines
    ``centres`` (the ``bp_bed_pct`` percentile within ``bp_bed_radius_m``), and on the other ``lines`` (thalwegs: within
    ``bp_bed_line_radius_m``) where at least ``bp_bed_line_gravel`` of the cells within ``bp_bed_radius_m`` are
    ``gravel`` (bare or water: between braided reaches, in a gorge and on a tributary's own gravel fan, where no braided
    centreline is near); NaN where no station is near enough (``bp_max_dist_m``)."""
    from scipy.spatial import cKDTree
    rc = max(1, int(round(P["bp_bed_radius_m"] / T.a)))
    rl = max(1, int(round(P["bp_bed_line_radius_m"] / T.a)))
    st = [s + (rc, True) for s in _stations(centres, T, z.shape, P)]
    if len(lines) and gravel is not None:          # a thalweg is the bed (40 m on a steep fan was 2-3 m too low)
        share = gravel_share(gravel, T, P)
        st += [s + (rl, False) for s in _stations(lines, T, z.shape, P) if share[s[2], s[3]] >= P["bp_bed_line_gravel"]]
    xy, sb, cen = [], [], []
    for x, y, r, c, rr, on_centre in st:
        w = z[max(r - rr, 0):r + rr + 1, max(c - rr, 0):c + rr + 1]
        v = w[np.isfinite(w)]
        if v.size:
            xy.append((x, y))
            sb.append(float(np.percentile(v, P["bp_bed_pct"])))
            cen.append(on_centre)
    if not xy:
        return np.full(z.shape, np.nan, np.float32)
    xy, bed, cen = np.asarray(xy), np.asarray(sb), np.asarray(cen)
    if cen.any():                      # the centrelines' stations smoothed (a median along a steep thalweg is low at its end)
        tr = cKDTree(xy[cen])
        bed[cen] = [np.median(bed[cen][tr.query_ball_point(p, P["bp_bed_smooth_m"])]) for p in xy[cen]]
    return z - _field(xy, bed, T, z.shape, P)


def bed_colour(v, ok, T, centres, P, pct, cap=np.inf):
    """The colour index ``v`` of the bare bed near each cell: at each station the ``pct`` percentile of ``v`` over the
    cells ``ok`` (low, no canopy) within ``bp_bed_radius_m`` (at least ``bp_bed_exg_min_cells``), as weighted means
    (``_field``; a plane ran off to 10 over pasture), at most ``cap``; 0 where no station has any."""
    rr = max(1, int(round(P["bp_bed_radius_m"] / T.a)))
    xy, sv = [], []
    for x, y, r, c in _stations(centres, T, v.shape, P):
        sl = (slice(max(r - rr, 0), r + rr + 1), slice(max(c - rr, 0), c + rr + 1))
        q = v[sl][ok[sl] & np.isfinite(v[sl])]
        if q.size >= P["bp_bed_exg_min_cells"]:
            xy.append((x, y))
            sv.append(float(np.percentile(q, pct)))
    if not xy:
        return np.zeros(v.shape, np.float32)
    f = _field(np.asarray(xy), np.asarray(sv), T, v.shape, P, plane=False)
    return np.minimum(np.nan_to_num(f, nan=0.0), cap).astype(np.float32)


def bed_greenness(exg, ok, T, centres, P):
    """The excess green of the bare bed near each cell (``bed_colour``: the ``bp_bed_exg_pct`` percentile), at most
    ``bp_bed_exg_max`` (a "braided" reach through pasture does not make pasture bare). The surveys differ: the bare bed
    is 0-4 in the Waitaha's imagery, 4-13 in the Otaki's, 11-13 in the Ashley's (Canterbury 2022) and the banks 10-50."""
    return bed_colour(exg, ok, T, centres, P, P["bp_bed_exg_pct"], P["bp_bed_exg_max"])


def bed_brownness(rgb, ok, T, centres, P):
    """The brownness (red - blue) of the bare bed near each cell (``bed_colour``: the median over the cells ``ok`` that
    are not water: blue less than green; with the channels -14 beside the Waitaha's bare gravel at -1). The bed is grey
    in the Waitaha's imagery, brown in the Otaki's (15); dry and ploughed paddocks at the Waitaha's bed level are 15-25
    (as grey-green as the bed in excess green)."""
    with np.errstate(invalid="ignore"):
        dry = ok & (rgb[2] < rgb[1])
    return bed_colour(rgb[0] - rgb[2], dry, T, centres, P, 50.0)


def is_gravel(rgb, canopy, exg_bed, rb_bed, P):
    """Bare (excess green less than ``bp_bare_exg`` above the bed's, red - blue less than ``bp_bare_brown`` above it)
    or water (blue at least green), with no canopy."""
    with np.errstate(invalid="ignore"):
        bare = (2.0 * rgb[1] - rgb[0] - rgb[2] - exg_bed < P["bp_bare_exg"]) & (rgb[0] - rgb[2] - rb_bed < P["bp_bare_brown"])
        return (bare | (rgb[2] - rgb[1] >= 0)) & (canopy < P["bp_bare_canopy_m"])


def plain_mask(rgb, nir, z, dsm, hab, seeds, road, P, exg_bed=None, rb_bed=None):
    """The braidplain on the grid (steps 2-3 of the module docstring): ``rgb`` (3, H, W) 0-255 (NaN no imagery),
    ``nir`` (H, W) or None, ``seeds`` the cells of the braided centrelines and the LiDAR's braidplain, ``road`` the
    roads, ``exg_bed`` the excess green of the bare bed nearby (``bed_greenness``; 0 if None): the limits on excess
    green are above it; ``rb_bed`` its brownness (``bed_brownness``; None: not used). Returns (plain, core) boolean
    grids."""
    from scipy import ndimage as ndi
    res = P["res"]
    nb = max(1, int(round(P["bp_local_m"] / res))) | 1                 # the neighbourhood (odd, cells)
    with np.errstate(invalid="ignore"):
        exg = np.nan_to_num(2.0 * rgb[1] - rgb[0] - rgb[2], nan=255.0) - (0.0 if exg_bed is None else exg_bed)
        canopy = np.nan_to_num(dsm - z, nan=0.0)
        exg_l = ndi.median_filter(exg, size=nb)                       # gaps in a forest canopy are not gravel
        can_l = ndi.median_filter(canopy, size=nb)
        bare = (exg < P["bp_bare_exg"]) & (canopy < P["bp_bare_canopy_m"]) & (can_l < P["bp_bare_canopy_m"])
        if rb_bed is not None:                         # not a dry or ploughed paddock (brown, over the neighbourhood)
            rb_l = ndi.median_filter(np.nan_to_num(rgb[0] - rgb[2], nan=255.0), size=nb)
            bare &= rb_l - rb_bed < P["bp_bare_brown"]
        if nir is not None:
            ndvi = (nir - rgb[0]) / (nir + rgb[0])
            bare &= ~(ndvi >= P["bp_ndvi"])
        water = (np.nan_to_num(rgb[2] - rgb[1], nan=-1.0) >= 0) & (can_l < P["bp_bare_canopy_m"]) \
            & (hab <= P["bp_water_hab_m"])                 # bluish water on the bed (Waitaha: excess green ~8)
        bare |= water
        low = hab <= P["bp_hab_m"]
        scrub = (can_l < P["bp_veg_canopy_m"]) & (exg_l < P["bp_veg_exg"])  # lupins, not pasture or bush
        if nir is not None:
            scrub &= ~(ndi.median_filter(np.nan_to_num(ndvi, nan=0.0), size=nb) >= P["bp_veg_ndvi"])
        veg = scrub & (hab <= P["bp_veg_hab_m"])
    cand = bare & low & ~road
    ro = max(1, int(round(P["bp_open_m"] / 2.0 / res)))   # thin links (a track, a strip) do not join a patch
    dk = np.hypot(*np.mgrid[-ro:ro + 1, -ro:ro + 1]) <= ro
    body = ndi.binary_opening(cand, structure=dk)
    lab, n = ndi.label(body, structure=np.ones((3, 3), bool))
    if not n:
        return np.zeros_like(cand), np.zeros_like(cand)
    keep = np.unique(lab[seeds & (lab > 0)])
    core = np.isin(lab, keep[keep > 0])
    core = cand & ndi.binary_dilation(core, structure=dk, iterations=2)    # its edges and narrow channels back
    r = max(1, int(round(P["bp_grow_m"] / res)))
    disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r
    grown = ndi.binary_closing(np.pad(core, r), structure=disk)[r:-r, r:-r]
    plain = core | (grown & veg & ~road)
    holes = ndi.binary_fill_holes(plain) & ~plain
    hl, hn = ndi.label(holes)
    if hn:                                         # small holes of low scrub (not pasture, bush or a terrace)
        idx = range(1, hn + 1)
        sizes = ndi.sum(holes, hl, idx) * res * res
        share = ndi.mean(veg, hl, idx)
        ok = (sizes <= P["bp_hole_m2"]) & (share >= P["bp_hole_veg_share"])
        plain |= np.isin(hl, np.flatnonzero(ok) + 1)
    return plain, core


def braided_reach(plain, centres, P):
    """The part of the braidplain ``plain`` beside the braided centrelines ``centres``: within ``bp_max_dist_m`` of
    them, flat at their ends. Lines are absorbed into the plain and joined to the centrelines only here (Waitaha: the
    bare bed runs on below the bridge to the mouth, and between braided reaches, where no braided centreline is; lines
    there were absorbed and jumped up to 1.4 km to a centreline's end)."""
    from shapely.ops import linemerge, unary_union
    P = dict(DEFAULTS, **P)
    centres = [g for g in centres if g is not None and not g.is_empty]
    if plain is None or plain.is_empty or not centres:
        return plain
    m = unary_union(centres)
    m = linemerge(m) if m.geom_type == "MultiLineString" else m
    return plain.intersection(m.buffer(P["bp_max_dist_m"], cap_style="flat"))


def braidplain(centres, lidar_plain, tiles, bundles, P, roads=None, log=print, lines=(), reach_lines=()):
    """(polygon or None, record): the braidplain around the braided centrelines ``centres`` (see the module
    docstring); ``lidar_plain`` the LiDAR's (a polygon or None); the tiles' ``imagery.tif``, ``dem.tif`` and
    ``dsm.tif`` in ``bundles``; ``roads`` a GeoDataFrame (or None); ``lines`` the thalwegs of every line (the bed where
    they run over gravel), ``reach_lines`` the rivers that may be braided (the plain is mapped along them too)."""
    from affine import Affine
    from rasterio.features import rasterize, shapes
    from shapely.geometry import shape as to_shape
    from shapely.ops import unary_union
    P = dict(DEFAULTS, **P)
    rec = dict()
    centres = [g for g in centres if g is not None and not g.is_empty]
    if not P["braidplain"] or not centres:
        return lidar_plain, dict(rec, source="lidar" if lidar_plain is not None else "none")
    res = P["bp_res_m"]
    cu = unary_union(centres)
    whole = cu.buffer(P["bp_max_dist_m"])
    rls = [g for g in reach_lines if g is not None and not g.is_empty]
    if rls:                            # and along the rivers near them (tributaries' gravel, the reach to the mouth)
        ext = unary_union(rls).buffer(P["bp_reach_m"]).intersection(cu.buffer(P["bp_reach_extend_m"]))
        whole = unary_union([whole] + [p for p in getattr(ext, "geoms", [ext]) if p.intersects(whole)])
    B = [Path(bundles) / t for t in tiles]
    polys, cell = [], res * res / 1e4
    tot = dict(core_ha=0.0, low_vegetation_ha=0.0, cells=0, no_imagery=0, bed_exg=[])
    for area in getattr(whole, "geoms", [whole]):                 # each braided reach on its own grid
        cs = [g for g in centres if g.intersects(area)]
        x0, y0, x1, y1 = area.bounds
        x0, y0 = np.floor(x0 / res) * res, np.floor(y0 / res) * res
        x1, y1 = np.ceil(x1 / res) * res, np.ceil(y1 / res) * res
        W, H = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
        T = Affine(res, 0.0, x0, 0.0, -res, y1)
        img = read_onto([b / "imagery.tif" for b in B], T, (H, W), bands=4)
        lp = rasterize([(lidar_plain, 1)], out_shape=(H, W), transform=T) > 0 \
            if lidar_plain is not None and not lidar_plain.is_empty else np.zeros((H, W), bool)
        win = rasterize([(area, 1)], out_shape=(H, W), transform=T) > 0
        noimg = ~np.isfinite(img[0]) & win
        tot["cells"] += int(win.sum())
        tot["no_imagery"] += int(noimg.sum())
        if not np.isfinite(img[0]).any():
            plain = lp
        else:
            z = read_onto([b / "dem.tif" for b in B], T, (H, W))[0]
            dsm = read_onto([b / "dsm.tif" for b in B], T, (H, W))[0]
            nir = img[3] if np.isfinite(img[3]).any() else None
            exg = 2.0 * img[1] - img[0] - img[2]
            canopy = np.nan_to_num(dsm - z, nan=0.0)
            seeds = lp | (rasterize([(g, 1) for g in cs], out_shape=(H, W), transform=T, all_touched=True) > 0)
            hab = bed_heights(z, T, cs, P)
            with np.errstate(invalid="ignore"):
                for it in range(2):           # the bed's colour from the braided reach, then the bed of every line on gravel
                    flat = (hab <= P["bp_water_hab_m"]) & (canopy < P["bp_bare_canopy_m"])
                    eb = bed_greenness(exg, flat, T, cs, P)
                    rbb = bed_brownness(img, flat, T, cs, P)
                    ls = [g for g in lines if g.intersects(area)]
                    if it or not ls:
                        break
                    gravel = is_gravel(img, canopy, eb, rbb, P)
                    hab = bed_heights(z, T, cs, P, ls, gravel)
                    rl = [g for g in reach_lines if g.intersects(area)]
                    if rl:                    # a river on its own gravel (a tributary's fan, below the braided reach)
                        on = rasterize([(g, 1) for g in rl], out_shape=(H, W), transform=T, all_touched=True) > 0
                        seeds |= on & (gravel_share(gravel, T, P) >= P["bp_bed_line_gravel"])
            hab[~win] = np.nan
            road = np.zeros((H, W), bool)
            if roads is not None and len(roads):
                rr = roads[roads.intersects(area)]
                if len(rr):
                    road = rasterize([(g.buffer(P["bp_road_m"]), 1) for g in rr.geometry], out_shape=(H, W),
                                     transform=T) > 0
            plain, core = plain_mask(img[:3], nir, z, dsm, hab, seeds, road, dict(P, res=res), exg_bed=eb,
                                     rb_bed=rbb)
            tot["bed_exg"] += [float(np.median(eb[win]))] if win.any() else []
            tot["core_ha"] += float(core.sum()) * cell
            tot["low_vegetation_ha"] += float((plain & ~core).sum()) * cell
            plain |= noimg & lp                                     # no imagery: the LiDAR's braidplain stands
        polys += [to_shape(g) for g, v in shapes(plain.astype(np.uint8), mask=plain, transform=T) if v == 1]
    if not polys:
        return lidar_plain, dict(rec, source="lidar", reason="no braidplain in the imagery")
    poly = unary_union(polys).buffer(0).simplify(P["bp_simplify_m"])
    parts = [p for p in getattr(poly, "geoms", [poly]) if p.area >= P["bp_min_area_m2"]]
    poly = unary_union(parts) if parts else None
    rec.update(source="imagery", area_ha=round(poly.area / 1e4, 1) if poly is not None else 0.0,
               core_ha=round(tot["core_ha"], 1), low_vegetation_ha=round(tot["low_vegetation_ha"], 1),
               lidar_ha=round(lidar_plain.area / 1e4, 1) if lidar_plain is not None else 0.0,
               no_imagery_share=round(tot["no_imagery"] / max(tot["cells"], 1), 3),
               bed_excess_green=[round(v, 1) for v in tot["bed_exg"]])
    log(f"braidplain: {rec}")
    return poly, rec
