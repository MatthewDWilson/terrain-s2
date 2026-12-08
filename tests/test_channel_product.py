"""The channel product (channel_product.py): smoothing at output and cross-section attributes, on synthetic scenes."""
import numpy as np
import pytest
from shapely.geometry import LineString as L, Point

from terrain_s2 import channel_product as CP


def _sampler(zfun):
    return lambda xy: zfun(np.asarray(xy)[:, 0], np.asarray(xy)[:, 1])


def _blocky(x1, slope):
    """A path through 1 m cells along y = slope * x (8-connected steps), as stage A's least-cost paths are drawn."""
    pts, y = [(0.0, 0.0)], 0
    for x in range(1, x1 + 1):
        if round(slope * x) > y:
            y += 1
        pts.append((float(x), float(y)))
    return L(pts)


def test_smoothing_follows_the_channel_and_keeps_ends_and_junctions():
    s = 1 / 3
    dist = lambda x, y: np.abs(y - s * x) / np.hypot(1, s)
    z = _sampler(lambda x, y: np.minimum(dist(x, y), 3.0))       # a V channel along y = x / 3, bed at 0
    main = _blocky(120, s)
    trib_end = main.interpolate(60.3)                             # a tributary meets it part-way, not at a vertex
    trib = L([(trib_end.x - 30, trib_end.y + 30), (trib_end.x, trib_end.y)])
    new, rep = CP.smooth_lines([main, trib], z, dict(CP.DEFAULTS))
    g = new[0]
    assert g.coords[0] == main.coords[0] and g.coords[-1] == main.coords[-1]             # ends exactly
    assert new[1].coords[-1] == trib.coords[-1]
    assert g.distance(Point(trib.coords[-1])) < 1e-6                                     # the junction is shared
    d_raw = np.mean([dist(*main.interpolate(t).coords[0]) for t in np.arange(0, main.length, 0.5)])
    d_new = np.mean([dist(*g.interpolate(t).coords[0]) for t in np.arange(0, g.length, 0.5)])
    assert d_new < 0.5 * d_raw                                                           # nearer the true channel
    assert rep["max_shift_m"] <= 1.0 and rep["fixed_points"] == 1
    true_len = 120 * np.hypot(1, s)                     # the steps make the raw path 8 % too long; smoothing shortens
    assert main.length > 1.07 * true_len and abs(g.length - true_len) < 0.03 * true_len     # it to within 3 %
    assert len(g.coords) < len(main.coords)                                              # simplified


def test_smoothing_stays_in_the_bed_round_a_sharp_bend():
    """A 1 m wide channel turning a right angle between steep banks: smoothing alone cuts the corner onto the bank."""
    def zf(x, y):
        d = np.where(x <= 50, np.abs(y - 50), np.inf)            # east along y = 50 to x = 50, then north along x = 50
        d = np.minimum(d, np.where(y >= 50, np.abs(x - 50), np.inf))
        d = np.minimum(d, np.hypot(x - 50, y - 50))
        return np.clip(d - 0.5, 0, None) * 2.0                   # banks rise 2 m per metre beyond the bed
    raw = L([(0, 50), (50, 50), (50, 100)])
    raw = L([raw.interpolate(t).coords[0] for t in np.arange(0, raw.length + 0.5, 1.0)])
    z = _sampler(zf)
    free = dict(CP.DEFAULTS, smooth_window_m=15.0, smooth_free_m=5.0, smooth_max_shift_m=5.0)
    cut, _ = CP.smooth_lines([raw], z, free)
    kept, rep = CP.smooth_lines([raw], z, dict(CP.DEFAULTS, smooth_window_m=15.0))
    zc = zf(*np.array(cut[0].coords).T)
    zk = zf(*np.array(kept[0].coords).T)
    assert zc.max() > 0.5                                         # without the check the corner is cut onto the bank
    assert zk.max() <= 0.35 and rep["limited_share"] > 0         # with it the line stays in the bed


def _trapezoid(x, y):
    """A channel along y = 0 falling east: bed 10 - 0.001 x, 4 m wide at the bottom, banks 1 m high at 1:1, then a
    flat floodplain."""
    bed = 10.0 - 0.001 * x
    d = np.abs(y)
    return bed + np.clip(d - 2.0, 0.0, 1.0)


def test_attributes_of_a_trapezoidal_channel():
    g = L([(0, 0), (400, 0)])
    a = CP.attributes([g], [np.nan], _sampler(_trapezoid), dict(CP.DEFAULTS))
    assert a["bed_elevation"][0] == pytest.approx(9.8, abs=0.01)
    assert a["bed_start"][0] == pytest.approx(10.0, abs=0.01) and a["bed_end"][0] == pytest.approx(9.6, abs=0.01)
    assert a["bank_elevation"][0] == pytest.approx(10.8, abs=0.05)
    assert not a["hydroflattened"][0] and a["bed_estimate_method"][0] == "cross-section minimum"
    assert a["xs_n"][0] == 80 and a["xs_valid"][0] == 1.0 and a["confidence"][0] > 0.8


def test_attributes_of_a_hydroflattened_river():
    """A 40 m wide river whose surface LINZ flattened at 5.0 m, 2 m banks: wider than the default sections, which
    are widened once."""
    zf = lambda x, y: np.where(np.abs(y) <= 20.0, 5.0, 5.0 + np.clip(np.abs(y) - 20.0, 0.0, 2.0))
    g = L([(0, 0), (300, 0)])
    for w in (np.nan, 40.0):                                     # width unknown, or known
        a = CP.attributes([g], [w], _sampler(zf), dict(CP.DEFAULTS))
        assert a["hydroflattened"][0] and a["bed_estimate_method"][0] == "water surface (hydro-flattened)"
        assert a["flat_width_m"][0] == pytest.approx(41, abs=1) and a["bank_elevation"][0] == pytest.approx(7.0, abs=0.05)
        assert a["bed_elevation"][0] == pytest.approx(5.0) and a["confidence"][0] <= 0.25


def test_a_short_reach_on_flat_ground_is_not_hydroflattened():
    """One section on a flat paddock called 1-3 m reaches hydro-flattened at SH12 and Ashley (8 Dec)."""
    flat = _sampler(lambda x, y: np.full(np.shape(x), 3.0))
    a = CP.attributes([L([(0, 0), (3, 0)]), L([(0, 50), (40, 50)])], [np.nan, np.nan], flat, dict(CP.DEFAULTS))
    assert a["xs_n"][0] == 1 and not a["hydroflattened"][0]
    assert a["xs_n"][1] == 8 and a["hydroflattened"][1]


def test_flat_widths_replace_narrower_widths_on_hydroflattened_reaches():
    w, s = CP.flat_widths([0.0, np.nan, 50.0, 3.0], ["stage B", None, "stage B", "cross-sections"],
                          [True, True, True, False], [40.0, 30.0, 40.0, 25.0])
    assert list(w) == [40.0, 30.0, 50.0, 3.0]
    assert list(s) == ["flat water surface", "flat water surface", "stage B", "cross-sections"]


def test_bank_is_never_below_the_bed_on_a_sloping_reach():
    """Banks only on the lower half of a steep reach (a V valley above): medians of banks and of beds over different
    sections would put the bank below the bed (as on 157 of SH12's reaches, 8 Dec)."""
    def zf(x, y):
        bed = 10.0 - 0.01 * x
        v = bed + 0.2 * np.abs(y)                                 # upper half: a valley side, no bank top
        t = bed + np.clip(np.abs(y) - 2.0, 0.0, 1.0)              # lower half: 1 m banks, a floodplain beyond
        return np.where(x < 200, v, t)
    a = CP.attributes([L([(0, 0), (400, 0)])], [np.nan], _sampler(zf), dict(CP.DEFAULTS))
    assert a["bank_height_m"][0] == pytest.approx(1.0, abs=0.05)
    assert a["bank_elevation"][0] == pytest.approx(a["bed_elevation"][0] + 1.0, abs=0.05)


def test_a_valley_side_is_not_a_bank():
    zf = lambda x, y: 10.0 + 0.2 * np.abs(y)                     # a V valley, still rising at the sections' ends
    a = CP.attributes([L([(0, 0), (100, 0)])], [np.nan], _sampler(zf), dict(CP.DEFAULTS))
    assert np.isnan(a["bank_elevation"][0]) and a["bed_elevation"][0] == pytest.approx(10.0, abs=0.11)
    assert a["confidence"][0] == pytest.approx(0.5)


def test_dem_sampler_reads_the_core_holding_each_point(tmp_path):
    from affine import Affine
    from shapely.geometry import box
    from terrain_s2 import dataio
    cores = {}
    for k, x0 in enumerate((0, 100)):
        b = tmp_path / f"T{k}"
        b.mkdir()
        T = Affine(1, 0, x0 - 10, 0, -1, 110)
        dataio.write_stack(b / "dem.tif", {"z": np.full((120, 120), float(k + 1), np.float32)}, T, "EPSG:2193")
        cores[f"T{k}"] = box(x0, 0, x0 + 100, 100)
    s = CP.DemSampler(["T0", "T1"], cores, tmp_path)
    z = s(np.array([[50, 50], [150, 50], [99.5, 10], [250, 50]]))
    assert list(z[:3]) == [1.0, 2.0, 1.0] and np.isnan(z[3])


def test_stage_a_writes_the_channel_product(tmp_path):
    import geopandas as gpd
    import test_routed_network as T
    from terrain_s2 import routed_network as RN
    t1 = [T._reach(L([(300, 500), (600, 500)]))]
    t2 = [T._reach(L([(1200, 500), (1985, 500)]))]
    T._tile(tmp_path, "T1", 0, t1)
    T._tile(tmp_path, "T2", 1000, t2, coast=L([(1990, 0), (1990, 1000)]))
    cd = T._catchment(tmp_path)
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None, params=dict(xs_layer=True))
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    R = gpd.read_file(cd / "network_a.gpkg", layer="channels_raw")
    XS = gpd.read_file(cd / "network_a.gpkg", layer="cross_sections")
    assert {"bed_elevation", "bank_elevation", "hydroflattened", "bed_estimate_method", "confidence"} <= set(N.columns)
    assert sorted(R.reach_id) == sorted(N.reach_id) and set(XS.reach_id) <= set(N.reach_id)
    assert s["smoothing"]["channels"]["max_shift_m"] <= 1.0 and s["attributes"]["xs_valid_median"] > 0.9
    valley = N[N.geometry.apply(lambda g: abs(g.centroid.y - 500) < 10) & (N.length > 50)]
    assert (valley.bed_estimate_method == "cross-section minimum").all() and valley.bed_elevation.notna().all()
