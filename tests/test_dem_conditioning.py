"""The honest and burned DEMs (dem_conditioning; integration plan §8.4, tests 1 and 2) on the synthetic scene."""
import json

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import LineString, box

from terrain_s2 import dem_conditioning as D
from terrain_s2.synthetic import make_scene

NX, NY = 800, 600


@pytest.fixture(scope="module")
def scene():
    return make_scene(nx=NX, ny=NY)


def _stream_xy(sc, xs):
    """Map coordinates of the scene's stream centreline at scene x offsets ``xs``."""
    x0, ytop = sc.transform.c, sc.transform.f
    xs = np.asarray(xs, float)
    return x0 + xs, ytop - NY + 150.0 + 20.0 * np.sin(xs / 60.0)


def _line(sc, xa, xb, n=30):
    x, y = _stream_xy(sc, np.linspace(xa, xb, n))
    return LineString(np.column_stack([x, y]))


def _culvert(sc, width=2.0, cls="culvert", tier="high"):
    xc = sc.truth["culvert"][0] - sc.transform.c
    g = _line(sc, xc + 30, xc - 30)                       # upstream (east, higher bed) -> downstream
    inv = [float(D._sample(sc.z, sc.transform, *p, radius=5.0)[0]) for p in (g.coords[0], g.coords[-1])]
    return gpd.GeoDataFrame(dict(id=["c1"], **{"class": [cls]}, invert_up=[max(inv)], invert_dn=[min(inv)],
                                 channel_width=[width], opening_estimate=[np.nan], on_stopbank=[None],
                                 evidence=[json.dumps(dict(tier=tier))]), geometry=[g], crs=2193)


def _row(S):
    S = S.copy()
    S["tier"] = S.evidence.map(D._tier)
    return next(S.iterrows())[1]


def test_corridor_fraction_and_offset(scene):
    T = scene.transform
    a = (T.c + 100.5, T.f - 300.5)
    line = LineString([a, (a[0] + 20, a[1])])               # west -> east
    rr, cc, s, o = D.corridor(line, 4.0, T, scene.z.shape)
    assert len(rr) > 60
    assert s.min() < 0.05 and s.max() > 0.95
    y = T.f + (rr + 0.5) * T.e
    assert np.all(np.sign(o[np.abs(o) > 0.6]) == np.sign((y - a[1])[np.abs(o) > 0.6]))   # north is left
    assert np.abs(o).max() <= 2.0 + 1.0


def test_culvert_below_min_width_is_structure_only(scene):
    plan, why, w = D.culvert_plan(scene.z, scene.transform, _row(_culvert(scene)), D.DEFAULTS, "none")
    assert plan is None and why == "structure_only" and w == 0.0


def test_culvert_burned_passes_flow_and_never_raises(scene):
    z0, T = scene.z, scene.transform
    S = _culvert(scene)
    row = _row(S)
    P = dict(D.DEFAULTS, burn_min_width_m=0.0)
    assert D.flows_through(z0, T, row.geometry, P) is False      # the embankment blocks the stream
    plan, why, w = D.culvert_plan(z0, T, row, P, "none")
    assert why == "open_channel" and w == 2.0
    z, m = z0.copy(), np.zeros(z0.shape, np.uint8)
    n = D._lower(z, m, *plan, 2)
    assert n > 0
    assert not np.any(z > z0)                                    # never raised
    assert set(np.unique(m)) == {0, 2}
    rr, cc = np.nonzero(m)
    corridor = row.geometry.buffer(1.0 + 0.75)                   # all_touched: cell centres up to ~0.71 m out
    xs, ys = T.c + (cc + 0.5) * T.a, T.f + (rr + 0.5) * T.e
    import shapely
    assert shapely.contains_xy(corridor, xs, ys).all()            # only within the corridor
    assert D.flows_through(z, T, row.geometry, P) is True


def test_flow_check_reversed(scene):
    """A burned culvert whose cutline runs downstream -> upstream passes only in reverse."""
    z0, T = scene.z, scene.transform
    row = _row(_culvert(scene))
    plan, _, _ = D.culvert_plan(z0, T, row, dict(D.DEFAULTS, burn_min_width_m=0.0), "none")
    z, m = z0.copy(), np.zeros(z0.shape, np.uint8)
    D._lower(z, m, *plan, 2)
    assert D.flow_check(z, T, row.geometry, D.DEFAULTS, 2.0) == "yes"
    assert D.flow_check(z, T, LineString(row.geometry.coords[::-1]), D.DEFAULTS, 2.0) == "reversed"
    assert D.flow_check(z0, T, row.geometry, D.DEFAULTS, 2.0) == "no"


def test_culvert_eligibility(scene):
    P = dict(D.DEFAULTS, burn_min_width_m=0.0)
    assert D.eligible(_row(_culvert(scene, tier="low")), P) == "below_tier"
    assert D.eligible(_row(_culvert(scene, cls="unknown")), P) == "class_excluded"
    assert D.eligible(_row(_culvert(scene, cls="recorded", tier=None)), P) is None
    S = _culvert(scene)
    S["channel_class"] = ["drain"]
    assert D.eligible(_row(S), P) == "drain"
    assert D.eligible(_row(S), dict(P, burn_drains=True)) is None
    S = _culvert(scene)
    S["on_stopbank"] = [True]
    assert D.eligible(_row(S), P) == "on_stopbank"
    plan, why, w = D.culvert_plan(scene.z, scene.transform, _row(_culvert(scene)), dict(P, burn_min_width_m=4.0),
                                  "narrow")
    assert why == "narrow" and w == P["narrow_default_m"]


def test_bridge_deck_removed_only_where_present(scene):
    T = scene.transform
    xb = scene.truth["bridge_removed"][0] - T.c
    yr = lambda x: T.f - NY + 430.0 + 15.0 * np.sin(np.asarray(x) / 90.0)   # noqa: E731
    xs = np.linspace(xb + 30, xb - 30, 30)
    g = LineString(np.column_stack([T.c + xs, yr(xs)]))
    S = gpd.GeoDataFrame(dict(**{"class": ["bridge"]}, channel_width=[10.0], evidence=['{"tier": "bridge"}']),
                         geometry=[g], crs=2193)
    row = next(S.iterrows())[1]
    plan, why = D.bridge_plan(scene.z, T, row, D.DEFAULTS)           # the scene's DEM has the deck removed
    assert plan is None and why == "no_deck"
    zd = scene.z.copy()
    X = T.c + (np.arange(NX) + 0.5)
    Y = T.f - (np.arange(NY) + 0.5)
    xr = 400.0 + 10.0 * np.sin((Y - (T.f - NY)) / 200.0) + T.c
    deck = (np.abs(X[None, :] - xr[:, None]) <= 4.0) & (np.abs(Y[:, None] - yr(xb)) < 6.0)
    zd[deck] = np.nanmax(scene.z[deck]) + 3.0
    plan, why = D.bridge_plan(zd, T, row, D.DEFAULTS)
    assert why == "deck_removed"
    z, m = zd.copy(), np.zeros(zd.shape, np.uint8)
    D._lower(z, m, *plan, 1)
    assert not np.any(z > zd)
    assert np.nanmedian(z[deck]) < np.nanmedian(zd[deck]) - 2.0         # the deck is ±6 m, the corridor ±5 m


def test_run_end_to_end(scene, tmp_path):
    T = scene.transform
    bundles, cd = tmp_path / "tiles", tmp_path / "sh"
    (bundles / "t1").mkdir(parents=True)
    cd.mkdir()
    prof = dict(driver="GTiff", height=NY, width=NX, count=1, dtype="float32", crs="EPSG:2193", transform=T,
                nodata=-9999.0)
    with rasterio.open(bundles / "t1" / "dem.tif", "w", **prof) as d:
        d.write(np.where(np.isfinite(scene.z), scene.z, -9999.0).astype(np.float32), 1)
    ext = box(T.c, T.f - NY, T.c + NX, T.f)
    gpd.GeoDataFrame(geometry=[ext], crs=2193).to_file(bundles / "t1" / "aoi.geojson", driver="GeoJSON")
    gpd.GeoDataFrame(dict(tile_id=["t1"]), geometry=[ext], crs=2193).to_file(cd / "catchment.gpkg", layer="tiles")
    net = cd / "network_a.gpkg"
    S = _culvert(scene)
    S["on_stopbank"] = S.on_stopbank.astype(object)
    S.to_file(net, layer="structures")
    gpd.GeoDataFrame(geometry=[ext.buffer(-50)], crs=2193).to_file(net, layer="catchment")
    C = gpd.GeoDataFrame(dict(channel_source=["routed", "routed", "join", "join"], width_m=[2.0, 2.0, np.nan, np.nan]),
                         geometry=[_line(scene, 700, 440), _line(scene, 375, 260), _line(scene, 250, 220),
                                   _line(scene, 170, 130)], crs=2193)
    C.to_file(net, layer="channels")
    s = D.run(cd, bundles, params=dict(clip_buffer_m=None), log=lambda *a: None)
    assert s["flows_raw"] == {"no": 1}
    v = s["variants"]
    assert v["honest"]["raised"] == 0 and v["burned"]["raised"] == 0 and v["burned_narrow"]["raised"] == 0
    assert 2 not in v["honest"]["cells_per_code"]
    assert v["burned"]["burn"] == {"structure_only": 1} and v["burned"]["flows"] == {"no": 1}
    assert v["burned_narrow"]["burn"] == {"narrow": 1} and v["burned_narrow"]["flows"] == {"yes": 1}
    assert s["repairs"] == {"repaired": 1, "too_deep": 1}                     # the mound is 2.2 m
    out = cd / "dem"
    with rasterio.open(out / "dem_honest.tif") as a, rasterio.open(out / "dem_raw.tif") as b:
        assert a.read(1).shape == b.read(1).shape
    got = gpd.read_file(out / "conditioning.gpkg", layer="structures")
    assert got.burn_burned_narrow.tolist() == ["narrow"] and got.flows_burned_narrow.tolist() == ["yes"]
    assert got.end_offset_m.iloc[0] < 5.0                                     # the cutline is on the stream
