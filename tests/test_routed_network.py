"""Stage A (routed_network, version 3): one outlet where the main OSM waterway leaves the catchment, the network routed
from it on a conditioned coarse DEM; mapped lines always represented; detected reaches added by evidence; routed paths
without evidence only as flow paths; heads where the evidence ends; classes in order; crossings; widths and depths."""
import json

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import LineString as L
from shapely.geometry import box

from terrain_s2 import dataio
from terrain_s2 import routed_network as RN

B = 60


def _reach(g, cls="stream", src="physics"):
    return dict(geometry=g, width_m=4.0, incision_m=0.8, **{"class": cls}, river=False, channel_source=src,
                osm_waterway=None, p_stream=0.8)


def _tile(root, name, x0, reaches, crossings=None, roads=None, coast=None, prob_boxes=(), waterways=None,
          embankments=((700.0, 3.0), (1500.0, 3.0)), dip=None):
    import rasterio
    run, b = root / "runs" / name, root / "tiles" / name
    run.mkdir(parents=True)
    b.mkdir(parents=True)
    gpd.GeoDataFrame(geometry=[box(x0, 0, x0 + 1000, 1000)], crs=2193).to_file(b / "aoi.geojson")
    n = 1000 + 2 * B
    T = Affine(1, 0, x0 - B, 0, -1, 1000 + B)
    xs = x0 - B + np.arange(n) + 0.5
    ys = 1000 + B - np.arange(n) - 0.5
    X, Y = np.meshgrid(xs, ys)
    z = 20.0 - X / 100.0 + 0.02 * np.abs(Y - 500.0)               # a valley along y = 500, falling east
    for e in embankments:                                         # road embankments across it (3 m high by default)
        xr, hgt = e[0], e[1]
        bank = np.abs(X - xr) <= (e[2] if len(e) > 2 else 5.0)
        if dip is not None and dip[0] == xr:                      # (x, y, half-length, height): a lower stretch
            low = bank & (np.abs(Y - dip[1]) <= dip[2])
            z = np.where(low, z + dip[3], np.where(bank, z + hgt, z))
        else:
            z = np.where(bank, z + hgt, z)
    dataio.write_stack(b / "dem.tif", {"z": z.astype(np.float32)}, T, "EPSG:2193")
    p = np.zeros((n, n), np.uint8)
    for (bx0, by0, bx1, by1) in prob_boxes:
        p[(Y >= by0) & (Y <= by1) & (X >= bx0) & (X <= bx1)] = 230
    with rasterio.open(run / "channel_prob.tif", "w", driver="GTiff", height=n, width=n, count=1, dtype="uint8",
                       crs="EPSG:2193", transform=T, nodata=255) as f:
        f.write(p, 1)
    g = gpd.GeoDataFrame(reaches, geometry="geometry", crs=2193)
    g.to_file(run / "network_b.gpkg", layer="channels", driver="GPKG")
    g.to_file(run / "network.gpkg", layer="channels", driver="GPKG")
    if crossings is not None:
        crossings.to_file(run / "network.gpkg", layer="crossings", driver="GPKG")
    if roads is not None:
        roads.to_file(b / "roads.gpkg", layer="roads", driver="GPKG")
    if coast is not None:
        gpd.GeoDataFrame(geometry=[coast], crs=2193).to_file(b / "context.gpkg", layer="osm_coastline", driver="GPKG")
    if waterways is not None:
        waterways.to_file(b / "context.gpkg", layer="osm_waterways", driver="GPKG")


def _catchment(root):
    cd = root / "catchments" / "t"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c1"]), geometry=[box(0, 0, 1990, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000)],
                     crs=2193).to_file(cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    return cd


class _ConstModel:
    """A stand-in class model: the same probability of stream for every reach."""
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.c_[np.full(len(X), 1 - self.p), np.full(len(X), self.p)]


def _class_model(tmp_path, p):
    import pickle
    from terrain_s2.ml import channel_class as CC
    f = tmp_path / f"class_{p}.pkl"
    with open(f, "wb") as h:
        pickle.dump(dict(model=_ConstModel(p), features=list(CC.FEATURES), t_stream=0.8, t_drain=0.2), h)
    return f


@pytest.mark.parametrize("p,expect", [(0.5, "flow path"), (0.1, "drain")])
def test_stage_a_class_model(tmp_path, p, expect):
    # the valley's channel is an OSM river; the side drain is detected and joined: its class is the model's, and
    # undecided (0.5, between the thresholds) leaves it flow path
    roads = gpd.GeoDataFrame(geometry=[L([(700, 0), (700, 1000)]), L([(1500, 0), (1500, 1000)])], crs=2193)
    culvert = gpd.GeoDataFrame(dict(tier=["high"], p_structure=[0.9]), geometry=[L([(1500, 490), (1500, 510)])],
                               crs=2193)
    t1 = [_reach(L([(300, 500), (694, 500)])), _reach(L([(706, 500), (1000, 500)])),
          _reach(L([(800, 600), (800, 545)]), cls="stream")]
    t2 = [_reach(L([(1000, 500), (1494, 500)])), _reach(L([(1506, 500), (1985, 500)]))]
    river = gpd.GeoDataFrame(dict(waterway=["river"], name=["Test River"]), geometry=[L([(100, 503), (1995, 503)])],
                             crs=2193)
    _tile(tmp_path, "T1", 0, t1, roads=roads, prob_boxes=[(797, 500, 803, 545)], waterways=river)
    _tile(tmp_path, "T2", 1000, t2, crossings=culvert, roads=roads, coast=L([(1990, 0), (1990, 1000)]), waterways=river)
    cd = _catchment(tmp_path)
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None,
                         params=dict(class_model=str(_class_model(tmp_path, p))))
    assert s["class_model"]["default"] == "flow path" and s["class_model"]["t_stream"] == 0.8
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    det = N[N.channel_source == "detected"]
    assert len(det) and set(det.class_v2) == {expect}
    valley = N[(N.channel_source == "routed") & N.geometry.apply(lambda g: abs(g.centroid.y - 500) < 10)]
    assert set(valley.class_v2) <= {"river"}                                    # OSM's river wins


def test_stage_a_v2_routes_one_network_to_the_coast(tmp_path):
    roads = gpd.GeoDataFrame(geometry=[L([(700, 0), (700, 1000)]), L([(1500, 0), (1500, 1000)])], crs=2193)
    culvert = gpd.GeoDataFrame(dict(tier=["high"], p_structure=[0.9]), geometry=[L([(1500, 490), (1500, 510)])],
                               crs=2193)
    t1 = [_reach(L([(300, 500), (694, 500)])), _reach(L([(706, 500), (1000, 500)])),
          _reach(L([(800, 600), (800, 545)]), cls="drain"),           # a small drain 45 m short of the stream
          _reach(L([(100, 950), (300, 950)]), cls="drain")]           # a drain far up the slope
    t2 = [_reach(L([(1000, 500), (1494, 500)])), _reach(L([(1506, 500), (1985, 500)]))]
    river = gpd.GeoDataFrame(dict(waterway=["river"], name=["Test River"]), geometry=[L([(100, 503), (1995, 503)])],
                             crs=2193)
    _tile(tmp_path, "T1", 0, t1, roads=roads, prob_boxes=[(797, 500, 803, 545)], waterways=river)
    _tile(tmp_path, "T2", 1000, t2, crossings=culvert, roads=roads, coast=L([(1990, 0), (1990, 1000)]), waterways=river)
    cd = _catchment(tmp_path)
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None,
                         trace_points=[(1500.0, 500.0), (700.0, 500.0)])
    o = s["outlet"]["chosen"]
    assert o["method"] in ("osm", "lidar") and o["waterway"] == "Test River" and o["x"] > 1950 and abs(o["y"] - 500) < 10
    off = s["offsets"]
    assert off["stage_b"]["median_m"] < 1.0 and s["mapped"]["covered"] > 0.97 and s["version"] == 4
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    routed = N[N.channel_source == "routed"]
    from shapely import union_all
    u = union_all(routed.geometry.to_numpy())
    assert u.distance(gpd.points_from_xy([1900], [500])[0]) < 6 and u.distance(gpd.points_from_xy([400], [500])[0]) < 6
    assert all(g.coords[0][0] <= g.coords[-1][0] + 1 for g in routed.geometry if g.length > 50)   # drawn to the east
    assert u.distance(gpd.points_from_xy([30], [500])[0]) > 50                                  # the head is trimmed
    valley = routed[routed.geometry.apply(lambda g: abs(g.centroid.y - 500) < 10)]
    assert set(valley.class_v2) <= {"stream", "river"}                         # the valley's channel
    X = gpd.read_file(cd / "network_a.gpkg", layer="crossings")
    at_culvert = X[(X.geometry.x - 1500).abs() < 10]
    at_road = X[(X.geometry.x - 700).abs() < 10]
    assert len(at_culvert) >= 1 and at_culvert.p_structure.max() == pytest.approx(0.9)
    assert len(at_road) >= 1 and at_road.needs_structure.all()                   # no candidate explains it
    assert s["detected"]["joined"] >= 1 and (N.channel_source == "detected").any() and (N.channel_source == "join").any()
    assert N.width_m.notna().all() and set(N.width_source) <= {"stage B", "cross-sections"}
    J = gpd.read_file(cd / "network_a.gpkg", layer="joins")
    assert (J.reason == "no_network_near").any() and (J.p_join.max() >= 0.5)
    tr = s["trace"]
    assert tr[0]["crossings"]["distance_m"] < 10 and tr[0]["candidates"]["p_structure"] == pytest.approx(0.9)
    assert (cd / "dem_routed.tif").exists() and json.loads((cd / "stage_a.json").read_text())["tiles"] == 2


def test_classes_are_consistent_downstream():
    geoms = [L([(0, 0), (100, 0)]), L([(0, 100), (100, 0)]), L([(100, 0), (200, 0)])]
    S = gpd.GeoDataFrame(dict(idx=[1, 2, 3], idx_ds=[3, 3, 99], upa_m2=[1e4, 2e4, 5e4]), geometry=geoms, crs=2193)
    R = gpd.GeoDataFrame({"class": ["stream", "drain", "drain"]}, geometry=geoms, crs=2193)
    cls, src = RN.classes(S, R, None, None, RN.DEFAULTS)
    assert cls == ["stream", "drain", "stream"] and src[2] == "below a stream"


def test_point_probability_and_trim():
    P = dict(RN.DEFAULTS)
    assert RN.point_p(np.array([0.0]), np.array([1e5]), P)[0] == pytest.approx(0.5)
    assert RN.point_p(np.array([0.9]), np.array([10.0]), P)[0] > 0.9
    g = L([(0, 0), (100, 0)])
    d = np.linspace(0, 100, 51)
    e = np.where(d >= 40, 1.0, 0.0)
    t = RN.trim_head(g, (d, e, np.full(51, 10.0)), P)
    assert t is not None and 25 < t.coords[0][0] < 45
    assert RN.trim_head(g, (d, np.zeros(51), np.full(51, 10.0)), P) is None


def test_join_probability_counts_a_short_gap():
    P = dict(RN.DEFAULTS)
    assert np.exp(-2.5 / P["gap_scale_m"]) > 0.7 and np.exp(-40 / P["gap_scale_m"]) < 0.02


def test_osm_outlet_prefers_the_main_waterway_inside_and_its_lowest_exit():
    cat = box(0, 0, 1000, 1000)
    T5 = Affine(5, 0, -10, 0, -5, 1010)
    xs = -10 + 5 * np.arange(204) + 2.5
    z5 = np.tile(20.0 - xs / 100.0, (204, 1)).astype(np.float32)        # falling east
    W = gpd.GeoDataFrame(dict(waterway=["stream", "river"], name=["Inner Creek", "Edge River"]),
                         geometry=[L([(100, 500), (1050, 500)]),          # a stream across the catchment
                                   L([(-50, 990), (1050, 1010)])],        # a river hugging the boundary, mostly outside
                         crs=2193)
    xy, rec = RN.osm_outlet(cat, W, [], z5, T5, RN.DEFAULTS)
    assert rec["waterway"] == "Inner Creek" and xy[0] == pytest.approx(1000.0) and xy[1] == pytest.approx(500.0)
    xy2, rec2 = RN.osm_outlet(cat, W.iloc[0:0], [], z5, T5, RN.DEFAULTS)
    assert xy2 is None and "no OSM" in rec2["reason"]


def test_catchment_by_id(tmp_path):
    from terrain_s2 import catchments
    f = tmp_path / "c.gpkg"
    gpd.GeoDataFrame(dict(catch_id=[1373, 1589]), geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)], crs=2193).to_file(f)
    assert catchments.by_id(1589, f).geometry.bounds[0] == 10
    assert catchments.by_id(1, f, field="fid").catchment_id == "1373"          # GeoPackage feature ids start at 1
    assert catchments.by_id(9999, f) is None


def test_flow_paths_heads_and_mapped_lines(tmp_path):
    """No OSM river: detected channel from x 300 to 600 and from 1200 to the coast; between them the routed path has
    no evidence (a flow path); above 300 the head is trimmed; an OSM drain on the slope is always represented."""
    t1 = [_reach(L([(300, 500), (600, 500)]))]
    t2 = [_reach(L([(1200, 500), (1985, 500)]))]
    drain = gpd.GeoDataFrame(dict(waterway=["drain"], name=[None]), geometry=[L([(1300, 900), (1300, 760)])], crs=2193)
    _tile(tmp_path, "T1", 0, t1)
    _tile(tmp_path, "T2", 1000, t2, coast=L([(1990, 0), (1990, 1000)]), waterways=drain)
    cd = _catchment(tmp_path)
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None)
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    fp = N[N.class_v2 == "flow path"]
    assert len(fp) and all(abs(g.centroid.y - 500) < 10 and 550 < g.centroid.x < 1250 for g in fp.geometry)
    ch = N[(N.class_v2 != "flow path") & N.geometry.apply(lambda g: abs(g.centroid.y - 500) < 10)]
    assert ch.geometry.bounds.minx.min() > 250                                   # the head ends near the evidence
    assert s["mapped"]["covered"] > 0.97 and s["class_km"]["flow path"] > 0.4
    from shapely import union_all
    assert union_all(N.geometry.to_numpy()).distance(L([(1300, 880), (1300, 780)])) < 6     # the OSM drain is there


def test_a_flow_path_along_a_mapped_channel_takes_its_class():
    """The Avon in town (11 Dec): routed pieces with no evidence within evid_dist_m, but with the OSM river along them
    (matching), are the river, not flow paths; OSM wins over council; a flow path with no mapped line stays."""
    import pandas as pd
    N = pd.DataFrame(dict(class_v2=["flow path", "flow path", "flow path", "stream"],
                          class_source=["no class evidence"] * 3 + ["osm"],
                          channel_source=["flow path", "flow path", "flow path", "routed"],
                          channel=[False, False, False, True]))
    osm = pd.DataFrame(dict(mapped_class=["river"]))
    council = pd.DataFrame(dict(mapped_class=["drain"]))
    sh = dict(osm=(np.array([0.83, 0.0, 0.2, 1.0]), np.array([0, -1, 0, 0])),
              council=(np.array([0.9, 0.7, 0.0, 0.0]), np.array([0, 0, -1, -1])))
    out = RN.mapped_class_along(N, sh, dict(osm=osm, council=council))
    assert list(out["class_v2"]) == ["river", "drain", "flow path", "stream"]
    assert list(out["class_source"][:2]) == ["osm along", "council along"]
    assert list(out["channel_source"]) == ["routed", "routed", "flow path", "routed"] and out["channel"][0] is True


def test_catchment_id_field_ignores_case(tmp_path):
    from terrain_s2 import catchments
    f = tmp_path / "c.gpkg"
    gpd.GeoDataFrame(dict(Catch_ID=[1589, 1373]), geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)], crs=2193).to_file(f)
    r = catchments.by_id(1589, f)
    assert r.geometry.bounds[0] == 0 and r.id_field == "Catch_ID" and catchments.by_id(2, f, field="fid").catchment_id == "1373"


def test_widths_from_reaches_edge_cases():
    """Reaches without a width, or only touching the line, carry no weight (the 655 run of 30 Oct stopped on weights
    summing to zero)."""
    line = L([(0, 0), (100, 0)])
    R = gpd.GeoDataFrame(dict(width_m=[np.nan, 4.0, 2.0], incision_m=[0.5, np.nan, 0.6]),
                         geometry=[L([(0, 1), (100, 1)]),          # along it, width unknown
                                   L([(100, 0), (100, 50)]),       # touches its end only: no length along it
                                   L([(0, -1), (60, -1)])],        # along 60 % of it
                         crs=2193)
    w, d = RN.widths_from_reaches([line, L([(0, 500), (10, 500)])], R)
    assert w[0] == pytest.approx(2.0, abs=0.15) and d[0] == pytest.approx(0.6) and np.isnan(w[1])   # 3 m of the end one
    w2, _ = RN.widths_from_reaches([line], R.iloc[:2])                # only the unknown and the touching one
    assert np.isnan(w2[0])


def test_stage_a_with_missing_widths(tmp_path):
    """The whole of stage A when stage B's reaches lack widths (cross-sections take over)."""
    t1 = [dict(_reach(L([(300, 500), (1000, 500)])), width_m=np.nan, incision_m=np.nan)]
    t2 = [dict(_reach(L([(1000, 500), (1985, 500)])), width_m=np.nan)]
    _tile(tmp_path, "T1", 0, t1)
    _tile(tmp_path, "T2", 1000, t2, coast=L([(1990, 0), (1990, 1000)]))
    cd = _catchment(tmp_path)
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None)
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    assert (N.width_source == "cross-sections").all() and s["network_km"] > 1.0
    assert N.depth_m.dropna().between(0, 5).all()


def test_a_probable_culvert_under_a_high_embankment_is_crossed(tmp_path):
    """Like SH12's main culvert (23 Nov): a 10 m embankment, 40 m wide, with the culvert's candidate (p 0.65) at the
    stream, and 100 m along the road a 4 m stretch with another candidate (p 0.75). The stream crosses through its own
    culvert, its cut rebuilt across the road (stage C writes candidates as points) and cut to the bed, not at the other
    candidate. (The scene cannot show SH12's miss, the breaching here cutting the valley's path anyway; stage A on a
    clip of SH12's real data did: the network crossed 132 m away, at the river bridge, and through the culvert, 0.9 m
    from it, once the cuts were rebuilt, 24 Nov.)"""
    roads = gpd.GeoDataFrame(geometry=[L([(700, 0), (700, 1000)]), L([(1500, 0), (1500, 1000)])], crs=2193)
    from shapely.geometry import Point
    culvert = gpd.GeoDataFrame(dict(tier=["medium", "high"], p_structure=[0.65, 0.75], gap_m=[40.0, 40.0]),
                               geometry=[Point(1500, 500), Point(1500, 600)], crs=2193)   # points, as stage C writes
    t1 = [_reach(L([(300, 500), (694, 500)])), _reach(L([(706, 500), (1000, 500)]))]
    t2 = [_reach(L([(1000, 500), (1476, 500)])), _reach(L([(1524, 500), (1985, 500)]))]
    emb = ((700.0, 3.0), (1500.0, 10.0, 20.0))                    # 10 m high, 40 m wide at the base
    _tile(tmp_path, "T1", 0, t1, roads=roads, embankments=emb, dip=(1500.0, 600.0, 15.0, 4.0))
    _tile(tmp_path, "T2", 1000, t2, crossings=culvert, roads=roads, coast=L([(1990, 0), (1990, 1000)]),
          embankments=emb, dip=(1500.0, 600.0, 15.0, 4.0))
    cd = _catchment(tmp_path)
    RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None)
    X = gpd.read_file(cd / "network_a.gpkg", layer="crossings")
    at_road = X[(X.geometry.x - 1500).abs() < 10]
    assert len(at_road) and (at_road.geometry.y - 500).abs().min() < 10          # through the culvert
    assert not ((at_road.geometry.y - 600).abs() < 20).any()                      # not at the other candidate
    assert at_road.p_structure.max() == pytest.approx(0.65)


def test_clip_point(tmp_path, monkeypatch):
    """scripts/clip_point.py: every layer and raster around a point, for diagnosing one place."""
    import importlib.util
    import sys
    from pathlib import Path

    import pyogrio
    roads = gpd.GeoDataFrame(geometry=[L([(1500, 0), (1500, 1000)])], crs=2193)
    culvert = gpd.GeoDataFrame(dict(tier=["high"], p_structure=[0.9]), geometry=[L([(1494, 500), (1506, 500)])], crs=2193)
    _tile(tmp_path, "T1", 0, [_reach(L([(300, 500), (1000, 500)]))], roads=roads)
    _tile(tmp_path, "T2", 1000, [_reach(L([(1000, 500), (1985, 500)]))], crossings=culvert, roads=roads,
          coast=L([(1990, 0), (1990, 1000)]))
    cd = _catchment(tmp_path)
    RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", log=lambda m: None)
    spec = importlib.util.spec_from_file_location("cp", Path(__file__).resolve().parents[1] / "scripts" / "clip_point.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    monkeypatch.setattr(sys, "argv", ["clip_point.py", "--catchment", str(cd), "--runs", str(tmp_path / "runs"),
                                      "--bundles", str(tmp_path / "tiles"), "--xy", "1500", "500", "--radius", "100"])
    cp.main()
    out = cd / "clip_1500_500"
    names = {n for n, _ in pyogrio.list_layers(out / "layers.gpkg")}
    assert {"c_crossings", "b_channels", "roads", "a_channels", "a_crossings"} <= names
    import rasterio
    for f in ("dem.tif", "channel_prob.tif", "dem_routed.tif"):
        with rasterio.open(out / f) as s:
            assert s.width > 0 and abs(s.bounds.left - 1400) <= 5


def test_cutlines_rebuilt_across_the_road():
    """Point candidates (as stage C writes them) get a cut across the nearest road, gap_m / 2 + 10 m either side."""
    from shapely.geometry import Point
    road = gpd.GeoDataFrame(geometry=[L([(0, 0), (100, 100)])], crs=2193)          # a road at 45 degrees
    cr = gpd.GeoDataFrame(dict(p_structure=[0.65, 0.3, 0.9, 0.9, np.nan], gap_m=[32.0, 32.0, np.nan, 20.0, 10.0],
                               tier=["medium", "medium", "high", "high", "recorded"]),
                          geometry=[Point(50, 50), Point(20, 20), Point(70, 72), Point(50, 300), Point(30, 30)],
                          crs=2193)
    cuts = RN.cutlines(cr, road, RN.DEFAULTS)
    assert len(cuts) == 3                                    # the improbable one and the one far from a road left out
    g, p = cuts[0]
    assert p == pytest.approx(0.65) and g.length == pytest.approx(52.0)
    (x0, y0), (x1, y1) = g.coords
    assert abs((x1 - x0) * 1 + (y1 - y0) * 1) < 1e-6        # perpendicular to the road
    assert cuts[1][0].length == pytest.approx(50.0) and cuts[2][1] == 1.0   # unknown gap: 15 m + 10; recorded: certain
    line = gpd.GeoDataFrame(dict(p_structure=[0.8]), geometry=[L([(0, 10), (10, 0)])], crs=2193)
    assert RN.cutlines(line, None, RN.DEFAULTS)[0][0].equals(line.geometry.iloc[0])


def test_cuts_across_tracks_and_embankments(tmp_path):
    """Beside the Ōtaki (11 Dec): a probable culvert through an embankment with a farm track on it, no road near. The
    tile's tracks and LINZ embankments orient its cut; a candidate near nothing still gets none."""
    from shapely.geometry import Point
    b = tmp_path / "tiles" / "T1"
    b.mkdir(parents=True)
    gpd.GeoDataFrame(dict(source=["linz_tracks"]), geometry=[L([(0, 100), (200, 100)])], crs=2193).to_file(
        b / "context.gpkg", layer="tracks", driver="GPKG")
    gpd.GeoDataFrame(dict(source=["linz_embankments"]), geometry=[L([(0, 300), (200, 300)]).buffer(3)],
                     crs=2193).to_file(b / "context.gpkg", layer="embankments", driver="GPKG")
    cores = dict(T1=box(0, 0, 1000, 1000))
    roads = gpd.GeoDataFrame(geometry=[L([(900, 0), (900, 1000)])], crs=2193)
    ways = RN.cut_ways(roads, ["T1"], tmp_path / "tiles", cores)
    assert len(ways) == 3
    cr = gpd.GeoDataFrame(dict(p_structure=[0.89, 0.8, 0.9], gap_m=[14.0, 10.0, 10.0]),
                          geometry=[Point(100, 104), Point(50, 301), Point(500, 500)], crs=2193)
    assert len(RN.cutlines(cr, roads, RN.DEFAULTS)) == 0                 # roads alone: no cut
    cuts = RN.cutlines(cr, ways, RN.DEFAULTS)
    assert len(cuts) == 2
    (x0, y0), (x1, y1) = cuts[0][0].coords
    assert abs(x1 - x0) < 1e-6 and abs(y1 - y0) == pytest.approx(34.0)  # square to the track, 14 / 2 + 10 either side


def _tile_z(root, name, x0, zfun, reaches, waterways=None, coast=None, roads=None):
    """A tile with a DEM from zfun(X, Y) (1 m, the core 1000 x 1000 m from x0 plus a 60 m buffer)."""
    import rasterio
    run, b = root / "runs" / name, root / "tiles" / name
    run.mkdir(parents=True)
    b.mkdir(parents=True)
    gpd.GeoDataFrame(geometry=[box(x0, 0, x0 + 1000, 1000)], crs=2193).to_file(b / "aoi.geojson")
    n = 1000 + 2 * B
    T = Affine(1, 0, x0 - B, 0, -1, 1000 + B)
    X, Y = np.meshgrid(x0 - B + np.arange(n) + 0.5, 1000 + B - np.arange(n) - 0.5)
    dataio.write_stack(b / "dem.tif", {"z": zfun(X, Y).astype(np.float32)}, T, "EPSG:2193")
    with rasterio.open(run / "channel_prob.tif", "w", driver="GTiff", height=n, width=n, count=1, dtype="uint8",
                       crs="EPSG:2193", transform=T, nodata=255) as f:
        f.write(np.zeros((n, n), np.uint8), 1)
    g = gpd.GeoDataFrame(reaches, geometry="geometry", crs=2193) if reaches else \
        gpd.GeoDataFrame(dict(channel_source=["physics"]), geometry=[L([(x0 + 1, 999), (x0 + 2, 999)])], crs=2193)
    g.to_file(run / "network_b.gpkg", layer="channels", driver="GPKG")
    g.to_file(run / "network.gpkg", layer="channels", driver="GPKG")
    if waterways is not None:
        waterways.to_file(b / "context.gpkg", layer="osm_waterways", driver="GPKG")
    if coast is not None:
        gpd.GeoDataFrame(geometry=[coast], crs=2193).to_file(b / "context.gpkg", layer="osm_coastline", driver="GPKG")
    if roads is not None:
        roads.to_file(b / "roads.gpkg", layer="roads", driver="GPKG")


def _estuary_z(X, Y):
    """Land falling east to tidal flats at -2.5 m beyond x 1950; a main valley at y 500, a side valley at y 850 that
    turns south past x 1800 (MfE's boundary) to join it at x 1900; divides on the catchment's other edges."""
    yc2 = np.where(X < 1800, 850.0, np.clip(850.0 - (X - 1800) * 3.3, 520, 850))
    v = 0.004 * np.minimum(np.abs(Y - 500), np.abs(Y - yc2))
    z = 4.0 - X * 0.002 + v
    z = np.where(Y < 0, 4.0 - X * 0.002 + 0.004 * 500 + 0.01 * Y, z)            # divides: falling outwards
    z = np.where(Y > 1000, 4.0 - X * 0.002 + 0.004 * 150 - 0.01 * (Y - 1000), z)
    z = np.where(X < 0, 4.0 + v + 0.01 * X, z)
    return np.where(X > 1950, -2.5 + 0.001 * np.abs(Y - 500), z)


def test_stage_a_v4_catchment_from_the_lidar(tmp_path):
    """Like SH12 (3 Dec): MfE's boundary (x 1800) cuts a side channel that joins the main channel just outside it.
    The outlet moves down the channel to the flats, the catchment follows the LiDAR, and the side channel reaches the
    outlet through its real junction."""
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["Test River"]), geometry=[L([(50, 500), (2150, 500)])],
                            crs=2193)
    t1 = [_reach(L([(50, 500), (1000, 500)])), _reach(L([(300, 850), (1000, 850)]))]
    t2 = [_reach(L([(1000, 500), (1950, 500)])), _reach(L([(1000, 850), (1800, 850), (1900, 520)]))]
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, [])):
        _tile_z(tmp_path, name, x0, _estuary_z, r, waterways=main,
                coast=L([(2190, 0), (2190, 1000)]) if name == "T3" else None)
    cd = tmp_path / "catchments" / "est"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                                  box(2000, 0, 3000, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0),
                         log=lambda m: None)
    c = s["catchment_area"]
    assert c["source"] == "lidar" and c["extend_m"] > 100 and c["outlet_x"] > 1930, c
    assert c["z_ref"] > 0 and c["z_target"] == pytest.approx(c["z_ref"] - 2.0) and c["iou"] > 0.7
    assert s["outlet"]["chosen"]["method"] == "lidar" and s["outlet"]["chosen"]["x"] > 1930
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    from shapely import union_all
    from shapely.geometry import Point
    u = union_all(N[N.class_v2 != "flow path"].geometry.to_numpy())
    assert u.distance(Point(1850, 685)) < 15                      # the side channel, beyond MfE's line, to its junction
    names = {n for n, _ in __import__("pyogrio").list_layers(cd / "network_a.gpkg")}
    assert {"catchment", "outlet_path"} <= names


def test_refinement_guards(tmp_path):
    """A catchment below the minimum size keeps MfE's polygon, with the reason."""
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["R"]), geometry=[L([(50, 500), (2150, 500)])], crs=2193)
    for name, x0 in (("T1", 0), ("T2", 1000), ("T3", 2000)):
        _tile_z(tmp_path, name, x0, _estuary_z, [_reach(L([(x0 + 10, 500), (x0 + 990, 500)]))], waterways=main)
    cd = tmp_path / "catchments" / "g"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["g"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                                  box(2000, 0, 3000, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(refine_min_km2=5.0, overlap_m=1000.0),
                         log=lambda m: None)
    assert s["catchment_area"]["source"] == "mfe" and "under 5.0 km2" in s["catchment_area"]["reason"]
    s2 = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(refine_catchment=False),
                          log=lambda m: None)
    assert s2["catchment_area"]["source"] == "mfe" and "reason" not in s2["catchment_area"]


def test_stage_a_v4_with_holes_in_the_dem(tmp_path):
    """Real LiDAR has holes (water without ground returns): a hole in the river must not capture the drainage above it
    (4383 and 8680 kept MfE's polygons, 3 Dec). The SH12-like scene again, with a hole in the main channel."""
    def zfun(X, Y):
        z = _estuary_z(X, Y)
        return np.where((np.abs(X - 1200) <= 20) & (np.abs(Y - 500) <= 12), np.nan, z)
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["Test River"]), geometry=[L([(50, 500), (2150, 500)])],
                            crs=2193)
    t1 = [_reach(L([(50, 500), (1000, 500)])), _reach(L([(300, 850), (1000, 850)]))]
    t2 = [_reach(L([(1000, 500), (1950, 500)])), _reach(L([(1000, 850), (1800, 850), (1900, 520)]))]
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, [])):
        _tile_z(tmp_path, name, x0, zfun, r, waterways=main,
                coast=L([(2190, 0), (2190, 1000)]) if name == "T3" else None)
    cd = tmp_path / "catchments" / "hole"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                                  box(2000, 0, 3000, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0),
                         log=lambda m: None)
    c = s["catchment_area"]
    assert c["source"] == "lidar" and c["iou"] > 0.7 and c["holes_filled"] >= 1, c
    names = {n for n, _ in __import__("pyogrio").list_layers(cd / "network_a.gpkg")}
    assert "catchment_lidar" in names                     # the LiDAR catchment, kept or not, for checking


def test_stage_a_v4_exit_into_an_estuary_without_returns(tmp_path):
    """Like the Avon (11 Dec): MfE's boundary at the exit lies over estuary water the LiDAR has no returns from (open
    to the sea, so not filled). The reference level comes from the LiDAR around the exit instead (Matt's choice)."""
    def zfun(X, Y):
        return np.where((X > 1785) & (np.abs(Y - 500) <= 130), np.nan, _estuary_z(X, Y))
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["R"]), geometry=[L([(50, 500), (2150, 500)])], crs=2193)
    t1 = [_reach(L([(50, 500), (1000, 500)]))]
    t2 = [_reach(L([(1000, 500), (1780, 500)]))]
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, [])):
        _tile_z(tmp_path, name, x0, zfun, r, waterways=main)
    cd = tmp_path / "catchments" / "avon"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                                  box(2000, 0, 3000, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0),
                         log=lambda m: None)
    c = s["catchment_area"]
    assert c.get("ref_source") == "around the exit", c
    assert "no DEM on the boundary" not in str(c.get("reason"))


def _two_mouths_z(X, Y):
    """Two valleys (y 300 and 750) falling east to their own mouths on tidal flats beyond x 1950, a low divide between
    them (0.9 m at y 525); divides falling outwards on the other edges."""
    v = 0.004 * np.minimum(np.abs(Y - 300), np.abs(Y - 750))
    z = 4.0 - X * 0.002 + v
    z = np.where(Y < 0, 4.0 - X * 0.002 + 1.2 + 0.01 * Y, z)
    z = np.where(Y > 1000, 4.0 - X * 0.002 + 1.0 - 0.01 * (Y - 1000), z)
    z = np.where(X < 0, 4.0 + v + 0.01 * X, z)
    return np.where(X > 1950, -2.5 + 0.001 * np.minimum(np.abs(Y - 300), np.abs(Y - 750)), z)


@pytest.mark.parametrize("linked", [True, False])
def test_stage_a_v4_two_mouths(tmp_path, linked):
    """Kaikokopu (12 Dec): MfE's polygon holds two valleys with their own mouths. Joined by a detected channel across
    the divide, they are one catchment with two outlets (Matt); not joined, the second mouth is left out (another
    catchment's), and here the guard keeps MfE's polygon."""
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["R"]), geometry=[L([(50, 300), (2150, 300)])], crs=2193)
    t1 = [_reach(L([(50, 300), (1000, 300)])), _reach(L([(50, 750), (1000, 750)]))]
    t2 = [_reach(L([(1000, 300), (1950, 300)])), _reach(L([(1000, 750), (1950, 750)]))]
    if linked:
        t1.append(_reach(L([(990, 300), (990, 750)])))
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, [])):
        _tile_z(tmp_path, name, x0, _two_mouths_z, r, waterways=main,
                coast=L([(2190, 0), (2190, 1000)]) if name == "T3" else None)
    cd = tmp_path / "catchments" / "two"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                                  box(2000, 0, 3000, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0),
                         log=lambda m: None)
    c = s["catchment_area"]
    O = gpd.read_file(cd / "network_a.gpkg", layer="outlet")
    if linked:
        assert c["source"] == "lidar" and len(c["other_outlets"]) == 1 and c["iou"] > 0.8, c
        assert len(O) == 2 and list(O.kind) == ["outlet", "other mouth"]
        ys = sorted(O.geometry.y)
        assert abs(ys[0] - 300) < 10 and abs(ys[1] - 750) < 10 and (O.geometry.x > 1800).all()
        assert len(s["outlet"]["others"]) == 1
        N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
        from shapely import union_all
        from shapely.geometry import Point
        u = union_all(N[N.class_v2 != "flow path"].geometry.to_numpy())
        assert u.distance(Point(1500, 750)) < 10 and u.distance(Point(1500, 300)) < 10     # both valleys mapped
        P_ = gpd.read_file(cd / "network_a.gpkg", layer="outlet_path")
        assert len(P_) == 2
    else:
        assert "other_outlets" not in c and len(O) == 1
        assert [m["reason"] for m in c["mouths"] if m["inside_km2"] > 0.5] == ["not joined by a channel"], c["mouths"]


def test_stage_a_v4_a_side_channel_meeting_the_river_past_the_path(tmp_path):
    """Kaikokopu (12 Dec): the two systems meet beyond MfE's boundary, past where the main path stops. The side channel's
    exit reaches the sea at the main mouth: it is the same catchment (joined by the same mouth), with no outlet of its own:
    the main outlet moves down to where it joins."""
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["Test River"]), geometry=[L([(50, 500), (2150, 500)])],
                            crs=2193)
    t1 = [_reach(L([(50, 500), (1000, 500)])), _reach(L([(300, 850), (1000, 850)]))]
    t2 = [_reach(L([(1000, 500), (1950, 500)])), _reach(L([(1000, 850), (1800, 850), (1900, 520)]))]
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, [])):
        _tile_z(tmp_path, name, x0, _estuary_z, r, waterways=main,
                coast=L([(2190, 0), (2190, 1000)]) if name == "T3" else None)
    cd = tmp_path / "catchments" / "est"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(0, 0, 1000, 1000), box(1000, 0, 2000, 1000),
                                                                  box(2000, 0, 3000, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0, extend_max_m=40.0),
                         log=lambda m: None)
    c = s["catchment_area"]
    assert c["source"] == "lidar" and c["iou"] > 0.8, c
    assert any(m["reason"] == "joined (the same mouth)" for m in c["mouths"]), c["mouths"]
    assert not c.get("other_outlets") and c["same_mouth_km2"] > 0.1 and c["outlet_x"] > 1895, c
    assert len(gpd.read_file(cd / "network_a.gpkg", layer="outlet")) == 1


def _drained_lowland():
    """Kaikokopu (12 Dec): flat ground at 0.1 m; a canal (burned to -4.8 m) in column 10 from row 30 north to the sea
    (row 0); a deeper drain (-5.8 m) from it east along row 30 to the grid's edge."""
    z = np.full((40, 40), 0.1, np.float32)
    z[1:31, 10] = -4.8
    z[30, 10:] = -5.8
    return z


def test_sea_route_along_the_mapped_canal():
    from terrain_s2.catchment_refine import sea_route
    z = _drained_lowland()
    corridor = np.zeros(z.shape, bool)
    corridor[:, 9:12] = True                              # the OSM canal, buffered
    near_sea = np.zeros(z.shape, bool)
    near_sea[:2] = True
    path = [30 * 40 + c for c in range(10, 30)]           # the routing's way: east along the drain
    i, route, m = sea_route(path, z.astype(float), corridor, near_sea, -2.1, 5.0, 5000.0)
    assert i == 0 and route[0] == path[0]
    rr, cc = np.divmod(route, 40)
    assert rr[-1] <= 1 and (cc == 10).all() and m == pytest.approx(29 * 5.0, abs=6)   # up the bed to the sea
    assert sea_route(path, z.astype(float), corridor, near_sea, -2.1, 5.0, 50.0) is None   # too far
    assert sea_route(path, z.astype(float), np.zeros(z.shape, bool), near_sea, -2.1, 5.0, 5000.0) is None


def test_reroute_to_the_sea_end():
    import pyflwdir
    from terrain_s2.catchment_refine import reroute, trace_down
    from rasterio.transform import Affine as A
    z = _drained_lowland()
    T = A(5, 0, 0, 0, -5, 200)
    f0 = pyflwdir.from_dem(z, nodata=RN.NODATA, transform=T, latlon=False, outlets="edge")
    assert trace_down(f0.idxs_ds, 20 * 40 + 10, 10000)[-1] == 30 * 40 + 39      # the deeper drain wins at first
    f1 = reroute(z, RN.NODATA, T, [1 * 40 + 10])
    assert trace_down(f1.idxs_ds, 20 * 40 + 10, 10000)[-1] == 1 * 40 + 10       # then the canal runs to the sea


def test_stage_a_v4_onto_flat_water(tmp_path):
    """Like 4383 (3 Dec): the estuary is a flat water surface above the target level, so the path never gets 2 m below
    MHWS. It must stop at the water's edge (not wander 1 km across the water or along its shore), and the catchment
    must be what drains to the path (it had come to 0.01 km2, IoU 0)."""
    def zfun(X, Y):
        return np.where(X > 1950, -1.0, _estuary_z(X, Y))
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["R"]), geometry=[L([(50, 500), (2150, 500)])], crs=2193)
    t1 = [_reach(L([(50, 500), (1000, 500)])), _reach(L([(300, 850), (1000, 850)]))]
    t2 = [_reach(L([(1000, 500), (1950, 500)])), _reach(L([(1000, 850), (1800, 850), (1900, 520)]))]
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, []), ("T4", 3000, [])):
        _tile_z(tmp_path, name, x0, zfun, r, waterways=main)
    cd = tmp_path / "catchments" / "flat"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3", "T4"]), geometry=[box(x, 0, x + 1000, 1000) for x in
                                                                        (0, 1000, 2000, 3000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0), log=lambda m: None)
    c = s["catchment_area"]
    assert c["source"] == "lidar" and c["iou"] > 0.85 and "open water" in c["extend_stop"], c
    assert 100 < c["extend_m"] < 200 and 1940 < c["outlet_x"] < 1970 and abs(c["outlet_y"] - 500) < 15
    from shapely import union_all
    from shapely.geometry import Point
    N = gpd.read_file(cd / "network_a.gpkg", layer="channels")
    assert union_all(N[N.class_v2 != "flow path"].geometry.to_numpy()).distance(Point(1850, 685)) < 15


def test_stage_a_v4_takes_the_ground_beside_the_extension(tmp_path):
    """4383 (3 Dec): the land goes on 300 m past MfE's boundary before the flats; ground there to the north and south
    drains through the new outlet and must be in the catchment (a 100 m corridor round the path had cut it out, leaving
    a 200 m strip down the channel)."""
    def zfun(X, Y):                                  # valley sides steeper than the fall to the sea
        z = 4.0 - X * 0.002 + 0.02 * np.abs(Y - 500)
        z = np.where(Y < 0, 4.0 - X * 0.002 + 10.0 + 0.03 * Y, z)
        z = np.where(Y > 1000, 4.0 - X * 0.002 + 10.0 - 0.03 * (Y - 1000), z)
        z = np.where(X < 0, 4.0 + 0.02 * np.abs(Y - 500) + 0.03 * X, z)
        return np.where(X > 2100, -2.5 - 0.001 * (X - 2100), z)
    main = gpd.GeoDataFrame(dict(waterway=["river"], name=["R"]), geometry=[L([(50, 500), (2150, 500)])], crs=2193)
    t1 = [_reach(L([(50, 500), (1000, 500)]))]
    t2 = [_reach(L([(1000, 500), (1990, 500)]))]
    t3 = [_reach(L([(2005, 500), (2095, 500)]))]
    for name, x0, r in (("T1", 0, t1), ("T2", 1000, t2), ("T3", 2000, t3)):
        _tile_z(tmp_path, name, x0, zfun, r, waterways=main)
    cd = tmp_path / "catchments" / "fringe"
    cd.mkdir(parents=True)
    gpd.GeoDataFrame(dict(catchment_id=["c"]), geometry=[box(0, 0, 1800, 1000)], crs=2193).to_file(
        cd / "catchment.gpkg", layer="catchment", driver="GPKG")
    gpd.GeoDataFrame(dict(tile_id=["T1", "T2", "T3"]), geometry=[box(x, 0, x + 1000, 1000) for x in (0, 1000, 2000)],
                     crs=2193).to_file(cd / "catchment.gpkg", layer="tiles", driver="GPKG")
    s = RN.run_catchment(cd, tmp_path / "runs", tmp_path / "tiles", params=dict(overlap_m=1000.0), log=lambda m: None)
    c = s["catchment_area"]
    assert c["source"] == "lidar" and c["outlet_x"] > 2080 and c.get("window_edge_km", 0) == 0, c
    from shapely.geometry import Point
    poly = gpd.read_file(cd / "network_a.gpkg", layer="catchment").geometry.iloc[0]
    # beside the extension, more than 150 m beyond MfE's line and 100 m from the path, draining to the outlet (D8 runs
    # diagonally down these slopes: ground further from the river reaches the shore first and drains to the flats)
    for p in ((1965, 625), (1965, 375), (1985, 600)):
        assert poly.contains(Point(*p)), p
    assert not poly.contains(Point(2300, 500))                 # the flats beyond the outlet are not


def test_confluence_stop():
    """The extension stops where another river joins (most of the joining ground outside MfE's polygon), not where the
    catchment's own channel joins outside it, and not for small additions."""
    from terrain_s2.catchment_refine import DEFAULTS as RD
    from terrain_s2.catchment_refine import confluence_stop
    path = np.array([0, 1, 2, 3])
    upa = np.array([5e6, 5.1e6, 9e6, 9.1e6])                    # +3.9 km2 at step 2
    out = np.array([False, True, True, True])
    assert confluence_stop(path, upa, out, RD, lambda i: 0.1) == 2
    assert confluence_stop(path, upa, out, RD, lambda i: 0.9) is None
    assert confluence_stop(path, np.array([5e6, 5.1e6, 5.4e6, 5.5e6]), out, RD, lambda i: 0.0) is None


def test_snap_exit():
    """The exit snaps to the routed river (largest upstream area within exit_snap_m), inside MfE's polygon where it
    can, not to the lowest cell beside the OSM point (Ōtaki, 11 Dec)."""
    from affine import Affine
    from terrain_s2.catchment_refine import DEFAULTS as RD
    from terrain_s2.catchment_refine import snap_exit
    T = Affine(5.0, 0, 0, 0, -5.0, 500.0)                       # 100 x 100 cells of 5 m
    valid = np.ones((100, 100), bool)
    upa = np.full((100, 100), 25.0)
    upa[:, 54] = 3e8                                            # the river, 20 m east of the OSM point
    upa[:, 70] = 9e8                                            # a larger river 100 m east: beyond 50 m
    inside = np.ones((100, 100), bool)
    xy = (252.5, 252.5)                                         # cell (49, 50)
    assert snap_exit(xy, T, valid, upa, inside, RD)[1] == 54
    inside[:, 53:] = False                                      # the river just outside the polygon, a stream inside
    upa[:, 48] = 1e6
    assert snap_exit(xy, T, valid, upa, inside, RD)[1] == 48
    assert snap_exit(xy, T, valid, upa, np.zeros_like(inside), RD)[1] == 54   # nothing inside: the river
    assert snap_exit(xy, T, np.zeros_like(valid), upa, inside, RD) is None
