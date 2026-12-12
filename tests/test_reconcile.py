"""Pass 2 of the catchment reconciliation (scripts/reconcile_catchments.py), and the structures layer (S2-7)."""
import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString as L
from shapely.geometry import Point, box

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rc", ROOT / "scripts" / "reconcile_catchments.py")
RC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RC)


def _cat(i, mfe, poly, outlet, src="lidar"):
    outs = list(outlet) if isinstance(outlet, (list, tuple)) else [outlet]
    return dict(id=i, folder=Path("."), mfe=mfe, poly=poly, outlets=outs, source=src)


def test_a_catchment_with_two_mouths():
    """Kaikokopu (12 Dec): a catchment with two mouths. A flats 'catchment' at its second mouth merges into it: the
    group's outlets are its first mouth (first) and the flats' outlet, its second mouth draining through the flats."""
    main = _cat("2881", box(0, 0, 1000, 1000), box(0, 0, 1050, 1000), [Point(1040, 200), Point(1040, 800)])
    flats = _cat("x", box(1000, 700, 1200, 900), box(1000, 700, 1200, 900), Point(1190, 800))
    for order in ([flats, main], [main, flats]):
        groups, _, _ = RC.reconcile(order)
        g = groups[0]
        assert len(groups) == 1 and g["id"] == "2881" and g["merged_ids"] == ["x"]
        assert [(q.x, q.y) for q in g["outlets"]] == [(1040, 200), (1190, 800)]
    alone, _, _ = RC.reconcile([main])
    assert len(alone[0]["outlets"]) == 2


def test_an_estuary_artefact_merges_into_the_catchment_draining_through_it():
    """4383 / 8680 (3 Dec): a small MfE 'catchment' on the flats at 4383's outlet; 4383's extension reaches into it."""
    big = _cat("4383", box(0, 0, 1000, 1000), box(0, 0, 1100, 1000), Point(1090, 500))
    flats = _cat("8680", box(1000, 400, 1200, 600), box(1000, 400, 1200, 600), Point(1190, 500))
    other = _cat("9000", box(0, 1000, 1000, 2000), box(0, 960, 1000, 2000), Point(1000, 1500))    # claims 40 m of 4383
    for order in ([big, flats, other], [other, flats, big]):                  # the same whatever the order
        groups, contested, unclaimed = RC.reconcile(order)
        ids = {g["id"]: g for g in groups}
        assert set(ids) == {"4383", "9000"} and ids["4383"]["merged_ids"] == ["8680"]
        assert ids["4383"]["poly"].contains(Point(1150, 500))                  # the flats are 4383's
        assert len(contested) == 1 and ids["9000"]["poly"].intersection(ids["4383"]["poly"]).area < 1.0
        assert not ids["9000"]["poly"].contains(Point(500, 980)) and ids["4383"]["poly"].contains(Point(500, 980))


def test_unclaimed_ground_is_reported_not_given_back():
    """MfE ground the LiDAR says drains elsewhere is left for the neighbour's own run (4383 had 629 ha given back,
    undoing its LiDAR boundary, 3 Dec); --unclaimed mfe gives it to its MfE owner, once every neighbour is processed."""
    a = _cat("a", box(0, 0, 1000, 1000), box(0, 0, 900, 1000), Point(900, 500))
    groups, _, unclaimed = RC.reconcile([a])
    assert len(unclaimed) == 1 and unclaimed[0]["owner"] == "a" and not groups[0]["poly"].contains(Point(950, 500))
    groups, _, _ = RC.reconcile([a], unclaimed="mfe")
    assert groups[0]["poly"].contains(Point(950, 500))


def test_structures_layer(tmp_path):
    """Crossings become structures: a cutline upstream to downstream, inverts, crest, class, confidence, id."""
    from affine import Affine

    from terrain_s2 import dataio
    from terrain_s2 import routed_network as RN
    from terrain_s2.structures_layer import structures
    n = 200
    X, Y = np.meshgrid(np.arange(n) + 0.5, n - np.arange(n) - 0.5)
    z = 5.0 - X * 0.01 + np.where(np.abs(Y - 100) <= 6, 3.0, 0.0)               # a road embankment along y = 100
    dataio.write_stack(tmp_path / "dem.tif", {"z": z.astype(np.float32)}, Affine(1, 0, 0, 0, -1, n), "EPSG:2193")
    roads = gpd.GeoDataFrame(geometry=[L([(0, 100), (200, 100)])], crs=2193)
    cand = gpd.GeoDataFrame(dict(tier=["high", "bridge"], p_structure=[0.7, 0.99], gap_m=[12.0, 20.0],
                                 source=["testA", "testB"]), geometry=[Point(60, 100), Point(150, 100)], crs=2193)
    N = gpd.GeoDataFrame(dict(class_v2=["stream", "stream", "drain"], width_m=[2.0, 8.0, 1.0], upa_m2=[5e4, 9e5, 1e4]),
                         geometry=[L([(60, 180), (60, 20)]), L([(150, 180), (150, 20)]), L([(20, 20), (20, 180)])],
                         crs=2193)
    Xc = RN.network_crossings(N, roads, cand, RN.DEFAULTS)
    S = structures(Xc, N, cand, roads, [tmp_path / "dem.tif"], RN.DEFAULTS, model_set="network_v2")
    assert len(S) == 3 and set(S["class"]) == {"culvert", "bridge", "unknown"}
    c = S[S["class"] == "culvert"].iloc[0]
    assert c.confidence == 0.7 and c.barrier_length == 12.0 and c.channel_width == 2.0 and c.upstream_area == 5e4
    assert c.invert_dn <= c.invert_up and c.crest_elevation > c.invert_up + 2.5 and 2.5 < c.barrier_height < 3.5
    assert abs(c.geometry.coords[0][0] - 60) < 1 and len(c.id) == 16 and "network_v2" in c.source_version
    u = S[S["class"] == "unknown"].iloc[0]
    assert u.needs_structure and u.confidence is None or np.isnan(u.confidence)
    assert c.orientation == "inverts" and c.channel_width_up == 2.0 and c.channel_width_dn == 2.0
    # a routed line drawn south -> north orients the cutline its way; the piece over the road (a flow path of width 0)
    # does not set the width: the channel lines at the cutline's ends do (the smaller)
    N2 = gpd.GeoDataFrame(dict(class_v2=["stream", "flow path", "stream"], channel_source=["routed", "flow path", "routed"],
                               width_m=[3.0, 0.0, 5.0], upa_m2=[5e4, 5e4, 5e4]),
                          geometry=[L([(60, 20), (60, 90)]), L([(60, 90), (60, 110)]), L([(60, 110), (60, 180)])], crs=2193)
    Xc2 = RN.network_crossings(N2, roads, cand.iloc[[0]], RN.DEFAULTS)
    c2 = structures(Xc2, N2, cand.iloc[[0]], roads, [tmp_path / "dem.tif"], RN.DEFAULTS).iloc[0]
    assert c2.orientation == "network" and c2.geometry.coords[0][1] < c2.geometry.coords[-1][1]
    assert c2.channel_width == 3.0 and {c2.channel_width_up, c2.channel_width_dn} == {3.0, 5.0}
    # an oblique crossing: the cutline follows the channel (its ends on the line), through the candidate
    N3 = gpd.GeoDataFrame(dict(class_v2=["stream"], channel_source=["routed"], width_m=[2.0], upa_m2=[5e4]),
                          geometry=[L([(20, 20), (180, 180)])], crs=2193)
    cand3 = gpd.GeoDataFrame(dict(tier=["high"], p_structure=[0.7], gap_m=[12.0], source=["testA"]),
                             geometry=[Point(101, 100)], crs=2193)
    Xc3 = RN.network_crossings(N3, roads, cand3, RN.DEFAULTS)
    c3 = structures(Xc3, N3, cand3, roads, [tmp_path / "dem.tif"], RN.DEFAULTS).iloc[0]
    assert c3.cutline_source == "network" and c3.orientation == "network"
    ends = [Point(c3.geometry.coords[0]), Point(c3.geometry.coords[-1])]
    assert max(N3.geometry.iloc[0].distance(q) for q in ends) < 1.0 and c3.geometry.distance(Point(101, 100)) < 1.0   # within 1 m: the line itself
    assert abs(c3.geometry.length - 32.0) < 1.5                                  # 6 + 10 m either side of the candidate


def test_trace_down():
    """The downstream path from pyflwdir's downstream-cell array, to a pit or a number of steps."""
    from terrain_s2.catchment_refine import trace_down
    ds = np.array([1, 2, 3, 3, 0])                            # 0 -> 1 -> 2 -> 3 (a pit); 4 -> 0
    assert trace_down(ds, 4, 10).tolist() == [4, 0, 1, 2, 3] and trace_down(ds, 4, 2).tolist() == [4, 0, 1]
