"""Tests for ml.channel_class: stream or drain, learned (step 3, 10 Dec 2026)."""
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from terrain_s2.ml import channel_class as CC


def test_labels_from_mapped_kinds():
    R = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (100, 0)]), LineString([(0, 50), (100, 50)]),
                                   LineString([(0, 200), (100, 200)])], crs=2193)
    refs = gpd.GeoDataFrame(dict(kind=["stream", "drain", "drain", None]),
                            geometry=[LineString([(0, 2), (100, 2)]), LineString([(0, 48), (30, 48)]),
                                      LineString([(30, 48), (100, 48)]), LineString([(0, 200), (100, 200)])],
                            crs=2193)
    assert CC.labels(R, refs).tolist() == ["stream", "drain", None]
    assert CC._kind("ditch") == "drain" and CC._kind("river") == "stream" and CC._kind("weir") is None


def test_context_density_straightness_relief():
    lines = [LineString([(0, 0), (100, 0)]), LineString([(0, 20), (100, 20)]), LineString([(5000, 0), (5100, 0)])]
    R = gpd.GeoDataFrame(dict(straight_frac=[1.0, 0.0, 0.5]), geometry=lines, crs=2193)
    z = lambda xy: np.abs(np.asarray(xy, float)[:, 1]) * 0.1               # a valley along y = 0
    C = CC.context(R, z)
    assert C.dens_200.iloc[0] > C.dens_200.iloc[2] > 0
    assert abs(C.straight_200.iloc[0] - 0.5) < 0.01 and C.straight_200.iloc[2] == 0.5
    assert abs(C.relief_25.iloc[0] - 2.5) < 0.01 and abs(C.relief_75.iloc[0] - 7.5) < 0.01


def test_thresholds_and_classify():
    rng = np.random.default_rng(0)
    y = rng.random(2000) < 0.4
    p = np.clip(np.where(y, 0.7, 0.3) + rng.normal(0, 0.15, len(y)), 0, 1)
    t_s, t_d, rep = CC.thresholds(p, y, 0.95)
    assert t_d < t_s and rep["stream_precision"] >= 0.95 and rep["drain_precision"] >= 0.95
    assert 0 < rep["undecided_share"] < 1
    M = dict(t_stream=t_s, t_drain=t_d)
    assert CC.classify(M, [1.0, 0.0, (t_s + t_d) / 2]).tolist() == ["stream", "drain", None]


def test_fit_separates_straight_drains_from_bendy_streams():
    rng = np.random.default_rng(1)
    n = 1200
    stream = rng.random(n) < 0.5
    T = pd.DataFrame({f: rng.random(n) for f in CC.FEATURES})
    T["straight_frac"] = np.where(stream, 0.2, 0.9) + rng.normal(0, 0.1, n)
    T["bend_deg_per_100m"] = np.where(stream, 60, 5) + rng.normal(0, 10, n)
    T["label"] = np.where(stream, "stream", "drain")
    T.loc[::7, "label"] = None
    groups = np.repeat(["a", "b", "c"], n // 3)
    M, rep, oof = CC.fit(T, dict(max_iter=50), groups=groups)
    assert rep["held_out"]["auc"] > 0.95 and rep["labelled"] == int(T.label.notna().sum())
    p = CC.predict(M, T)
    assert ((p > 0.5) == stream).mean() > 0.95
