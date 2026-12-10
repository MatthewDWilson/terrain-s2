"""Stream or drain, learned (step 3 of the network's revision; Matt, 9 and 10 Dec 2026).

Stage C's stream/drain class is a hand-set logistic prior (sinuous, wide and long towards stream; straight and
roadside towards drain), smoothed along the network; stage A took it as a vote, with ``stream`` the default. It
favours stream: at Ashley 655, 203 km of stream against 38 km of drain on a drained plain. Agreed on 9 Dec: a class
only on positive evidence, ``flow path`` (undefined) otherwise.

This model learns natural (stream; OSM rivers count as natural) against artificial (drain: council drains, OSM drain,
ditch and canal) on stage B reaches that a mapped line runs along, the labels of the channel presence model's tiles.
One row per stage B reach. Features: the presence model's (width and depth on the LiDAR, length, bendiness,
straightness, corners, bed slope, roadside share, the U-Net's probability, physics or U-Net, stage C's prior), and
the reach's setting, which the hand-set prior never saw (``context``):

- ``dens_200``: stage B channel length within 200 m of the reach's middle, km per km2 (drained plains are dense);
- ``straight_200``: the length-weighted straightness of the channels within 200 m (a field-drain landscape);
- ``relief_25``, ``relief_75``: the median height of the ground 25 m and 75 m either side above the bed along the
  reach, from the 1 m DEM (a stream in its valley against a drain on a plain).

Thresholds (``thresholds``): from the out-of-fold probabilities (held out by council), the lowest probability at which
``stream`` reaches ``precision_target`` among the reaches at or above it, and the highest at which ``drain`` does among
those at or below; between them the class is undecided, and stage A leaves an undecided channel ``flow path``. River
stays from OSM (tags and areas) in stage A.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import channel_presence as CPm

CONTEXT = ("dens_200", "straight_200", "relief_25", "relief_75")
FEATURES = tuple(f for f in CPm.FEATURES if not f.startswith("ml_class")) + CONTEXT
NATURAL = ("stream", "river")
ARTIFICIAL = ("drain", "ditch", "canal")
DEFAULTS = dict(label_dist_m=5.0, label_share=0.5, precision_target=0.85, max_iter=300, learning_rate=0.05,
                max_leaf_nodes=31, l2_regularization=1.0, seed=0, context_m=200.0, relief_step_m=10.0)


def _kind(v):
    v = str(v).lower()
    if v in NATURAL:
        return "stream"
    if v in ARTIFICIAL:
        return "drain"
    return None


def labels(R, refs, P=None):
    """Per reach, ``stream`` / ``drain`` / None: the kind of the mapped lines (``refs`` with a ``kind`` column,
    ``stream`` or ``drain``) running along it (within ``label_dist_m``), when one kind covers at least ``label_share``
    of it."""
    import shapely
    from shapely import STRtree
    P = dict(DEFAULTS, **(P or {}))
    out = np.full(len(R), None, object)
    if refs is None or not len(refs) or not len(R):
        return out
    refs = refs[refs["kind"].notna()]
    if not len(refs):
        return out
    tree = STRtree(refs.geometry.to_numpy())
    kinds = refs["kind"].to_numpy()
    for i, g in enumerate(R.geometry):
        idx = tree.query(g, predicate="dwithin", distance=P["label_dist_m"])
        if not len(idx):
            continue
        best, bl = None, 0.0
        for k in ("stream", "drain"):
            sel = idx[kinds[idx] == k]
            if not len(sel):
                continue
            buf = shapely.union_all(refs.geometry.to_numpy()[sel]).buffer(P["label_dist_m"])
            l_ = g.intersection(buf).length
            if l_ > bl:
                best, bl = k, l_
        if best is not None and bl >= P["label_share"] * g.length:
            out[i] = best
    return out


def context(R, zfun=None, P=None):
    """The setting of each reach (``CONTEXT``); ``zfun`` (xy -> DEM height) for the relief (NaN without it)."""
    import pandas as pd
    import shapely
    from shapely import STRtree
    P = dict(DEFAULTS, **(P or {}))
    n = len(R)
    out = pd.DataFrame({c: np.full(n, np.nan) for c in CONTEXT})
    if not n:
        return out
    G = R.geometry.to_numpy()
    mids = shapely.line_interpolate_point(G, 0.5, normalized=True)
    circ = shapely.buffer(mids, P["context_m"], quad_segs=8)
    tree = STRtree(G)
    ci, gi = tree.query(circ, predicate="intersects")
    ln = shapely.length(shapely.intersection(G[gi], circ[ci]))
    st = R["straight_frac"].to_numpy(float)[gi] if "straight_frac" in R else np.full(len(gi), np.nan)
    tot = np.bincount(ci, weights=ln, minlength=n)
    ok = np.isfinite(st)
    wst = np.bincount(ci[ok], weights=(ln * st)[ok], minlength=n)
    wl = np.bincount(ci[ok], weights=ln[ok], minlength=n)
    area_km2 = np.pi * P["context_m"] ** 2 / 1e6
    out["dens_200"] = tot / 1000.0 / area_km2
    out["straight_200"] = np.divide(wst, wl, out=np.full(n, np.nan), where=wl > 0)
    if zfun is None:
        return out
    # relief: the ground 25 m and 75 m either side of the reach above its bed, every relief_step_m along it
    step = P["relief_step_m"]
    L = shapely.length(G)
    k = np.maximum((L // step).astype(int), 1)
    owner = np.repeat(np.arange(n), k)
    d = np.concatenate([(np.arange(m) + 0.5) * (l_ / m) for l_, m in zip(L, k)])
    g = G[owner]
    c = shapely.get_coordinates(shapely.line_interpolate_point(g, d))
    a = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(d - 2.0, 0, L[owner])))
    b = shapely.get_coordinates(shapely.line_interpolate_point(g, np.clip(d + 2.0, 0, L[owner])))
    t = b - a
    nt = np.hypot(t[:, 0], t[:, 1])
    nt[nt == 0] = 1.0
    nrm = np.c_[-t[:, 1] / nt, t[:, 0] / nt]
    pts = [c]
    for off in (25.0, 75.0):
        pts += [c + nrm * off, c - nrm * off]
    z = zfun(np.concatenate(pts)).reshape(5, -1)
    zc = z[0]
    for j, name in ((1, "relief_25"), (3, "relief_75")):
        r = (z[j] + z[j + 1]) / 2.0 - zc
        v = np.full(n, np.nan)
        okr = np.isfinite(r)
        if okr.any():
            s = pd.Series(r[okr]).groupby(owner[okr]).median()
            v[s.index.to_numpy()] = s.to_numpy()
        out[name] = v
    return out


def features(R, prob_file=None, zfun=None, P=None):
    """The model's features for a reach table (a stage B channels layer)."""
    import pandas as pd
    X = CPm.features(R, prob_file).reset_index(drop=True)
    C = context(R, zfun, P).reset_index(drop=True)
    X = pd.concat([X, C], axis=1)
    return X[list(FEATURES)]


def _refs(bundle):
    """The mapped lines of a tile bundle with their kind (council ``class``, OSM ``waterway``)."""
    import geopandas as gpd
    import pandas as pd
    b = Path(bundle)
    parts = []
    g = CPm._layer(b / "labels.gpkg", "channels")
    if g is not None and len(g):
        parts.append(gpd.GeoDataFrame(dict(kind=[_kind(v) for v in g.get("class", [None] * len(g))]),
                                      geometry=list(g.geometry), crs=2193))
    g = CPm._layer(b / "context.gpkg", "osm_waterways")
    if g is not None and len(g):
        parts.append(gpd.GeoDataFrame(dict(kind=[_kind(v) for v in g.get("waterway", [None] * len(g))]),
                                      geometry=list(g.geometry), crs=2193))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=2193) if parts else None


def table(run_dir, bundle_dir, prob_file=None, P=None):
    """The rows of one run: its stage B reaches with features and the label (``stream``, ``drain`` or None)."""
    import geopandas as gpd
    from ..channel_product import DemSampler
    run, b = Path(run_dir), Path(bundle_dir)
    R = CPm._layer(run / "network_b.gpkg", "channels")
    if R is None:
        R = CPm._layer(run / "network.gpkg", "channels")
    if R is None or not len(R):
        return None
    if "channel_source" in R:
        R = R[R.channel_source.astype(str) != "link"]
    R = R[R.geometry.notna() & ~R.geometry.is_empty].reset_index(drop=True)
    zfun = None
    aoi = b / "aoi.geojson"
    if (b / "dem.tif").exists() and aoi.exists():
        core = gpd.read_file(aoi).to_crs(2193).geometry.iloc[0]
        zfun = DemSampler([b.name], {b.name: core.buffer(200.0)}, b.parent)
    X = features(R, prob_file or (run / "channel_prob.tif"), zfun, P)
    X["label"] = labels(R, _refs(b), P)
    X["tile_id"] = run.name
    return X


def usable(T):
    out = []
    for f in FEATURES:
        v = T[f].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(np.unique(v)) >= 2:
            out.append(f)
    if not out:
        raise ValueError("no feature varies across the reaches")
    return out


def thresholds(p, y, target):
    """(t_stream, t_drain, report): ``stream`` at p >= t_stream with precision >= ``target`` (the lowest such), ``drain``
    at p <= t_drain likewise (the highest such); ``y`` True for stream. NaN where the target is never reached."""
    p = np.asarray(p, float)
    y = np.asarray(y, bool)
    o = np.argsort(-p)
    ps, ys = p[o], y[o]
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    k = np.flatnonzero(prec >= target)
    t_s = float(ps[k[-1]]) if len(k) else np.nan
    o2 = np.argsort(p)
    ps2, yd = p[o2], ~y[o2]
    prec2 = np.cumsum(yd) / np.arange(1, len(yd) + 1)
    k2 = np.flatnonzero(prec2 >= target)
    t_d = float(ps2[k2[-1]]) if len(k2) else np.nan
    if np.isfinite(t_s) and np.isfinite(t_d) and t_d >= t_s:          # overlapping bands: split at the middle
        t_s = t_d = (t_s + t_d) / 2.0
    rep = dict(target=target, stream=round(t_s, 4) if np.isfinite(t_s) else None,
               drain=round(t_d, 4) if np.isfinite(t_d) else None)
    s = p >= t_s if np.isfinite(t_s) else np.zeros(len(p), bool)
    d = (p <= t_d) & ~s if np.isfinite(t_d) else np.zeros(len(p), bool)
    for name, sel, truth in (("stream", s, y), ("drain", d, ~y)):
        rep[name + "_share"] = round(float(sel.mean()), 4) if len(p) else None
        rep[name + "_precision"] = round(float(truth[sel].mean()), 4) if sel.any() else None
        rep[name + "_recall"] = round(float(sel[truth].mean()), 4) if truth.any() else None
    rep["undecided_share"] = round(float((~s & ~d).mean()), 4) if len(p) else None
    return t_s, t_d, rep


def fit(T, P=None, groups=None):
    """Trained on the labelled rows; cross-validated by group (council). Returns (model dict, report, out-of-fold
    probability of stream for the labelled rows)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    P = dict(DEFAULTS, **(P or {}))
    L = T[T["label"].notna()].reset_index(drop=True)
    feats = usable(L)
    X = L[feats].to_numpy(float)
    y = (L["label"] == "stream").to_numpy()
    mk = lambda: HistGradientBoostingClassifier(max_iter=P["max_iter"], learning_rate=P["learning_rate"],
                                                max_leaf_nodes=P["max_leaf_nodes"],
                                                l2_regularization=P["l2_regularization"], random_state=P["seed"])
    rep = dict(rows=int(len(T)), labelled=int(len(L)), stream_share=round(float(y.mean()), 4), folds={},
               features_used=feats)
    oof = np.full(len(L), np.nan)
    prior = np.full(len(L), np.nan)
    if "p_stream" in L:
        prior = L["p_stream"].to_numpy(float)
    if groups is not None:
        g = np.asarray(groups)[T["label"].notna().to_numpy()]
        for k in np.unique(g):
            te = g == k
            if te.all() or y[~te].all() or not y[~te].any():
                continue
            m = mk().fit(X[~te], y[~te])
            oof[te] = m.predict_proba(X[te])[:, 1]
            f = dict(rows=int(te.sum()), stream_share=round(float(y[te].mean()), 4))
            if y[te].any() and not y[te].all():
                f.update(auc=round(float(roc_auc_score(y[te], oof[te])), 4),
                         ap_stream=round(float(average_precision_score(y[te], oof[te])), 4))
                okp = np.isfinite(prior[te])
                if okp.sum() > 10 and y[te][okp].any() and not y[te][okp].all():
                    f["auc_prior"] = round(float(roc_auc_score(y[te][okp], prior[te][okp])), 4)
            rep["folds"][str(k)] = f
    ok = np.isfinite(oof)
    if ok.any() and y[ok].any() and not y[ok].all():
        rep["held_out"] = dict(auc=round(float(roc_auc_score(y[ok], oof[ok])), 4))
        okp = ok & np.isfinite(prior)
        if okp.any():
            rep["held_out"]["auc_prior"] = round(float(roc_auc_score(y[okp], prior[okp])), 4)
            # the hand-set prior at 0.5, as stage C classes
            s = prior[okp] >= 0.5
            yy = y[okp]
            rep["prior_at_0.5"] = dict(stream_share=round(float(s.mean()), 4),
                                       stream_precision=round(float(yy[s].mean()), 4) if s.any() else None,
                                       drain_precision=round(float((~yy[~s]).mean()), 4) if (~s).any() else None)
        t_s, t_d, rep["thresholds"] = thresholds(oof[ok], y[ok], P["precision_target"])
    else:
        t_s, t_d = 0.5, 0.5
    m = mk().fit(X, y)
    M = dict(model=m, features=feats, t_stream=t_s, t_drain=t_d, params=P)
    return M, rep, oof


def predict(M, X):
    """Probability of stream (natural) for a feature table (``features``)."""
    return M["model"].predict_proba(X[M["features"]].to_numpy(float))[:, 1]


def classify(M, p):
    """``stream`` / ``drain`` / None (undecided) from the probabilities and the model's thresholds."""
    p = np.asarray(p, float)
    out = np.full(len(p), None, object)
    ts, td = M.get("t_stream", np.nan), M.get("t_drain", np.nan)
    if ts is not None and np.isfinite(ts):
        out[p >= ts] = "stream"
    if td is not None and np.isfinite(td):
        out[(p <= td) & (out == None)] = "drain"  # noqa: E711 - elementwise
    return out
