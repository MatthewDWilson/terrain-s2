#!/usr/bin/env python
"""Train the stream/drain class model (``ml.channel_class``) on stage B reaches labelled by council lines and OSM.

    python scripts/train_channel_class.py --manifest ml/manifests/wave1.csv ml/manifests/wave2.csv \\
        ml/manifests/wave3.csv --runs ~/terrain_data/runs_c3 --out ~/terrain_data/models/channel_class

Each run needs stage B's ``network_b.gpkg`` and stage C's ``channel_prob.tif``; each bundle its ``dem.tif`` (relief),
council lines (``labels.gpkg``, ``channels``, with ``class``) and OSM waterways. Cross-validated by council; the
thresholds for stream and drain from the out-of-fold probabilities at ``--precision`` (default 0.85: at 0.8 the two
thresholds nearly meet and almost nothing is left undecided; first run, 10 Dec), with the table at 0.8-0.95. Writes
``model.pkl``, ``report.json`` and ``rows.parquet`` (labelled rows, with the out-of-fold probability) to ``--out``.
"""
import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _one(job):
    tile, runs, bundles = job
    from terrain_s2.ml import channel_class as CC
    try:
        return tile, CC.table(Path(runs) / tile, Path(bundles) / tile), None
    except Exception as e:  # noqa: BLE001 - recorded per tile
        return tile, None, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", nargs="+", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--bundles")
    ap.add_argument("--precision", type=float, default=0.85)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    import pandas as pd

    from terrain_s2.acquire.elevation import default_data_dir
    from terrain_s2.ml import channel_class as CC
    data = default_data_dir()
    bundles = a.bundles or str(data / "tiles")
    out = Path(a.out or data / "models" / "channel_class")
    out.mkdir(parents=True, exist_ok=True)
    m = pd.concat([pd.read_csv(f) for f in a.manifest], ignore_index=True).drop_duplicates("tile_id")
    council = dict(zip(m.tile_id, m.council if "council" in m else [""] * len(m)))
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        res = list(ex.map(_one, [(t, a.runs, bundles) for t in m.tile_id]))
    bad = [(t, e) for t, _, e in res if e]
    parts = [T.assign(council=council.get(t, "")) for t, T, _ in res if T is not None and len(T)]
    if not parts:
        sys.exit(f"no reaches (failed: {bad[:3]})")
    T = pd.concat(parts, ignore_index=True)
    lab = T["label"].notna()
    print(f"{len(parts)} tiles, {len(T):,} reaches, {lab.mean():.1%} labelled "
          f"({(T.label == 'stream').sum():,} stream, {(T.label == 'drain').sum():,} drain); {len(bad)} failed")
    M, rep, oof = CC.fit(T, dict(precision_target=a.precision), groups=T.council.to_numpy())
    L = T[lab].reset_index(drop=True).assign(p_oof=oof)
    # by council: labels and how the thresholds split each
    by = {}
    for k, g in L.groupby("council"):
        p = g.p_oof.to_numpy(float)
        cls = CC.classify(M, p)
        y = (g.label == "stream").to_numpy()
        by[str(k)] = dict(rows=int(len(g)), stream_share=round(float(y.mean()), 4),
                          as_stream=round(float((cls == "stream").mean()), 4),
                          as_drain=round(float((cls == "drain").mean()), 4),
                          correct=round(float(((cls == "stream") & y | (cls == "drain") & ~y).sum() /
                                              max(((cls == "stream") | (cls == "drain")).sum(), 1)), 4))
    rep["by_council"] = by
    # the thresholds at other precision targets (the undecided band widens with the target)
    y_l = (L.label == "stream").to_numpy()
    ok = L.p_oof.notna().to_numpy()
    rep["threshold_table"] = {str(tg): CC.thresholds(L.p_oof.to_numpy(float)[ok], y_l[ok], tg)[2]
                              for tg in (0.8, 0.85, 0.9, 0.95)}
    # every reach, labelled or not: the class share the model would give (the deployed thresholds, full model)
    p_all = CC.predict(M, T)
    c_all = CC.classify(M, p_all)
    rep["all_reaches"] = dict(stream=round(float((c_all == "stream").mean()), 4),
                              drain=round(float((c_all == "drain").mean()), 4),
                              undecided=round(float((c_all == None).mean()), 4))  # noqa: E711
    rep["failed"] = [t for t, _ in bad]
    with open(out / "model.pkl", "wb") as f:
        pickle.dump(M, f)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    L.to_parquet(out / "rows.parquet")
    print(json.dumps({k: rep.get(k) for k in ("labelled", "stream_share", "held_out", "prior_at_0.5", "thresholds",
                                              "all_reaches")}, default=str, indent=1))
    for k, v in sorted(rep["folds"].items()):
        print(f"  {k}: {v} | {by.get(k)}")
    print(f"-> {out / 'model.pkl'}")


if __name__ == "__main__":
    main()
