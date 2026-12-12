#!/usr/bin/env python
"""Pass 2 of the catchment reconciliation: one partition from the catchments stage A made independently (pass 1).

    python scripts/reconcile_catchments.py --catchments ~/terrain_data/catchments/c4383 ~/terrain_data/catchments/c8680 \\
        --out ~/terrain_data/catchments/reconciled.gpkg [--write-back]

Each folder holds pass 1's ``catchment.gpkg`` (MfE's polygon) and ``network_a.gpkg`` (layers ``catchment``, the
catchment stage A used, from the LiDAR or MfE's, and ``outlet``). Rules, the same whatever the order:

1. **Merge where outlets drain through another catchment.** Catchment A merges with B when one of A's outlets (a
   catchment may have several mouths, 12 Dec) lies inside B's pass 1 catchment (A drains through B: in an estuary, B's
   flats); the merged group keeps its members' outlets that drain through no other member, the kept member's first. Merged groups take the identity of the member with
   the largest pass 1 area; the others are recorded in ``merged_ids`` and none disappears unreported. An MfE "catchment"
   lying almost wholly on tidal flats or water is the usual case (catch_id 8680 at 4383's outlet, 3 Dec 2026).
2. **Contested ground** (claimed by two groups after merging) goes to the group whose MfE polygon holds it, else to the
   larger group; reported per pair.
3. **Unclaimed ground** (in an MfE polygon of these catchments, claimed by no group: the LiDAR says it drains
   elsewhere) is reported, and left for the neighbour it drains to (pass 1 on that neighbour claims it). With
   ``--unclaimed mfe`` (for when every neighbour has been processed) it goes back to its MfE owner. (Giving it back by
   default undid the LiDAR boundary: 629 ha at 4383, 3 Dec.)

Writes ``--out`` with layers ``catchments`` (id, merged_ids, members, area_km2, area_pass1_km2, source), ``contested``
and ``unclaimed``, and prints a summary. With ``--write-back``, each kept group's folder gets ``catchment_final`` (the
reconciled polygon) and ``outlet_final`` (its outlets, the main one first) in ``catchment.gpkg``, which stage A then uses as they are (a
merged member's folder gets a note instead); rerun stage A on those folders.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(folder):
    import geopandas as gpd
    import pyogrio
    f = Path(folder)
    mfe = gpd.read_file(f / "catchment.gpkg", layer="catchment").to_crs(2193)
    cid = str(mfe.catchment_id.iloc[0]) if "catchment_id" in mfe else f.name
    a = f / "network_a.gpkg"
    layers = {n for n, _ in pyogrio.list_layers(a)} if a.exists() else set()
    poly = gpd.read_file(a, layer="catchment").to_crs(2193).geometry.union_all() if "catchment" in layers \
        else mfe.geometry.union_all()
    src = str(gpd.read_file(a, layer="catchment").source.iloc[0]) if "catchment" in layers else "mfe"
    outs = list(gpd.read_file(a, layer="outlet").to_crs(2193).geometry) if "outlet" in layers else []
    return dict(id=cid, folder=f, mfe=mfe.geometry.union_all(), poly=poly, outlets=outs, source=src)


def reconcile(cats, tol_m=10.0, unclaimed="report"):
    """(groups, contested, unclaimed): groups as dicts with id, members, polygon, outlets, mfe; see the module."""
    from shapely.ops import unary_union

    from terrain_s2.connectivity import _UF
    n = len(cats)
    uf = _UF(n)
    through = {}                                   # (member, outlet number) -> drains through another member
    for i, a in enumerate(cats):
        for k, q in enumerate(a.get("outlets") or []):
            for j, b in enumerate(cats):
                if i != j and b["poly"].buffer(tol_m).contains(q):
                    uf.union(i, j)
                    through[(i, k)] = True
    lab = uf.labels()
    groups = []
    for g in sorted(set(lab)):
        idx = [i for i in range(n) if lab[i] == g]
        mem = [cats[i] for i in idx]
        keep = max(mem, key=lambda c: (c["poly"].area, c["id"]))
        # the group's outlets: its members' that drain through no other member, the kept member's first
        outs = [q for i in sorted(idx, key=lambda i: cats[i] is not keep)
                for k, q in enumerate(cats[i].get("outlets") or []) if not through.get((i, k))]
        groups.append(dict(id=keep["id"], keep=keep, members=sorted(c["id"] for c in mem),
                           merged_ids=sorted(c["id"] for c in mem if c is not keep),
                           poly=unary_union([c["poly"] for c in mem]), mfe=unary_union([c["mfe"] for c in mem]),
                           outlets=outs, area_pass1=sum(c["poly"].area for c in mem)))
    contested = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i], groups[j]
            x = a["poly"].intersection(b["poly"])
            if x.is_empty or x.area < 1.0:
                continue
            to_a = x.intersection(a["mfe"]).difference(b["mfe"])
            to_b = x.difference(to_a)
            if to_b.intersection(b["mfe"]).area < to_b.area * 0.5 and a["poly"].area > b["poly"].area:
                rest = to_b.difference(b["mfe"])
                to_a, to_b = unary_union([to_a, rest]), to_b.intersection(b["mfe"])
            a["poly"], b["poly"] = a["poly"].difference(to_b), b["poly"].difference(to_a)
            contested.append(dict(a=a["id"], b=b["id"], area_m2=round(x.area, 1), to_a_m2=round(to_a.area, 1),
                                  to_b_m2=round(to_b.area, 1), geometry=x))
    claimed = unary_union([g["poly"] for g in groups])
    unclaimed_mode, unclaimed = unclaimed, []
    for g in groups:
        u = g["mfe"].difference(claimed)
        if not u.is_empty and u.area >= 1.0:
            if unclaimed_mode == "mfe":
                g["poly"] = unary_union([g["poly"], u])
            unclaimed.append(dict(owner=g["id"], area_m2=round(u.area, 1), geometry=u))
    return groups, contested, unclaimed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catchments", nargs="+", required=True, help="catchment folders, after stage A (pass 1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--write-back", action="store_true")
    ap.add_argument("--unclaimed", choices=["report", "mfe"], default="report",
                    help="unclaimed MfE ground: report it (default) or give it back to its MfE owner")
    a = ap.parse_args()
    import geopandas as gpd
    cats = [load(f) for f in a.catchments]
    groups, contested, unclaimed = reconcile(cats, unclaimed=a.unclaimed)
    out = Path(a.out)
    if out.exists():
        out.unlink()
    rows = [dict(id=g["id"], merged_ids=",".join(g["merged_ids"]), members=",".join(g["members"]),
                 area_km2=round(g["poly"].area / 1e6, 4), area_pass1_km2=round(g["area_pass1"] / 1e6, 4),
                 source=g["keep"]["source"], geometry=g["poly"]) for g in groups]
    gpd.GeoDataFrame(rows, geometry="geometry", crs=2193).to_file(out, layer="catchments", driver="GPKG")
    if contested:
        gpd.GeoDataFrame(contested, geometry="geometry", crs=2193).to_file(out, layer="contested", driver="GPKG")
    if unclaimed:
        gpd.GeoDataFrame(unclaimed, geometry="geometry", crs=2193).to_file(out, layer="unclaimed", driver="GPKG")
    for g in groups:
        merged = f"; merged: {', '.join(g['merged_ids'])}" if g["merged_ids"] else ""
        print(f"{g['id']}: {g['poly'].area / 1e6:.3f} km2 ({g['keep']['source']}){merged}")
    for c in contested:
        print(f"  contested {c['a']} / {c['b']}: {c['area_m2'] / 1e4:.2f} ha ({c['to_a_m2'] / 1e4:.2f} to {c['a']}, "
              f"{c['to_b_m2'] / 1e4:.2f} to {c['b']})")
    for u in unclaimed:
        print(f"  unclaimed (in {u['owner']}'s MfE polygon, drains elsewhere): {u['area_m2'] / 1e4:.2f} ha"
              + (", given back to it" if a.unclaimed == "mfe" else ", left for its neighbour"))
    if a.write_back:
        for g in groups:
            f = g["keep"]["folder"] / "catchment.gpkg"
            gpd.GeoDataFrame([dict(id=g["id"], merged_ids=",".join(g["merged_ids"]))], geometry=[g["poly"]],
                             crs=2193).to_file(f, layer="catchment_final", driver="GPKG")
            if g["outlets"]:
                gpd.GeoDataFrame([dict(id=g["id"], main=k == 0) for k in range(len(g["outlets"]))],
                                 geometry=g["outlets"], crs=2193).to_file(f, layer="outlet_final", driver="GPKG")
            for c in cats:
                if c["id"] in g["merged_ids"]:
                    (c["folder"] / "MERGED.json").write_text(json.dumps(dict(merged_into=g["id"],
                                                                             folder=str(g["keep"]["folder"]))))
        print("written back: rerun stage A on the kept catchments (their catchment_final is used as is)")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
