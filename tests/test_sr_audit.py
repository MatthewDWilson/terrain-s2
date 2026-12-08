"""scripts/sr_audit.py offline: fake STAC catalogues (one capture area, one tile-footprint survey), fake imagery and
otCatalog replies, a land polygon file. No network."""
import importlib.util
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from terrain_s2 import grid  # noqa: E402

pytest.importorskip("geopandas")
spec = importlib.util.spec_from_file_location("sr_audit", ROOT / "scripts" / "sr_audit.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

E, I = A.ELEV_ROOT, A.IMAGERY_ROOT
SHEET = "BW24"
T1, T2 = "BW24_10000_0101", "BW24_10000_0102"        # top-left tiles of the sheet


def _ll_box(bounds_2193):
    from rasterio.warp import transform_bounds
    w, s, e, n = transform_bounds("EPSG:2193", "EPSG:4326", *bounds_2193, densify_pts=21)
    return {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}}]}


def _coll(slug, start, end, items=(), assets=None):
    return {"type": "Collection", "linz:slug": slug, "title": slug, "license": "CC-BY-4.0", "updated": end,
            "extent": {"spatial": {"bbox": [[0, 0, 0, 0]]}, "temporal": {"interval": [[start, end]]}},
            "links": [{"rel": "item", "href": f"./{t}.json"} for t in items], "assets": assets or {}}


class FakeHttp:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def json(self, url, params=None, source=None, **kw):
        self.calls.append(url)
        if url == A.OT_CATALOG:
            return self.docs[("ot", params["include_federated"])]
        return self.docs[url]

    def get(self, url, params=None, source=None, ext="json", **kw):
        raise IOError("no network in tests")


@pytest.fixture
def setup(tmp_path):
    import geopandas as gpd
    from shapely import box
    b1, b2 = grid.tile_bounds(T1), grid.tile_bounds(T2)
    # land: tiles T1 and T2 entirely
    land = tmp_path / "land.gpkg"
    gpd.GeoDataFrame(geometry=[box(b1[0], b1[1], b2[2], b2[3])], crs=2193).to_file(land)
    # survey A: capture area = west half of T1; survey B: tile footprint T2 (whole tile); national ignored
    half = (b1[0], b1[1], (b1[0] + b1[2]) / 2, b1[3])
    docs = {
        E + "catalog.json": {"links": [
            {"rel": "child", "href": "./canterbury/survey-a_2020/dem_1m/2193/collection.json"},
            {"rel": "child", "href": "./canterbury/survey-b_2015/dem_1m/2193/collection.json"},
            {"rel": "child", "href": "./canterbury/survey-b_2015/dsm_1m/2193/collection.json"},
            {"rel": "child", "href": "./new-zealand/new-zealand/dem_1m/2193/collection.json"}]},
        E + "canterbury/survey-a_2020/dem_1m/2193/collection.json":
            _coll("survey-a_2020", "2020-01-01T00:00:00Z", "2020-03-01T00:00:00Z", [T1],
                  {"capture_area": {"href": "./capture-area.geojson", "roles": ["metadata"]}}),
        E + "canterbury/survey-a_2020/dem_1m/2193/capture-area.geojson": _ll_box(half),
        E + "canterbury/survey-b_2015/dem_1m/2193/collection.json":
            _coll("survey-b_2015", "2015-01-01T00:00:00Z", "2015-02-01T00:00:00Z", [T2]),
        I + "catalog.json": {"links": [{"rel": "child", "href": "./canterbury/canterbury_2023_0.3m/rgb/2193/collection.json"},
                                       {"rel": "child", "href": "./new-zealand/new-zealand_2020_10m/rgb/2193/collection.json"}]},
        I + "canterbury/canterbury_2023_0.3m/rgb/2193/collection.json":
            _coll("canterbury_2023_0.3m", "2023-01-01T00:00:00Z", "2023-04-01T00:00:00Z", [T1, T2]),
        ("ot", "false"): {"Datasets": [{"Dataset": {"alternateName": "NZ20_Cant", "name": "survey-a_2020",
                                                     "identifier": {"value": "OTLAS.1.2193.1"}}}]},
        ("ot", "true"): {"Datasets": [{"Dataset": {"alternateName": "Research_2012", "name": "A research survey",
                                                    "identifier": {"value": "X.1"}}}]},
    }
    args = Namespace(out=str(tmp_path / "out"), cache=str(tmp_path / "cache"), land=str(land), sheets=[SHEET],
                     cop30="none", imagery=True, ot=True, ot_pause=0.0, max_gsd=1.0, workers=2, refresh=False,
                     elevation_root=E, imagery_root=I)
    return args, FakeHttp(docs), b1


def test_audit_offline(setup):
    args, http, b1 = setup
    r = A.run(args, http=http, log=lambda *a: None)
    s = r["summary"]
    tile_km2 = (b1[2] - b1[0]) * (b1[3] - b1[1]) / 1e6
    assert s["n_land_tiles"] == 2
    assert s["land_km2"] == pytest.approx(2 * tile_km2, rel=1e-3)
    # half of T1 from the capture area, all of T2 from tile footprints
    assert s["lidar_km2"] == pytest.approx(1.5 * tile_km2, rel=1e-2)
    assert s["gap_km2"] == pytest.approx(0.5 * tile_km2, rel=2e-2)
    assert s["lidar_geometry_sources"] == {"capture_area": 1, "tiles": 1}
    assert s["n_tiles_with_gap"] == 1 and s["n_tiles_all_gap"] == 0
    assert s["gap_km2_by_imagery_gsd"] == {"0.3 m": pytest.approx(0.5 * tile_km2, rel=2e-2)}
    assert [d["name"] for d in s["ot_datasets_not_in_linz"]] == ["Research_2012"]
    assert not any("new-zealand/new-zealand" in u for u in http.calls)       # national mosaic not read
    import geopandas as gpd
    t = gpd.read_file(r["paths"]["gpkg"], layer="tiles").set_index("tile_id")
    assert t.loc[T1, "lidar_latest"] == "survey-a_2020" and t.loc[T1, "img_latest_gsd_m"] == 0.3
    assert t.loc[T2, "gap_share"] == pytest.approx(0.0, abs=1e-6)
    assert Path(r["paths"]["md"]).read_text(encoding="utf-8").startswith("# SR-A0 coverage audit")


def test_cop30_names_and_cells():
    assert A.cop30_name(-44, 172) == "Copernicus_DSM_COG_10_S44_00_E172_00_DEM"
    assert A.cop30_name(5, -3) == "Copernicus_DSM_COG_10_N05_00_W003_00_DEM"
    cells = A.cop30_cells(grid.tile_bounds("BW24_10000_0101"))
    assert all(-48 <= la <= -34 and 166 <= lo <= 179 for la, lo in cells) and 1 <= len(cells) <= 4


def test_terrain_stats():
    import numpy as np
    z = np.tile(np.arange(100, dtype="float32") * 30.0 * np.tan(np.radians(20)), (50, 1)) + 10
    st = A.terrain_stats(z)
    assert st["slope_mean"] == pytest.approx(20, abs=0.5)
    assert st["slope_gt15"] == pytest.approx(1.0) and st["slope_gt30"] == pytest.approx(0.0)
    assert A.terrain_stats(np.zeros((10, 10), "float32"))["cop_valid"] == 0.0     # sea


def test_gsd_from_slug():
    assert float(A.GSD.search("canterbury_2023_0.3m").group(1)) == 0.3
    assert float(A.GSD.search("christchurch_2021_0.075m").group(1)) == 0.075


def test_cop30_statistics_from_cached_tiles(tmp_path):
    """GLO-30 read path (WarpedVRT to NZTM, merge over 1-degree tiles) on synthetic tiles in the cache."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    t = "BW24_10000_0101"
    for la, lo in A.cop30_cells(grid.tile_bounds(t)):
        f = tmp_path / "cop30" / f"{A.cop30_name(la, lo)}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        n = 3600
        z = (np.linspace(0, 1, n, dtype="float32")[None, :] * 1000 + 50).repeat(n, 0)     # ramp west to east
        with rasterio.open(f, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                           transform=from_origin(lo, la + 1, 1 / n, 1 / n)) as d:
            d.write(z, 1)
    tiles = {t: {}}
    A.add_cop30(tiles, "download", tmp_path, http=None, workers=1, log=lambda *a: None)
    st = tiles[t]
    assert st["cop_valid"] > 0.99 and 50 < st["elev_mean"] < 1050
    assert 0 < st["slope_mean"] < 5           # ~1000 m over ~80 km of longitude
