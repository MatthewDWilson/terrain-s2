"""The braidplain from imagery and the LiDAR (braidplain.py)."""
import numpy as np
from affine import Affine
from shapely.geometry import LineString as L

from terrain_s2 import braidplain as BP


def _scene():
    """100 x 100 cells of 2 m: a bare gravel bed (columns 30-60) on low ground with the river along column 45, and a
    bar of lupins in it (rows 20-40, columns 48-53: grey-green, excess green 14, 1.5 m tall); low growth beside it (columns 61-66); pasture beyond (columns 67-99, green, short, but 1-2 m above
    the bed only from column 75); tall bush (columns 0-29, 15 m canopy); a bare paddock at rows 0-10, columns 85-95
    (bare and low, apart from the bed); a road crossing the bed at rows 50-51."""
    H = W = 100
    rgb = np.zeros((3, H, W), np.float32)
    rgb[:] = np.array([150, 150, 150], np.float32)[:, None, None]          # grey: bare
    green = np.array([80, 140, 60], np.float32)[:, None, None]
    rgb[:, :, 61:] = green
    rgb[:, :, :30] = green
    rgb[:, 0:11, 85:96] = np.array([150, 140, 130], np.float32)[:, None, None]  # the paddock
    z = np.full((H, W), 10.0, np.float32)
    z[:, 75:] = 13.0                                                       # the terrace
    z[0:11, 85:96] = 10.5                                                  # the paddock, low
    dsm = z.copy()
    dsm[:, :30] += 15.0
    dsm[:, 61:67] += 1.5
    rgb[:, 20:41, 48:54] = np.array([86, 102, 104], np.float32)[:, None, None]  # lupins on a bar: grey-green (Waitaha)
    dsm[20:41, 48:54] += 1.5
    hab = z - 10.0
    seeds = np.zeros((H, W), bool)
    seeds[:, 45] = True
    road = np.zeros((H, W), bool)
    road[50:52, :] = True
    return rgb, z, dsm, hab, seeds, road


def test_bare_bed_lupins_in_and_pasture_bush_paddock_road_out():
    rgb, z, dsm, hab, seeds, road = _scene()
    P = dict(BP.DEFAULTS, res=2.0)
    plain, core = BP.plain_mask(rgb, None, z, dsm, hab, seeds, road, P)
    assert core[20, 35] and core[80, 55]                    # the bare bed, both sides of the road
    assert not core[50, 40]                                 # the road itself is not bed
    assert plain[30, 50] and not core[30, 50]               # lupins on a bar in the bed: in, as low vegetation
    assert not plain[30, 63] and not plain[20, 72]          # low growth along the plain's straight edge, pasture: out
    assert not plain[20, 80] and not plain[5, 90]           # the terrace and the bare paddock apart from the bed
    assert not plain[20, 10]                                # tall bush: out


def test_a_greener_survey_measured_from_its_own_bed():
    """The Ashley's imagery (Canterbury 2022) has its bare bed at excess green 11-13, above the Waitaha's limit: the
    limits are above the bed's own greenness (``bed_greenness``), so the bed is found and the pasture still is not."""
    rgb, z, dsm, hab, seeds, road = _scene()
    rgb[1] += 6.0                                                          # excess green +12 everywhere
    P = dict(BP.DEFAULTS, res=2.0)
    plain0, core0 = BP.plain_mask(rgb, None, z, dsm, hab, seeds, road, P)
    assert not core0[20, 35]                                                # a fixed limit misses the bed
    T = Affine(2.0, 0, 0, 0, -2.0, 200)
    eb = BP.bed_greenness(2 * rgb[1] - rgb[0] - rgb[2], (hab <= 1.0) & (dsm - z < 1.0), T,
                          [L([(91, 0), (91, 200)])], dict(P, bp_bed_exg_min_cells=10))
    assert 11 < float(np.median(eb)) < 13
    plain, core = BP.plain_mask(rgb, None, z, dsm, hab, seeds, road, P, exg_bed=eb)
    assert core[20, 35] and core[80, 55] and plain[30, 50]
    assert not plain[20, 72] and not plain[20, 10]


def test_bed_heights_follow_the_river_down():
    """The bed along the centreline falls downstream; heights are measured from the bed of the nearby stations."""
    H = W = 200
    T = Affine(2.0, 0, 0, 0, -2.0, 400)
    X, Y = np.meshgrid(np.arange(W) * 2 + 1, 400 - np.arange(H) * 2 - 1)
    z = (20.0 - 0.01 * X + 0.05 * np.abs(Y - 200)).astype(np.float32)     # a valley falling east, its floor at y 200
    hab = BP.bed_heights(z, T, [L([(0, 200), (400, 200)])], dict(BP.DEFAULTS))
    assert abs(hab[100, 20]) < 0.5 and abs(hab[100, 180]) < 0.5            # on the floor, upstream and down
    assert 7.0 < hab[20, 100] < 9.0                                         # 159 m up the side: about 8 m above
