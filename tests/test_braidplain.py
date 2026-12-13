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


def test_the_bed_runs_on_without_steps_beyond_the_centreline():
    """Between braided reaches (Waitaha) the bed is carried on from the centreline without a step: switching to the
    nearest station 3 sigma from the stations gave straight steps of metres across the bed."""
    H, W = 100, 600
    T = Affine(2.0, 0, 0, 0, -2.0, 200)
    X = np.meshgrid(np.arange(W) * 2 + 1, np.arange(H))[0]
    z = (30.0 - 0.01 * X).astype(np.float32)                               # a bed falling east at 1 %
    hab = BP.bed_heights(z, T, [L([(0, 100), (300, 100)])], dict(BP.DEFAULTS))
    step = np.abs(np.diff(hab[50], axis=0))
    assert step.max() < 0.05                                                # no step along the bed (0.02 a cell)
    assert abs(hab[50, 500]) < 2.0                                          # 700 m on, still near the bed


def test_the_bed_of_a_tributary_from_its_own_lines_on_gravel():
    """A tributary's gravel fan (Waitaha) is metres above the main river: its bed comes from the lines on it where they
    run over gravel (bare or water), from within ``bp_bed_line_radius_m`` (40 m on a steep fan was 2-3 m low), not from
    the main river's centreline or from a line over pasture."""
    H = W = 300
    T = Affine(2.0, 0, 0, 0, -2.0, 600)
    X, Y = np.meshgrid(np.arange(W) * 2 + 1, 600 - np.arange(H) * 2 - 1)
    z = np.where(X < 100, 10.0, 10.0 + 0.05 * (X - 100)).astype(np.float32)  # a fan rising at 5 % east of x 100
    z[Y > 400] += 5.0                                                       # pasture on a terrace beside it
    gravel = np.zeros((H, W), bool)
    gravel[:, :100 // 2] = True
    gravel[100:200, :] = True                                               # the fan's gravel: y 200-400
    main, trib, pasture = L([(50, 0), (50, 400)]), L([(100, 300), (600, 300)]), L([(100, 500), (600, 500)])
    hab0 = BP.bed_heights(z, T, [main], dict(BP.DEFAULTS))
    hab = BP.bed_heights(z, T, [main], dict(BP.DEFAULTS), lines=[trib, pasture], gravel=gravel)
    assert hab0[150, 200] > 10.0                                            # from the main river alone: the fan is high
    assert abs(hab[150, 200]) < 0.5 and abs(hab[150, 280]) < 0.5            # from its own line: on its bed
    assert hab[50, 200] > 3.0                                               # the pasture's line makes no bed


def test_a_paddock_browner_than_the_bed_is_not_bare():
    """Dry and ploughed paddocks at the Waitaha's bed level are as grey-green as the bed in excess green but browner
    (red - blue 15-25 above the bed's): with the bed's brownness (``bed_brownness``) they are out; a brown bed (the
    Otaki's) stays in."""
    rgb, z, dsm, hab, seeds, road = _scene()
    rgb[2, :, 30:61] -= 3.0                                                 # gravel: blue a little under green
    rgb[:, 60:100, 61:75] = np.array([170, 160, 145], np.float32)[:, None, None]   # a dry paddock beside the bed, low
    dsm[60:100, 61:67] = z[60:100, 61:67]
    P = dict(BP.DEFAULTS, res=2.0)
    T = Affine(2.0, 0, 0, 0, -2.0, 200)
    flat = (hab <= 1.0) & (dsm - z < 1.0)
    cl = [L([(91, 0), (91, 200)])]
    rbb = BP.bed_brownness(rgb, flat, T, cl, dict(P, bp_bed_exg_min_cells=10))
    plain0, core0 = BP.plain_mask(rgb, None, z, dsm, hab, seeds, road, P)
    plain, core = BP.plain_mask(rgb, None, z, dsm, hab, seeds, road, P, rb_bed=rbb)
    assert core0[80, 68]                                                    # without: the paddock joins the bed
    assert not plain[80, 68] and core[20, 35] and core[80, 55]
    brown = rgb.copy()
    brown[:, :, 30:61] += np.array([15, 0, -15], np.float32)[:, None, None]  # a brown bed: red - blue 30
    rbb = BP.bed_brownness(brown, flat, T, cl, dict(P, bp_bed_exg_min_cells=10))
    plain, core = BP.plain_mask(brown, None, z, dsm, hab, seeds, road, P, rb_bed=rbb)
    assert core[20, 35] and core[80, 55]
