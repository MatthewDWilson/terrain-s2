import numpy as np
from shapely.geometry import LineString as L, Point

from terrain_s2 import centrelines as CL


def _sampler(zfun):
    return lambda xy: zfun(np.asarray(xy)[:, 0], np.asarray(xy)[:, 1])


def _trapezoid(x, y):
    """A channel along y = 0: flat bed 6 m wide with a thalweg notch at y = 2.5, banks rising to 1 m at |y| = 5."""
    z = np.clip((np.abs(y) - 3.0) * 0.5, 0.0, 1.0)
    return np.where(np.abs(y - 2.5) < 0.5, -0.05, z)


def _braided(x, y):
    """A braided bed between stopbanks at |y| = 200 (3 m), threads at y = -150, -60, 30, 120, bars 0.2 m, an island
    1.5 m high at 60 < y < 100, the land outside lower than the bed; sloping down along x."""
    a = np.abs(y)
    z = np.full(np.shape(y), 0.2)
    for c in (-150.0, -60.0, 30.0, 120.0):
        z = np.where(np.abs(y - c) < 5.0, -0.5, z)
    z = np.where((y > 60) & (y < 100), 1.5, z)
    z = np.where((a >= 200) & (a < 206), 3.0, z)
    z = np.where(a >= 206, -1.0, z)
    return z - 0.002 * x


def _floodplain_river(x, y):
    """One river 20 m wide with banks 0.6 m high on a flat floodplain to |y| = 600."""
    a = np.abs(y)
    return np.where(a < 10, -0.6 + 0.01 * a, 0.0) + np.where(a > 600, 5.0, 0.0)


def test_an_open_channel_line_moves_to_the_middle_between_the_banks():
    g = L([(0, 2.5), (200, 2.5)])
    new, att, ext, rep = CL.centrelines([g], ["stream"], [np.nan], [np.nan], _sampler(_trapezoid), {})
    assert att["centreline"][0] == "channel centre" and not att["braided"][0]
    ys = np.array(new[0].coords)[:, 1]
    assert np.abs(ys).max() < 0.5
    assert abs(att["extent_width_m"][0] - 10.0) <= 1.0
    assert 2.0 <= att["centre_shift_m"][0] <= 3.0
    assert ext and ext[0]["kind"] == "channel"


def test_a_braided_line_moves_to_the_centre_of_the_braidplain():
    g = L([(0, -150), (2000, -150)])
    new, att, ext, rep = CL.centrelines([g], ["river"], [10.0], [np.nan], _sampler(_braided), {})
    assert att["braided"][0] and att["centreline"][0] == "braidplain centre"
    assert att["braid_threads"][0] >= 3
    ys = np.array(new[0].coords)[:, 1]
    assert np.abs(ys).max() < 5.0
    assert 380 <= att["extent_width_m"][0] <= 400
    assert rep["braided"] == 1


def test_a_braided_river_in_pieces_with_a_thalweg_crossing_the_bed():
    """Three pieces: along one side of the bed, across it at a sharp turn, then along the other side (as the Ashley's
    line did); the new line is near the middle, not much longer than the bed, and the pieces still join."""
    pieces = [L([(0, -150), (1500, -150)]), L([(1500, -150), (1520, 120)]), L([(1520, 120), (3000, 120)])]
    new, att, ext, rep = CL.centrelines(pieces, ["river"] * 3, [10.0] * 3, [np.nan] * 3, _sampler(_braided), {})
    assert att["braided"].all()
    for g in new:
        xy = np.array(g.coords)
        inner = (xy[:, 0] > 300) & (xy[:, 0] < 2700)
        assert np.abs(xy[inner, 1]).max() < 10.0
    assert Point(new[0].coords[-1]).distance(Point(new[1].coords[0])) < 1e-6
    assert Point(new[1].coords[-1]).distance(Point(new[2].coords[0])) < 1e-6
    assert sum(g.length for g in new) < 3000 * 1.05
    assert len(ext) == 3


def test_chains_follow_the_straightest_continuation():
    a, b = L([(0, 0), (10, 0)]), L([(20, 0), (10, 0)])                # b drawn the other way
    c, d = L([(20, 0), (30, 1)]), L([(20, 0), (25, -8)])                # at (20, 0): c continues b, d turns off
    ch = CL._chains([a, b, c, d], [0, 1, 2, 3], 0.5)
    assert [[i for i, _ in x] for x in ch] == [[0, 1, 2], [3]]          # longest first
    assert dict(ch[0])[1] != dict(ch[0])[0]                             # b reversed relative to a


def test_braids_inside_the_braidplain_are_absorbed_and_tributaries_rejoined():
    a, b = L([(0, -150), (1000, -150)]), L([(1000, -150), (3000, -150)])    # the river, along one thread
    braid = L([(1000, -150), (1200, 30), (2500, 30)])                        # a braid leaving it
    trib = L([(2500, 300), (2500, 30)])                                      # a stream from outside, onto the braid
    new, att, _, rep = CL.centrelines([a, b, braid, trib], ["river", "river", "river", "stream"], [10.0] * 4,
                                      [np.nan] * 4, _sampler(_braided), {})
    assert list(att["absorbed"]) == [False, False, True, False]
    assert att["braided"][0] and att["braided"][1]
    end = Point(new[3].coords[-1])
    assert end.distance(new[1]) < 1e-6 and abs(end.y) < 10.0
    assert rep["absorbed"] == 1


def test_mapped_pieces_of_a_braided_river_that_did_not_meet_are_joined():
    a, b = L([(0, -150), (1400, -150)]), L([(1460, -150), (3000, -150)])     # 60 m apart in the bed
    new, att, _, rep = CL.centrelines([a, b], ["river", "river"], [10.0] * 2, [np.nan] * 2, _sampler(_braided), {})
    assert att["braided"].all() and rep["braid_joins"] == 1
    assert min(Point(new[0].coords[-1]).distance(new[1]), Point(new[1].coords[0]).distance(new[0])) < 1e-6


def test_a_single_river_on_a_wide_floodplain_is_not_braided():
    g = L([(0, 3), (1000, 3)])
    new, att, ext, rep = CL.centrelines([g], ["river"], [np.nan], [np.nan], _sampler(_floodplain_river), {})
    assert not att["braided"][0]
    assert att["centreline"][0] == "channel centre"
    assert np.abs(np.array(new[0].coords)[:, 1]).max() < 1.0


def test_a_wide_bed_with_threads_but_no_fall_is_not_braided():
    """The lower Avon (11 Dec): a flat floodplain with ponds passes the width and thread tests, but has no fall."""
    g = L([(0, -150), (2000, -150)])
    flat = lambda x, y: _braided(x, y) + 0.002 * x
    new, att, ext, rep = CL.centrelines([g], ["river"], [10.0], [np.nan], _sampler(flat), {})
    assert not att["braided"][0] and att["centreline"][0] != "braidplain centre"
    assert np.abs(np.array(new[0].coords)[:, 1] + 150).max() < 10.0     # stays on its own channel


def test_flow_paths_and_channels_too_narrow_stay():
    g = L([(0, 2.5), (200, 2.5)])
    new, att, _, _ = CL.centrelines([g], ["flow path"], [np.nan], [np.nan], _sampler(_trapezoid), {})
    assert new[0].equals(g) and att["centreline"][0] == "unchanged"
    narrow = lambda x, y: np.clip(np.abs(y - 2.5), 0, 1.0)                    # a V ditch 2 m wide
    new, att, _, _ = CL.centrelines([g], ["drain"], [np.nan], [np.nan], _sampler(narrow), {})
    assert att["centreline"][0] == "unchanged"


def test_connections_are_kept_when_lines_move():
    a = L([(0, 2.5), (200, 2.5)])                    # moved
    b = L([(200, 2.5), (300, 2.5)])                  # moved, downstream of a
    trib = L([(100, 60), (100, 2.5)])                # a flow path meeting a part-way: not moved
    side = L([(300, 2.5), (300, -60)])               # a flow path from b's end: not moved
    new, att, _, _ = CL.centrelines([a, b, trib, side], ["stream", "stream", "flow path", "flow path"],
                                    [np.nan] * 4, [np.nan] * 4, _sampler(_trapezoid), {})
    assert list(att["centreline"]) == ["channel centre", "channel centre", "unchanged", "unchanged"]
    assert Point(new[0].coords[-1]).distance(Point(new[1].coords[0])) < 1e-6
    assert Point(new[2].coords[-1]).distance(new[0]) < 1e-6           # the tributary ends on the moved line
    assert new[2].coords[0] == trib.coords[0]
    assert Point(new[3].coords[0]).distance(Point(new[1].coords[-1])) < 1e-6
    assert np.abs(new[0].coords[-1][1]) < 0.5


def test_a_moved_line_meeting_an_unmoved_line_part_way_stays_on_it():
    a = L([(0, 2.5), (200, 2.5)])                    # moved
    host = L([(200, -60), (200, 60)])                # a flow path across a's end: not moved
    new, att, _, _ = CL.centrelines([a, host], ["stream", "flow path"], [np.nan] * 2, [np.nan] * 2,
                                    _sampler(_trapezoid), {})
    assert att["centreline"][0] == "channel centre"
    assert Point(new[0].coords[-1]).distance(host) < 1e-6
    assert new[1].equals(host)


def test_lines_it_cannot_read_are_passed_through():
    from shapely.geometry import MultiLineString
    m = MultiLineString([[(0, 2.5), (50, 2.5)], [(60, 2.5), (100, 2.5)]])
    g = L([(0, 2.5), (200, 2.5)])
    new, att, _, rep = CL.centrelines([m, None, g], ["stream"] * 3, [np.nan] * 3, [np.nan] * 3, _sampler(_trapezoid),
                                      {})
    assert new[0] is m and new[1] is None and att["centreline"][2] == "channel centre"
    assert rep["km"]["unchanged"] == 0.0


def test_extents():
    from terrain_s2.centrelines import braid_extent, channel_extent
    y = np.arange(-20, 21, 1.0)
    e = channel_extent(_trapezoid(np.zeros_like(y), y + 2.5), dict(CL.DEFAULTS))
    assert e is not None and 10 <= (e[1] - e[0]) <= 11                 # banks at y = +-5, sampled at half metres
    y = np.arange(-600, 601, 1.0)
    l_, r_, th = braid_extent(_braided(np.zeros_like(y), y), -0.5, dict(CL.DEFAULTS))
    assert th == 4 and y[l_] <= -195 and y[r_] >= 195


def test_a_tributary_reaches_the_river_through_the_braids():
    """Waitaha (Matt, 13 Dec): a tributary ending on a braid at the braidplain's edge goes on along the braid to the
    river, not by a straight step 350 m to the centreline; a braid no route uses stays absorbed."""
    river = L([(0, 0), (1000, 0)])
    centre = L([(0, 50), (1000, 50)])                     # the braidplain centreline, 50 m from the river's old line
    braid = L([(300, 400), (400, 200), (500, 0)])         # from the plain's edge to the river
    dead = L([(300, 400), (100, 400)])                    # another braid, leading nowhere
    trib = L([(300, 800), (300, 400)])
    lines = [river, braid, trib, dead]
    new = [centre, braid, trib, dead]
    gone = np.array([False, True, False, True])
    braided = np.array([True, False, False, False])
    routed = CL._braid_routes(lines, new, gone, braided, dict(CL.DEFAULTS))
    assert list(routed) == [False, True, False, False] and list(gone) == [False, False, False, True]
    assert new[1].coords[0] == (300, 400) and Point(new[1].coords[-1]).distance(Point(500, 50)) < 1e-6
    # no braid leads nearer than the tributary's own end: nothing kept, the straight step as before
    far = [river, L([(300, 400), (300, 600)]), trib]
    gone2 = np.array([False, True, False])
    r2 = CL._braid_routes(far, [centre, far[1], trib], gone2, np.array([True, False, False]), dict(CL.DEFAULTS))
    assert not r2.any() and gone2[1]


def test_a_line_entering_the_braidplain_gets_a_braid_connection():
    """Matt (13 Dec): a tributary reaching the braidplain is cut where it enters it and joined across the plain to the
    centreline by a straight braid connection, downstream at a moderate angle (no sharp turn, never upstream); the
    river going on is left to the reconnection."""
    from shapely.geometry import box
    river, centre = L([(0, 0), (1000, 0)]), L([(0, 0), (1000, 0)])     # flowing east
    trib = L([(300, 600), (300, 150)])                                   # from the north, into the plain
    up = L([(-300, 0), (0, 0)])                                          # the river above the braided reach
    plain = box(0, -200, 1000, 200)
    lines, new = [river, trib, up], [centre, trib, up]
    conns, done = CL._connections(lines, new, np.zeros(3, bool), np.array([True, False, False]), plain,
                                  dict(CL.DEFAULTS))
    assert len(conns) == 1 and done == {(1, 1)}
    assert Point(new[1].coords[-1]).distance(Point(300, 200)) < 1e-6          # cut at the plain's edge
    c = conns[0]["geometry"]
    assert c.coords[0] == (300, 200) and abs(c.coords[-1][1]) < 1e-6 and 350 <= c.coords[-1][0] <= 500
    assert conns[0]["turn"] < 45 and conns[0]["join"] < 75


def test_a_line_leaving_the_braidplain_gets_a_braid_connection_from_upstream():
    """A side channel flowing out of the plain from an absorbed braid (Waitaha: their starts jumped across the plain to
    the centreline) keeps its course and is joined from a centreline point upstream, flowing out; a channel head in
    the plain (on no braid) is left as a source."""
    from shapely.geometry import box
    river, centre = L([(0, 0), (1000, 0)]), L([(0, 0), (1000, 0)])
    braid = L([(450, 60), (600, 150)])                                   # absorbed
    out = L([(600, 150), (600, 600)])                                    # from the braid, leaves north
    head = L([(800, 150), (800, 600)])                                   # a source in the plain
    up = L([(-300, 0), (0, 0)])
    plain = box(0, -200, 1000, 200)
    lines, new = [river, out, up, braid, head], [centre, out, up, braid, head]
    gone = np.array([False, False, False, True, False])
    conns, done = CL._connections(lines, new, gone, np.array([True, False, False, False, False]), plain,
                                  dict(CL.DEFAULTS))
    assert len(conns) == 1 and done == {(1, 0)} and conns[0]["flow"] == "out of the plain"
    assert new[1] == out                                                    # its own course kept
    c = conns[0]["geometry"]
    assert abs(c.coords[0][1]) < 1e-6 and 400 <= c.coords[0][0] <= 600 and c.coords[-1] == (600, 150)
    assert conns[0]["turn"] < 60 and conns[0]["join"] < 75


def test_no_long_jump_to_the_centreline_from_an_absorbed_braid():
    """With the braidplain mapped, a line left on an absorbed braid far from the centreline (no braid connection could
    be made) stays where it was rather than jumping there in a straight line (Matt, 13 Dec)."""
    centre_old, centre = L([(0, 0), (1000, 0)]), L([(0, 10), (1000, 10)])
    braid = L([(300, 300), (500, 250)])                                  # absorbed
    trib = L([(300, 700), (300, 300)])                                   # ends on the braid, 290 m off the centre
    lines, new = [centre_old, braid, trib], [centre, braid, trib]
    moved, gone, braided = np.array([True, False, False]), np.array([False, True, False]), np.array([True, False, False])
    rep = {}
    out = CL._reconnect(lines, new, moved, 2.0, gone=gone, braided=braided, max_jump=100.0, rep=rep)
    assert out[2].coords[-1] == (300, 300) and rep["unjoined"] == 1
    out = CL._reconnect(lines, [centre, braid, trib], moved, 2.0, gone=gone, braided=braided)
    assert abs(out[2].coords[-1][1] - 10) < 1e-6                         # without the limit: the old jump


def test_a_braid_connection_goes_round_a_bush_island():
    """Waitaha (13 Dec): connections crossed a bush island in the plain; one must stay on the plain."""
    from shapely.geometry import box
    river, centre = L([(0, 0), (1000, 0)]), L([(0, 0), (1000, 0)])
    trib = L([(300, 600), (300, 150)])
    up = L([(-300, 0), (0, 0)])
    island = box(310, 30, 600, 170)                                      # bush, across every downstream diagonal
    plain = box(0, -200, 1000, 200).difference(island)
    lines, new = [river, trib, up], [centre, trib, up]
    conns, _ = CL._connections(lines, new, np.zeros(3, bool), np.array([True, False, False]), plain,
                               dict(CL.DEFAULTS))
    assert len(conns) == 1
    c = conns[0]["geometry"]
    assert c.difference(plain).length <= CL.DEFAULTS["bc_outside_m"]
    assert conns[0]["turn"] <= CL.DEFAULTS["bc_max_turn_deg"]
