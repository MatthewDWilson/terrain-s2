"""Tests for channel_matching: each channel represented once (step 2, 10 Dec 2026)."""
import numpy as np
from shapely.geometry import LineString

from terrain_s2 import channel_matching as M


def test_parallel_copy_matched_tributary_not():
    main = LineString([(0, 0), (200, 0)])
    copy = LineString([(10, 3), (190, 3)])                  # the same channel 3 m off
    trib = LineString([(100, 1), (100, 150)])               # meets it at a right angle
    parts, mm = M.unmatched_parts([copy, trib], [main])
    assert [i for i, _ in parts] == [1]                      # the copy is matched whole, the tributary kept whole
    assert abs(parts[0][1].length - 149) < 1.0
    assert mm[0] > 170 and mm[1] == 0


def test_partial_overlap_keeps_the_rest_attached():
    main = LineString([(0, 0), (200, 0)])
    b = LineString([(0, 2), (100, 2), (100, 80)])          # along main for 100 m, then away from it for 78 m
    parts, _ = M.unmatched_parts([b], [main])
    assert len(parts) == 1
    g = parts[0][1]
    assert 75 < g.length < 90
    assert min(g.distance(main), LineString(g.coords[:2]).distance(main)) < 0.01   # extended to the main line


def test_priority_keeps_the_first_of_two_copies():
    a = LineString([(0, 0), (100, 0)])
    b = LineString([(0, 0.5), (100, 0.5)])
    geoms = [a, b]
    parts, _ = M.unmatched_parts(geoms, geoms, src_rank=[0, 1], tgt_rank=[0, 1], same=True)
    assert [i for i, _ in parts] == [0]
    parts, _ = M.unmatched_parts(geoms, geoms, src_rank=[1, 0], tgt_rank=[1, 0], same=True)
    assert [i for i, _ in parts] == [1]


def test_stepped_raster_line_matched():
    # a channel at about 20 degrees drawn on the 1 m raster (unit steps), and a smooth line along it 2 m off
    xs, ys, x, y = [0.0], [0.0], 0, 0
    for k in range(150):
        x += 1
        xs.append(x); ys.append(y)
        if k % 3 == 2:
            y += 1
            xs.append(x); ys.append(y)
    step = LineString(zip(xs, ys))
    smooth = LineString([(0, 2), (150, 52)])
    parts, mm = M.unmatched_parts([step], [smooth])
    assert parts == [] and mm[0] > 0.9 * step.length
    short = LineString([(10, 5), (11, 6), (12, 6)])          # under match_dir_m: on distance alone
    assert M.unmatched_parts([short], [smooth])[0] == []


def test_distance_and_angle_limits():
    main = LineString([(0, 0), (200, 0)])
    far = LineString([(0, 10), (200, 10)])                  # 10 m away: another channel
    oblique = LineString([(0, 0), (100, 100)])              # 45 degrees from main
    parts, _ = M.unmatched_parts([far, oblique], [main], dict(match_dist_m=6.0, match_angle_deg=30.0))
    assert sorted(i for i, _ in parts) == [0, 1]


def test_prune_fragments():
    main = LineString([(0, 0), (300, 0)])                   # routed: never removed
    stub = LineString([(50, 0), (50, 5)])                   # 5 m detected stub off main (an anchored end)
    branch = LineString([(150, 0), (150, 50)])              # 50 m detected branch: kept
    chain = [LineString([(250, 0), (250, 4)]), LineString([(250, 4), (250, 8)]), LineString([(250, 8), (250, 12)])]
    long_chain = [LineString([(200, 0), (200, 10)]), LineString([(200, 10), (200, 20)]),
                  LineString([(200, 20), (200, 30)])]
    alone = LineString([(0, 100), (10, 100)])               # isolated 10 m piece
    head = LineString([(300, 0), (305, 0)])                 # a short routed head: not removable
    geoms = [main, stub, branch, *chain, *long_chain, alone, head]
    removable = [False, True, True, True, True, True, True, True, True, True, False]
    keep, n = M.prune_fragments(geoms, removable, dict(fragment_min_m=20.0))
    assert keep.tolist() == [True, False, True, False, False, False, True, True, True, False, True]
    assert n == 5


def test_source_shares():
    a = LineString([(0, 0), (100, 0)])
    osm = [LineString([(0, 1), (50, 1)]), LineString([(500, 500), (600, 500)])]
    sh = M.source_shares([a], dict(osm=osm, council=[]))
    share, best = sh["osm"]
    assert 0.45 < share[0] < 0.56 and best[0] == 0
    assert sh["council"][0][0] == 0


def test_runs_merge_short():
    d = np.arange(0, 101, 2.0)
    ind = np.r_[np.zeros(20, bool), np.ones(5, bool), np.zeros(26, bool)]   # a 10 m matched blip
    assert M.runs(d, ind, 20.0) == [(0.0, 100.0, False)]
