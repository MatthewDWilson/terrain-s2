# terrain-s2 — Design notes (Phase 2a, iteration 2)

**Prepared:** 30 September 2026; **updated** 1 October 2026 (channel network and Test A; SH12 results)
**Relates to:** `EDDIE_terrain_stage2_design.md` (§ refs below), `EDDIE_terrain_plan.md`
**Status:** Tests A and B working on synthetic data and on the SH12 test site (AW27). The SH12
culvert is found by Test A; the Whirinaki bridge is not flagged. Parameters frozen on SH12
(50 labels, two reviews); blind run on a second site (AOI2) scored: Test B 12/28 culverts, Test A
0/1; known culvert found blind. Test A changes for driveway culverts proposed (§6).

---

## 1. Code-base decision

| Component | Choice | Why | Alternatives considered |
|---|---|---|---|
| Raster features (§3) | NumPy/SciPy on CPU; CuPy/cupyx on GPU, behind a two-field backend (`xp`, `ndi`) | `cupyx.scipy.ndimage` mirrors every filter used, so one code path serves both devices. CuPy arrays pass to PyTorch by DLPack for the later CNNs | PyTorch for features: no median filter, and median via `unfold` needs ~2.6 GB per 1.5 M cells at 21 m |
| Depression breaching | Own least-cost breach (Numba), after Lindsay (2016) | Returns each breach **path**; paths become the structures-layer cutlines (§6.2). In-memory, no file round trips | Whitebox `breach_depressions_least_cost` returns only the raster |
| Fill, D8, upstream area | pyflwdir (MIT, Numba) | In-memory; nodata-adjacent cells are outlets, so the sea drains without a land polygon | RichDEM, pysheds (GPL; TR-12 prefers MIT) |
| Cross-check | Whitebox Workflows NG 2.0.6 (MIT/Apache, released June 2026, PyPI wheel) | Independent implementation of the same method | — |
| Channel centrelines | scikit-image `skeletonize`; own spur pruning and gap bridging (Numba) | BSD; conda-forge | — |
| Vectors | shapely 2, geopandas, GeoPackage | As §10 | — |

**Whitebox status (§3 tools list needs updating).** Whitebox has been rewritten as Whitebox
Workflows Next Gen (June 2026, MIT/Apache, soft launch). Its Python API uses category
namespaces with keyword-only calls, e.g.
`env.hydrology.depressions_storage.breach_depressions_least_cost(dem=...)`. It is kept as an
optional cross-check, not a core dependency, until it has matured.

**Cross-check result.** On the synthetic scene both implementations produce the same two
breaches deeper than 0.3 m, at the same places: the culvert (29 vs 28 cells; 5.39 vs 5.28 m)
and the mound (24 cells; 1.13 vs 1.17 m).

## 2. CPU / GPU split and cost

Hydrology (priority queues) is inherently sequential and runs on CPU. Raster features are
data-parallel and run on either device. CPU costs, one core:

| Step | s per M cells |
|---|---|
| Median high-pass 5 / 11 / 21 m | 0.4 / 1.8 / 6.2 |
| Top-hats (any scale; separable min/max) | 0.08 |
| Hessian, σ = 2 / 4 m | 0.09 / 0.14 |
| Openness, 20 m / 50 m, 8 directions | 0.5 / 1.1 |
| Breach + fill + D8 | ≈ 2 |
| Channel network (map, skeleton, ends, gap bridging) | ≈ 3 |
| Test B + Test A evaluation | ≈ 5 |

On the SH12 window (1.5 M cells, Windows workstation CPU) the full run takes 26 s. The default
stack is about 17 s per M cells on one core. A 1:50k tile (≈ 860 M cells) needs
about 4 core-hours, so CPU-only production is feasible with tile parallelism. The GPU mainly
pays off for the median filters and, from Phase 2c, the CNNs. **The GPU path is untested**
(no GPU in the sandbox). Run `pytest tests/test_gpu_parity.py` on the workstation first.

## 3. Algorithm as implemented

1. **Features (§3).** Median relief at 5, 11 and 21 m; white and black top-hats at 21 and 41
   m; Hessian eigenvalue ridge and valley measures; positive and negative openness. Nodata is
   nearest-filled before filtering and re-masked after.
2. **Breach (§3 hydrological).** Pit-flats are found once, then processed in ascending
   elevation. A Dijkstra search runs from each pit to the first cell lower than the pit, or to a
   boundary cell, within 100 m. Cost is the cut cross-section area (m²). Path cells are lowered to
   just below the pit, never raised. Each path is recorded with its maximum cut.
3. **Profile.** Each path with a cut of at least 0.1 m is extended 15 m upstream (main upstream
   flow path) and downstream (D8), on the breached DEM.
4. **Barrier span.** The contiguous path cells with cut > 0.05 m around the deepest cut. This
   gives h_b, L_b, crest elevation, crest width (cells within 0.15 m of the crest), and the
   crossing angle to the raised feature's axis.
5. **Elongation (both tests).** Crest following, after §5.2: from the crest, step 2 m along the
   raised feature's axis, re-centring on the highest top-hat value within ±3 m across it, until
   the feature ends or the crest turns more than 60° from its starting direction. Starting axes
   within ±45° of perpendicular to the path are tried, and the axis is taken from the traced crest
   itself. Elongation = crest run / width at half height; ≥ 3 passes.
6. **Test B.** h_b ≥ 0.3 m, L_b < 60 m, a raised feature (41 m white top-hat ≥ 0.3 m), elongated,
   and a retained pond of depth ≥ 0.3 m and area ≥ 50 m². Each breach also gets a `kind` from the
   channel network (`crossing`: channel both sides; `bank`: channel only downstream, raised axis
   within 30° of it; `overflow`: otherwise) and a vegetation fraction (barrier cells with
   DSM − DEM > 1 m). **`channel_obstruction`** takes precedence: ≥ 95% of the cutline lies within
   5 m of the channel map, i.e. a false barrier inside a channel (typically vegetation over a
   river or drain). These go to their own layer, for DEM conditioning (§6.1). A Test B
   **candidate** excludes `bank`, `channel_obstruction` and vegetation-affected (≥ 50%).
7. **Channel map (§4.1 step 1, unsupervised).** Channel if narrow (valley measure σ 2 m ≥ 0.03
   and 11 m black top-hat ≥ 0.15 m) or wide (valley measure σ 4 m ≥ 0.015, 21 m black top-hat
   ≥ 0.3 m and 11 m ≥ 0.1 m). On slopes > 10%, a channel cell must also have ≥ 1,000 m² upstream
   area. Fragments < 30 m² or with < 25 m of centreline are dropped.
8. **Centrelines and ends (§4.1 step 4).** Skeletonise; prune spurs < 10 m. Segments running
   along a raised feature (within 10 m of it and within 30° of its axis) are cut out when finding
   ends, but remain targets. Each end has a direction (over 8 m) and an approach direction and
   length (over up to 15 m).
9. **Gap bridging (§4.1 step 5).** From each end with a raised feature within 30 m ahead: a
   least-cost search (cost 1 − P_c, floor 0.05) within 60 m, to channel cells more than 150 m
   away along the network and within 60° of the end's direction. A target is accepted only if the
   path crossed a raised feature and rose ≥ 0.3 m above both ends; otherwise the search continues
   through it (so fragments of a broken channel become part of the route).
10. **Test A.** On each bridging path: beds within 5 m of each end; h_b ≥ 0.3 m; barrier span =
    cells above the higher bed + max(0.1 m, 0.25 h_b); 4 m ≤ L_b < 60 m; raised; elongated;
    crossing angle ≥ 45°. `kind` is `crossing` if the channel end approaches the barrier over
    ≥ 10 m at ≥ 45° to its axis; otherwise `bank` (a hop across a bank between parallel channels,
    or a stub). An earlier alternative, "or the channel reached is transverse", admitted five
    SH12 candidates, all labelled "no culvert", and was removed. A Test A **candidate** is a `crossing` and not
    vegetation-affected.
11. **Merge.** Within each test, crests within 10 m are merged; a Test A candidate within 10 m of
    a Test B candidate marks it `A+B`.

## 4. Synthetic validation

The scene is 800 × 600 m at 1 m. It contains a culvert kept as ground under a 4–5 m road
embankment, a removed bridge, a 0.2 m farm-track ford across both channels, a round 2.2 m
mound in the channel, a nodata "sea", and 3 cm noise (12,833 pits). The DSM keeps the bridge
deck.

- **Exactly one candidate:** the culvert, 2 m from truth, passing Tests A and B. h_b 5.4 m,
  L_b 33 m, crest width 8 m (as built), crossing angle 76°, retained pond 14,800 m² / 20,300 m³,
  DSM − DEM 0 on the crest.
- **Not flagged:** the bridge (no breach needed), the fords (cut 0.22–0.27 m), and the mound
  (breach passes around it; not elongated).
- The breached DEM drains completely: 0 unresolved pits; residual fill < 1 µm.
- The culvert is still found with the same scene at 2 m resolution (thresholds in metres).
- With the channel network, the culvert is found by **both** tests (`A+B`): Test A h_b 4.0 m,
  L_b 20 m, crossing angle 88°.

A second scene, `make_divide_scene()`, reproduces the SH12 configuration: a 3 m embankment on a
flat floodplain falling away on both sides, with ditches that start at each toe and drain away,
joined by a culvert. Nothing ponds, so **only Test A** finds it (h_b 3.9 m, crossing angle 90°).
Controls not flagged: a ditch dead-ending at the embankment with nothing opposite, and a ditch
ending in open paddock.

## 4b. Real data: SH12 (AW27 window, 1369 × 1092 m)

**Exit criteria.** The SH12 culvert (1642255.6, 6075854.7) is found by **Test A** 4.2 m away:
h_b 4.9 m, L_b 29 m, crossing angle 88°, elongation 7.8, no vegetation. The Whirinaki bridge
(1642170.4, 6075760.4) is not flagged: no candidate within 26 m.

**Why Test B misses the culvert.** The culvert sits on a DEM drainage divide: the SE ditch
drains south-east along the straight drain and the NW ditch drains north to the river, with
beds within 1 cm of each other. Nothing ponds, so there is nothing to breach. Pipes in flat,
drained floodplains are likely to behave like this generally.

**Labels on the first 18 candidates (Test B, iteration 1; labelled by Matt).** No culverts. Four
classes: stopbank gaps or low points (5), vegetation artefacts (4), slope toes / marshy ground
(4), flow paths or tracks (4); plus #13, a farm track crossing (status open). The vegetation
fraction flags all four vegetation artefacts; `kind = bank` catches three of the five stopbank
gaps. Stopbank gaps are wanted by §5.4 (embankment gaps), not by the structures layer.

**Labels on the 32 candidates of iteration 2.** One culvert (the SH12 culvert, Test A). Classes:
channel hidden by vegetation (7: the main river and drains; not structures, but DEM barriers to
remove), overland flow paths (8), tracks and roads (5), stopbanks and gaps (3), SH12 with drains
both sides but no culvert evident (3, one flagged for field inspection), other (5). First-round
#13 is a farm track passing through a gap in a stopbank (point cloud checked).

**Frozen rules, scored on SH12** (all 50 labels): Test A 4 locations, 1 culvert (precision 1/4);
Test B 14 candidates, 0 culverts; 63 channel obstructions, which absorb all seven "channel hidden
by vegetation" labels. Across both reviews Test B has found no culverts at SH12.

## 4c. Blind test: AOI2 (Whirinaki upper floodplain, AW27 window 1226 × 1247 m)

Run with the parameters frozen on SH12, before the location of the known culvert was given.
29 candidates (Test A 1, Test B 28) and 55 channel obstructions; 23 s on CPU.

**Blind score (labels by Matt).** Test B 12 culverts of 28 (+2 unsure, both stopbank/field-drain
junctions flagged for field inspection): precision 43–50%. Test A 0 of 1. The known culvert (road
over a drainage channel, 1641716.5, 6075208.5) was found blind by Test B. Nine positives are
driveway or field-entrance culverts across the small drains beside the main road (open pipes,
about 20 cm, from Streetview); two are under gravel access roads or drives at drain junctions.
False positives: floodplain micro-relief (elevated areas, slope breaks, vegetated spoil), river
bank trees, a gully.

**Why Test A missed them.** For 7 of the 14 positive/unsure locations a Test A path within 1–6 m
passed every geometric test and failed only the ≥ 10 m approach rule adopted from SH12. Roadside
drains run along the road embankment, so the toe-ditch cut removes them when finding ends; a
driveway culvert joins two pieces of such a ditch, so its ends are stubs. Where the crossing angle
failed (#2 at 43°; #16, #23 at 23°), the crest follower measured the road, not the driveway. The
approach rule overfitted SH12.

**Culvert sizes.** Several NZ councils' vehicle-crossing standards specify a 300 mm minimum
culvert (e.g. Thames-Coromandel, Horowhenua, Rangitikei, Kāpiti); Far North's 2023 Engineering
Standards were not checked. Older field entrances are smaller (≈ 20 cm here). For the structures
layer: diameter unknown from the DEM; a class prior (driveway culvert 0.3 m) with an `assumed`
flag, never a DEM breach (a 1 m breached cell would overstate capacity many times).

## 4d. Test A for ditch-interrupting crossings (attempted, iteration 3)

Changes, all principled and kept (tests pass; no labelled culvert lost at either site):
(a) channel ends from the full centreline as well as the toe-cut one, both kept where they
coincide; (b) barrier axis from the principal direction of the local crest, with a sideways
penalty when re-centring (flat crests), over 1.5 × the half-height width (4–10 m); (c) up to 3
bridging targets per end, one per separate channel, so a cheaper wrong pairing cannot pre-empt
the right one; (d) a target is the end's own channel only if reachable along the network within
5 × the straight-line distance (a paddock-drain loop no longer disqualifies the far side of a
driveway).

**Outcome, after labelling the new candidates.** A real gain: Test A found four more culverts,
all unlabelled when first reported (AOI2: a road crossing over a drain, an industrial-site entrance
and a property entrance over the roadside drain; SH12: a house access track over the roadside
drain). Scores with all labels to date: AOI2 17 of 19 labelled culverts found (two are Matt's added
inventory points), precision 15 / 36 labelled candidates (42%); Test A 3/9, A+B 1/1 (+1 unsure),
Test B 11/26. SH12 2 of 2 culverts found (both Test A), precision 2 / 21 labelled.

**The two misses are caused by the hard exclusion rules.** One was found by Test B (0.78 m) but
removed as `kind = bank` (a drain runs along the road beyond the crossing); the other is a 3 m-thick
crossing that fails Test A's L_b ≥ 4 m and was classed by Test B as `channel_obstruction` (the
channel map reaches within 5 m on both sides). `bank`, `channel_obstruction`, L_b ≥ 4 m and the
approach rule each encode one site's labels; with ~20 positives across two sites they should
become **features for the Phase 2b classifier** rather than gates.

**Earlier report (superseded).** "No measurable gain yet": Test A still co-detected 1 of the 12
AOI2 culverts (#20).
Traced at #6: the driveway crossing *is* now found (end approaching over 15 m, h_b 0.70 m,
kind `crossing`) but fails the crossing angle (39° vs 45°): the barrier axis is still measured
diagonally between driveway and road. Next: measure the barrier orientation at the crest from
the Hessian of the top-hat at the barrier's own scale (ridge direction), not by crest tracing.
New unlabelled candidates: SH12 6, AOI2 11 (`unlabelled.geojson` per site). Test B already finds
every labelled AOI2 culvert, so the combined output misses none of the labelled culverts at
AOI2; at SH12 one "unsure" flow pathway is missed.

## 4e. Stage 1 channel processing (code check, 1 Oct 2026)

- **GeoFabrics** (`rosepearson/GeoFabrics` @ `1ad676f`, Mar 2026): `RiverBathymetryGenerator` takes
  a centreline from a river network (REC: `network_file`, `network_id`, `area_threshold`) or OSM
  (`align_channel_from_osm`), smooths it with a parametric spline, aligns it to the DEM, measures
  widths on cross-sections (`ChannelCharacteristics`), smooths widths/slopes upstream with a
  rolling mean (`upstream_smoothing_factor`), takes flow and Manning's n from the nearest reach,
  and estimates depth by Neal et al. (uniform flow, Manning) and Rupp & Smart (hydraulic
  geometry). The river polygon is built from spline-fitted bank lines of those cross-sections
  (`_create_flat_water_polygon`). Drains and ditches have a separate `WaterwayBedElevationEstimator`.
  At a tight double meander, cross-sections perpendicular to a centreline that cuts the neck sweep
  across it, and the spline-fitted banks enclose both bends: the "pond" in the Smart Ideas DEM.
- **NewZeaLiDAR** (`LukeParky/NewZeaLiDAR@update_sqlalchemy` @ `4b13f20`, GeoFabrics `<=0.10.23`)
  runs only `RawLidarDemGenerator` and `HydrologicDemGenerator`, and `gen_instructions` adds no
  river data. Production DEMs therefore carry no river bathymetry (as the Stage 1 doc says).
- **Smart Ideas** (`FReDT-Smart-Ideas` @ `b18b443`) does not use NewZeaLiDAR's DEM for the
  hydrodynamic model: it reads a pre-generated `$HYDROMT_PATH/river_data/<site>/8m_geofabric.nc`
  (and 4 m roughness/Strahler files). Nothing in the repository produces it. So the channel
  processing was run offline with GeoFabrics, and its instructions (network source, width limits,
  smoothing factor) are not recorded. They are needed to reproduce or replace it.
- **Consequences** (unchanged direction): Stage 2 reads the raw 1 m LiDAR DEM, never a
  bathymetry-burned DEM; a bed estimate, if used, should be driven by Stage 2's channel map
  (centrelines and widths from 1 m, obstructions repaired) instead of a network line; at 8 m,
  narrow channels belong in LISFLOOD-FP sub-grid channels rather than widened burns.

## 4f. Blind test: Waimakariri (Canterbury plains), canterbury2

AOI 3.1 km² (BW24 tile, EPSG:2193 download), code as tuned on SH12 + AOI2. 72 candidates (Test A
15, Test B 50, A+B 7), 67 channel obstructions; 224k pits (cultivated micro-relief; 7–10× the
Northland sites); 65 s on CPU for 4.7 M cells.

**Council inventory** (Waimakariri stormwater, `CLASSIFI_2 = Culvert`; mains excluded): 4 records,
3 distinct (SW013193 duplicates SW002597). Found 2 of 3, both `A+B` within 0–2 m. The miss
(SW002597, culvert under Jacksons Rd near Mill Rd) *was* detected by Test B (h_b 1.64 m, retained
pond 8,500 m², kind `crossing`, crest 3 m from the asset line) and removed only by the vegetation
rule (70% of the barrier under DSM cover; trees to 9 m over the road). Without the hard gates,
recall 3 of 3. Every hard gate has now cost a real culvert on a site it was not tuned on.

**Inventory data notes.** `DIAMETER_m` holds millimetres (0 = unknown); ACQN_DATE 1974-06-01 looks
like a legacy-load placeholder; SW005886 (SH1 Northern Motorway culvert, canterbury1) is recorded as
66.5 m but drawn as 36.3 m; mains touching the AOI edge were clipped on export.

## 4g. Canterbury1 blind, gates removed, and a first ranking model

**canterbury1 (gated, blind).** 81 candidates; council culverts found 1 of 2. The miss is the SH1
Northern Motorway culvert (SW005886; embankment ~2.2 m high, ~25 m crest): Test A paths across it
at the culvert had h_b 1.1–2.3 m, L_b 25–32 m, crossing 64–84°, approach angles 58–72°, and failed
only the ≥ 10 m approach rule (toe-drain stubs 1–8 m long).

**canterbury2 labels.** 27 y / 13 unsure / 32 n of 72 (38% precision; A+B 5/7, A 4/15, B 18/50).
About 20 of the 27 are driveway or field-entrance culverts over roadside drains, none of them in the
council data. A council asset within 10 m of a cutline is not always the same structure (#17).

**Gates removed** (`run_aoi.py --no-gates`: kind, vegetation, approach and L_b ≥ 4 m become
attributes). Recall of labelled or inventory culverts: SH12 4/4 (gated 3/4), AOI2 18/19 (17/19),
canterbury2 council 3/3 (2/3; labelled 40/40 either way), canterbury1 council 2/2 (1/2). Candidates
grow 2–3× (SH12 22 → 87, AOI2 38 → 93, canterbury2 72 → 190, canterbury1 81 → 205). On every
test site, every miss had been caused by a hard gate, not by detection.

**First ranking model** (`scripts/rank_candidates.py`; gradient boosting on 26 features incl. the
former gates; leave-one-site-out, so each site is scored by a model that never saw it): AUC
0.68–0.76; reaching 80% of labelled culverts takes 27 vs ~35 reviews at AOI2 and 45 vs ~51 at
canterbury2; canterbury1's council culverts rank 19 and 56 (first matching candidate each) of 205.
Most useful features: mean DSM − DEM over the barrier, downstream incision. Ranking is now the
bottleneck and is data-limited (~50 positives, three labelled sites; labels exist only for
candidates of earlier, gated runs).

## 4h. Drain network first (revision agreed Oct 2026; in progress)

**Why.** canterbury1's top-30 ranked candidates were 2 culverts, 3 unsure, 25 not. The ranker was
trained on labels of *gated* candidates, so it had no labelled examples of the classes the gates
removed (8 of the top 30 are `kind = bank`), and its main feature (no vegetation over the barrier)
meant "road" at the training sites but "bare field edge" here. The dominant false positive is
"drain probably connects": a drain continuing through a gap with no crossing. Agreed approach:
the drain/stream network is a deliverable in its own right (streams and drains in one dataset,
labelled, with confidence); culverts are a property of *gaps* in it.

**Validation data.** Waimakariri stormwater channels (district-wide, 1,843 lines, 717 km;
`CLASSIFICATION3` = Network Drain / Receiving Waterway, i.e. drain vs stream; widths and depths
empty here). Council scheme channels only: roadside and private drains are mostly absent.

**Baseline channel map vs council channels** (within 5 m): streams 73% / 90% (canterbury1 / 2),
council drains 45% / 50%; 21–24 channel ends per km. Missed drains: canterbury1 shallow and broad
(bed ~0.15 m below surroundings, low curvature, no trees; or filled/piped); canterbury2 under
shelterbelts (median vegetation 6 m). Border-dyke irrigation striping makes blanket threshold
lowering risky.

**Hysteresis mapping** (weak channel evidence kept only where connected to strong channel cells;
`drains.hysteresis_mask`) and **continuity joins** (facing ends within 30 m): council drains 58% /
56%, streams 94% / 92%, 6–8 ends per km. Centreline 15.2 / 12.5 km, of which 29% / 49% lies within
5 m of a council channel (the rest includes roadside and farm drains, possibly some furrows).

**Culverts from the network: not working yet.** (a) Typed gaps between facing ends found 4 of 27
labelled canterbury2 culverts; the raised-feature test is wrong for driveways (they are at field
level; what rises is the drain *bed*), so the gap test should be bed rise alone. (b) Bed-profile
bumps along drains (`drains.bed_bumps`; bed = lowest ground within 1 m of the centreline, bump ≥
0.3 m above the higher reference bed 15 m either side) found 3 of 27; a 2 m bed radius had eroded
narrow driveway crests. (c) Main cause: at most labelled culverts the roadside drain is not in the
network on both sides. Driveways are every 20–40 m, so the drain pieces between them are short,
and the channel map's minimum fragment length (25 m, added for Northland hillside roughness)
removes them before pairing.

**Join before filtering (done).** The drain network now starts from the *unfiltered* channel
evidence (`channels.channel_mask(..., filter_fragments=False)`), applies hysteresis, prunes spurs,
joins facing ends, and only then drops components shorter than 15 m (`drains.build_drain_network`).
Gaps are typed by **bed rise** along the gap (culvert ≥ 0.3 m, continuity < 0.15 m), not by a
raised-feature test. Results (council channels within 5 m; labels within 10 m):

| | canterbury1 | canterbury2 |
|---|---|---|
| council drains / streams found | 62% / 94% | **83%** / 96% |
| centreline (share near a council channel) | 24.4 km (19%) | 20.9 km (35%) |
| culvert candidates (culvert gaps + bed bumps) | 81 | 123 |
| labelled culverts with a candidate | 1 / 2 | **17 / 27** |
| labelled non-culverts with a candidate | 3 / 25 | 3 / 32 |

At canterbury2, 63% of labelled culverts have a drain-based candidate against 9% of labelled
non-culverts. Most candidates are unlabelled (precision unknown); the extra centreline at
canterbury1 needs a visual check against border-dyke striping. Review files:
`<site>_drain_candidates_for_review.geojson`.

**Roads and other context as optional inputs.** The core stays DEM/DSM-only, but optional context
layers can add strong evidence where they exist:
- *Road centrelines* (LINZ NZ Road Centrelines; OSM worldwide): every road–drain intersection is a
  crossing hypothesis (culvert or bridge) regardless of what the DEM shows; this is where the DEM
  evidence is weakest (wide motorway fills, vegetation over roads, roadside drains unmapped on one
  side). Roads also explain raised barriers (Test A) and orient roadside drains (parallel to a road
  within ~15 m).
- *Driveways* are rarely mapped, but property parcels and address points (LINZ) predict them: a
  roadside drain gap in front of an address point is a likely entrance culvert.
- *Rules*: optional inputs act as features and priors, never as the only evidence; provenance and
  positional accuracy are recorded; results are always also reported DEM-only, so the value of each
  layer is measured and the pipeline stays location-agnostic.

## 4i. Network products: channels, crossings, repairs (Oct 2026)

`scripts/run_network.py` (module `products.py`) produces `network.gpkg` per AOI: **channels**
(network branches as lines, with segment features, stream/drain class, `class_confidence`,
`channel_evidence`), **crossings** (culvert candidates: drain-bed rise at gaps and bumps; with roads
also road–drain intersections and drains stopping at a road with a drain opposite; evidence
`dem_h_b`, `veg_frac`, `road_dist_m`; `tier` high/medium/low/bridge_or_open, and `tier_dem_only`),
**repairs** (continuity joins). Roads: LINZ Topo50 centrelines supplied for all four AOIs. NZIS
stopbanks (canterbury1) held back for testing only.

**Crossings vs known culverts** (labels + council culverts; within 10 m):

| site | known | found | high tier | high-tier hits, with roads (DEM only) |
|---|---|---|---|---|
| AOI2 | 18 | 11 | 11 | 11 / 29 (6 / 22) |
| canterbury2 | 31 | 19 | 15 | 15 / 64 (13 / 27) |
| canterbury1 | 4 | 1 | 0 | – |
| SH12 | 3 | 0 | 0 | – |

Roads roughly double the high-tier hits at AOI2. Labelled non-culverts rarely reach the high tier,
but most high-tier candidates are unlabelled. The network approach does not replace Tests A/B:
SH12's culvert (drainage divide under a large embankment; drain ends 52 m apart, 25 m from the
road centreline) is outside the gap and road-end limits. **Next:** crossings = union of network
crossings and Test A/B candidates, evidence from all feeding one tier. The SH12 bridge appears as a
road crossing with bed rise 0.25 m (tier medium; should be bridge_or_open).

**Stream/drain classification: not working yet.** Segments labelled from Waimakariri
`CLASSIFICATION3` (≥ 60% within 5 m of one class): 107 / 124 segments. Leave-one-site-out AUC:
trained model 0.63 / 0.42, hand-set prior 0.46 / 0.77. Causes: branches split at every junction
(947 segments at canterbury1, mostly tiny), so classification is at the wrong unit; D8 upstream
area is unreliable on flat land; two sites. **Next:** classify *reaches* (chains of branches through
junctions, continuing the straightest path), with reach sinuosity, width and network position
(drains feed streams), then calibrate the confidence.

## 4j. Culverts and network together: reaches, culvert links, scored tiers (Oct 2026)

Following Matt's review of §4i: channel type should follow sinuosity (straight → drain), drains
feed streams (rarely the reverse), type rarely changes along a channel, roadside channels are
likely drains, lines must be smoothed and generalised, and SH12 is the key benchmark.

**Network** (`network.py`): a graph of junction and end nodes with skeleton branches as edges.
*Reaches* chain branches through junctions along the straightest continuation (≤ 45°). Accepted
Test A paths (h_b ≥ 0.3 m, kind crossing) are drawn into the network first as *culvert links*,
so channel type and flow continue through culverts. Reaches are smoothed (moving average, ends
fixed at junction centres, so they stay connected) and generalised (0.5 m): 4–5 vertices per
reach instead of one per cell.

**Stream/drain classification at reach level.** Features: bends per 100 m (turns < 45°, i.e.
field-corner turns discounted), share of length in straight runs (≥ 25 m), roadside fraction
(within 20 m of a road and within 25° of parallel), width, incision, length. A transparent prior
from these, then smoothing along the graph (`smooth_on_graph`: short and low-confidence reaches
pulled towards neighbours; an outflow reach pulled harder by the reaches flowing into it; direction
from the bed trend along each reach). Leave-one-site-out against Waimakariri `CLASSIFICATION3`
(length-weighted): prior accuracy 0.86 / 0.72 (AUC 0.96 / 0.91), prior + smoothing 0.86 / 0.76
(0.97 / 0.91); a logistic model trained on the other site 0.88 / 0.58 (0.99 / 0.84). The prior plus
smoothing is the default; the trained model is optional (`--stream-model`). Model coefficients
agree with the rules: straight runs and roadside → drain, width → stream.

**Crossings** = network crossings (gaps, bed bumps, road–drain intersections, road end pairs) ∪
Test A/B candidates (ungated), merged within 8 m, with context: DSM deck over the crossing,
distance to road, network link. **Tiers** from a points score over the evidence that separated 51
labelled culverts from 123 labelled non-culverts across the four sites: within 15 m of a road 2
(84% vs 25%), network evidence (gap, bump or culvert link) 2 (gap 47% vs 2%), ≥ 2 independent
sources 1 (71% vs 21%), road–drain source 1; high ≥ 3, medium ≥ 2, both requiring a barrier ≥ 0.3 m
and no vegetation flag. "On a stream" did not separate (45% vs 57%) and is not used. A road over a
continuous bed with a DSM deck ≥ 2 m is a *bridge*. DEM-only tiers drop the road terms.

| site | crossings high / medium | known culverts found | in high | in high or medium |
|---|---|---|---|---|
| SH12 | 27 / 26 | 3 / 3 | 3 | 3 |
| AOI2 | 40 / 29 | 18 / 18 | 15 | 17 |
| canterbury2 | 69 / 37 | 31 / 31 | 23 | 27 |
| canterbury1 | 37 / 62 | 4 / 4 | 1 | 3 |

**SH12 benchmark** (`tests/test_benchmark_sh12.py`, runs when `TERRAIN_S2_SH12_DIR` holds the
clips): culvert crossing tier high (4.2 m); the network passes through the culvert as one reach;
streams either side (p 0.99 / 0.95; previously stream and drain); SH12 bridge classed `bridge`. All
pass.

**Caveats.** The tier weights come from labels on earlier candidate sets (biased towards what
earlier versions proposed); the review of these crossings is the first unbiased test. Reaches are
still numerous (630–1,045 per site), many short.

## 4k. Closing R1: floodplain, cleaning, rivers, stream/drain fix (Oct 2026)

Matt's review of 4j (labels on 81 reaches and 134 crossings, floodplain only): the network does
not miss channels, but (1) drains are classified as streams (and less often the reverse),
(2) small spurious segments sit disconnected from the network, (3) wide rivers carry several lines.
Agreed: restrict processing to the floodplain with a DEM-only method (no new data requirement).

**Changes.**
- *Floodplain* (`floodplain.py`): HAND (Nobre et al., 2016, via pyflwdir) ≤ 5 m (10 m from §4l) above drainage =
  wide channels (≥ 8 m) or D8 upstream area ≥ 0.1 km²; islands < 1 ha removed, enclosed holes
  < 1 ha filled (not holes touching the window edge). Network and crossings are restricted to the
  floodplain + 50 m; crossings are judged on the buffered floodplain because an embankment crest
  can stand > 5 m above the drainage (the SH12 culvert crest). Floodplain share: SH12 0.51, AOI2
  0.46, canterbury1/2 1.0. `--max-hand 0` disables.
- *Stream/drain*: bends measured on a 3 m-simplified line in 10 m steps (Matt's drains 7 vs
  streams 36 deg/100 m; previously 53 vs 87, the measure picked up centreline wiggles); prior
  re-weighted so straight runs dominate; reaches inside river polygons are streams.
- *Cleaning* (`network.clean_reaches`): drop network components < 50 m, components < 100 m whose
  median incision < 0.4 m, and dangling reaches < 15 m; reaches between junctions and through
  culvert links are kept. 0.5 m removed more spurious reaches at SH12 (25 vs 18 of 28) but two real
  drains (0.44 and 0.66 m deep, one small network); 0.4 m keeps 3 of 4. The evidence overlaps: the
  learned channel model (R3) is the real fix.
- *Rivers* (`network.river_polygons`, `river_centrelines`): channel cells ≥ 8 m wide grown back to the
  full channel, smoothed, as polygons (layer `rivers`); one centreline per river (skeleton of the
  polygon, spurs < 40 m pruned); tributary ends at the edge reconnected to it.
- Crossings must lie within 10 m of the cleaned network or carry Test A / Test B evidence.

**Results** (Matt's labels; council `CLASSIFICATION3`; reach kept = ≥ 50% within 1.5 m):

| measure | before (4j) | now |
|---|---|---|
| Matt's drain reaches classified drain | 0 / 29 | 13 / 19 |
| council stream/drain accuracy by length, canterbury1 / 2 | 0.86 / 0.76 | 0.91 / 0.89 |
| Matt's spurious reaches removed | – | 28 / 50 |
| Matt's real reaches kept | – | 21 / 22 |
| SH12 benchmark | 4 / 4 | 4 / 4 |
| run time SH12 (single run) | 76 s | 39 s |

**Crossings (unchanged in method; now scored on all labels):** labelled crossings in the high tier
are culverts 58% (AOI2), 54% (canterbury1), 71% (canterbury2), 20% (SH12); 78–100% of labelled
culverts are in the high tier. About 100 labelled culverts and 90 non-culverts now exist: enough to
start the learned crossing classifier (methodology review R4).

**Review round 2:** `<site>_crossings_review2.geojson` and `network_<site>_review2.gpkg` (layers
channels, crossings, repairs, rivers, floodplain), with earlier labels carried as `prev_*` fields.

**Flagged, not dropped:** (a) stopbanks and stopbank-like features as an output to be preserved in
coarser meshes (design §5; NZIS stopbank at canterbury1 for testing only; building blocks: raised
features, crest following, stopbank-gap findings of §4a); (b) national data-acquisition machinery
for R3, starting with Waimakariri (§7).

## 4l. Review round 2: oblique stream crossings, floodplain 10 m (Oct 2026)

**Whirinaki (SH12) review:** much improved; 41 further spurious reaches flagged (median 6.3 m,
median incision 0.59 m). 38 of the 41 are short links *between* junctions (25 in small loops),
not dangling or isolated pieces. Pruning short loop links would remove 22 of the flagged reaches
but also 77 unflagged ones, so no further rule was added: we are in a diminishing-returns cycle
(Matt), and these labels go to R3 (learned channel segmentation) instead.

**AOI2 culvert #2** (a stream under a road, labelled "stream across river") was tier high only
through the road evidence; DEM-only it was low, with no network link and `on_stream` false. Cause:
all five Test A paths there were `kind = bank`. The one with a real approach (18.6 m) met the road
at 42.6°, just under the 45° transverse threshold; the stream beyond is at 47.3°. The same
failure mode as the driveway culverts at 39° (§4d). Fix (Matt's rule: a stream either side of a
road heading the same way): a Test A path is also a crossing when the channel *continues* through
the barrier: approach ≥ 10 m, both channels ≥ 30° off the barrier axis, and within 30° of each
other (`continuation_min_deg`, `continuation_max_dev_deg`; records carry `continuation` and
`continuation_angle`). Bank hops between channels running along a barrier still fail. Result:
culvert #2 is high in both tiers, a culvert link in the network, and the reach through it is a
stream (p 0.95). Regression test: `tests/test_benchmark_aoi2.py` (`TERRAIN_S2_AOI2_DIR`).

**Floodplain** default raised from HAND 5 m to 10 m: at 5 m AOI2's floodplain fell short of the
true floodplain, because the drainage reference (an imperfect channel network) is itself
incomplete. Floodplain share: AOI2 0.46 → 0.58, SH12 0.51 → 0.57; canterbury1/2 unchanged (1.0).

**No regressions:** reach, class and crossing scores against all labels are identical to §4k;
SH12 benchmark 4/4; AOI2 benchmark 2/2; unit tests 42 passed.

## 5. Proposed amendments to the Stage 2 design

1. **§4.2 Test A elongation window.** A length-to-width ratio > 3 measured within 30 m caps
   the measurable length at 60 m. Embankments wider than 20 m at the threshold height can
   never pass. *Superseded by item 8.*
2. **§4.2 Test B depression.** Fill-based depression labels give any bump inside a dammed pond
   the whole pond's depth and area. In the synthetic scene, the upstream ford inherited the
   culvert pond's 14,650 m². Proposed: measure the **retained pond** of each barrier, i.e. cells
   connected to the pit below min(crest, fill level) (implemented; flagged if truncated).
3. **§3 local relief.** Use morphological top-hats at embankment scales. They are about 250×
   cheaper than a 41 m median on CPU and preserve planar slopes exactly. Keep the median
   high-pass at ≤ 21 m for channels (the Lidberg input).
4. **§3 tools.** Replace the WhiteboxTools entries with Whitebox Workflows NG (as a cross-check),
   and record the own breach implementation and its reason.
5. **§3 tiling.** An overlap of 128 cells is marginal. It must cover the breach search length
   (100 m) plus the widest filter half-width (~25 m). Proposed: 256 m. Two quantities are not
   local, and need a separate design in the data pipeline:
   - **Upstream area.** Options are a tile-graph accumulation, or a coarse global pass.
   - **Large retained ponds.** These are flagged by `pond_truncated`.
6. **§11 runbook.** The LINZ national 1 m composite is tiled on the **1:50k** grid (e.g. `AW27`,
   ≈ 24 × 36 km); survey collections use 1:10k subtiles. The reader uses windowed reads and
   mosaics neighbours.
7. **§4.1 step 5 gap bridging: all channel ends.** Bridge from every channel end at a raised
   feature, not only downstream-dangling ends. At SH12 both channels *start* at the embankment.
8. **§4.2 elongation.** Measure by crest following (as in §5.2), against the barrier's width at
   half height, with a reach proportional to that width. Tall fills across narrow valleys are not
   penalised; a round mound still scores about 1.
9. **§4.2 test site expectation.** "The SH12 crossing should trigger both tests" is wrong: it can
   trigger only Test A (§4b). Culverts on drainage divides are a Test A-only class.
10. **§4.1 gap bridging: barrier-aware targets and toe ditches.** Accept a target only behind a
    barrier (else continue through it), and cut channel segments running along raised features
    when finding ends, keeping them as targets. Both were needed for SH12 and the synthetic scene.
11. **§4.2 kind and false-positive controls.** Record `kind` (`crossing` / `bank` / `overflow`)
    and the vegetation fraction for both tests; candidates exclude `bank` and vegetation-affected.
    Test A also needs L_b ≥ 4 m (narrower barriers were fences, hedges and spoil banks). Test A's
    requirement of a channel on both sides is not sufficient on its own: banks between parallel
    channels satisfy it.
12. **§4.1 step 1 channel map.** Add the slope/upstream-area condition (GeoNet-style) on slopes
    > 10%, and a 25 m minimum centreline per fragment. Without them, hillside roughness gave about
    three times as many channel ends.
13. **§4.2 L_b limit.** At SH12 the embankment is 29 m thick along the path (52 m toe to toe
    between channel heads). Motorway embankments can exceed 60 m, so the limit should become
    context-dependent (e.g. relative to h_b) rather than fixed.
14. **§4.2–4.3 role of Test B.** At SH12 its value is not culverts but *false barriers inside
    channels* (vegetation over rivers and drains: a §6.1 conditioning product) and embankment gaps
    (§5.4). Record these as kinds and route them to those products; report culvert precision for
    Test A and Test B separately, as §4.3 already asks.
15. **§4.3 classes.** Add `channel_obstruction` (false barrier inside a channel; breach it) and
    distinguish `stopbank_gap`, `track` and `flow_path` within `false_positive`: the labels fall
    into these readily, and they route to different products.

## 6. Next steps

1. **Test A barrier orientation** from the Hessian ridge direction at the barrier's scale (§4d);
   re-score both sites; label the new unlabelled candidates (SH12 6, AOI2 11).
2. **Recall.** Candidates give precision only. An exhaustive inventory of culverts within one AOI
   (e.g. AOI2) would let us measure recall too.
3. **Stage 1 channel processing** (§4e): obtain the GeoFabrics instructions used to make Smart
   Ideas' `8m_geofabric.nc`; decide whether bed estimation moves downstream of Stage 2.
3b. **Drain network (§4h)**: join before length filtering; gap typing by bed rise; bumps; then
    stream/drain labelling with confidence (trained on council `CLASSIFICATION3`: straightness,
    width, upstream area, alignment with roads and field boundaries); then the Northland sites.
4. **Ranking (§4g).** Done in first form; next: label the ungated candidates in score order (top
   ~60 per site) so training data are no longer biased to gated runs; add features (barrier
   cross-section shape, road/driveway context, DSM structure); calibrate a review threshold. The
   design's CNN classifier (§4.3) is the later step, once a few hundred labels exist.
4b. **A third site elsewhere in the country** with known culverts (§7.1 site list, open item 2 in
   §13): ideally a road culvert that ponds (Test B) and hillside track culverts.
5. **GPU parity** on the workstation, and CPU vs GPU timings from `run.json`.
6. **Embankments (§5).** Crest extraction now exists in part (crest following); the stopbank gaps
   found by Test B are candidate §5.4 gaps.
7. **Channel map quality.** Perona–Malik smoothing and GeoNet's distribution-based curvature
   threshold, to replace the fixed thresholds in item 7 of §3; channel widths for §6.3.
8. **Data pipeline design** (tile index and metadata database; neighbour handling; non-local
   quantities, see §5 item 5), then Dask over tiles. Data live outside the repository (and
   outside OneDrive), located by configuration rather than repo paths.

## 7. Automated test-data acquisition (inputs for a separate thread)

**Purpose.** Assemble labelled test sites reproducibly: given a site definition, fetch the DEM
and DSM for the AOI plus buffer, fetch ground truth, and produce the clips, the label file and a
provenance record that the core (this repository) consumes unchanged.

**Site definition** (one file per site, e.g. `sites/waimakariri_01.yml`): id, AOI polygon, buffer,
role (`train` / `validation` / `test`), elevation source and survey, ground-truth sources with
query parameters, licence notes. Sites, not individual candidates, are the unit of
train/test separation: SH12 and AOI2 are training sites, the Waimakariri AOIs the first test sites.
Spatial blocking matters: never mix candidates of one site across splits.

**Elevation sources**
- *LINZ nz-elevation* (public S3, Cloud-Optimised GeoTIFFs, STAC catalogue; `AWS_NO_SIGN_REQUEST`).
  Use STAC for discovery and windowed COG reads for the AOI only. Prefer the *survey* collections
  (1:10k subtiles; one survey per AOI, survey dates and point density recorded) over the national
  composite (1:50k, mixes surveys, possible seams). Record STAC item IDs and `file:checksum`. The
  sandbox here cannot reach the S3 host (the STAC mirror on GitHub is reachable), so fetching runs
  locally.
- *LINZ Data Service* exports are **reprojected into the CRS chosen at download**. A tile
  downloaded as EPSG:9528 (NZGD2000 + NZVD2016, geographic) has been resampled to degree pixels
  (1.03e-5°, about 0.83 × 1.14 m at 43° S): an extra resampling, and non-square cells. Fetch in the
  native EPSG:2193 (heights unchanged, NZVD2016) and record the vertical datum in metadata or as
  `EPSG:2193+7839`. The S3 collections are EPSG:2193 (LINZ naming docs); whether their COGs carry the
  vertical CRS in the GeoTIFF is to be checked with `gdalinfo`.

**CRS handling in the core** (Oct 2026): any projected horizontal CRS in metres, compound or not;
tiles may differ only in the vertical label. `--assume-crs` relabels (refusing data that really are
geographic), `--aoi-crs` relabels an AOI (GeoJSON without `crs` is read as WGS84), and
`--reproject-to` (horizontal-only warp onto a `--resolution` grid, vertical label kept, warns about
resampling) is the explicit path for geographic or foreign-CRS inputs. DEM and DSM must share the
vertical datum.
- *International*: national 1 m LiDAR DEMs where open (e.g. UK Environment Agency; ACT via ELVIS);
  each needs its own CRS and vertical-datum handling. The core needs only a projected horizontal
  CRS in metres; DEM and DSM must share the vertical datum.

**Ground-truth sources**
- *Council asset layers*: e.g. Waimakariri District Council stormwater culverts (ArcGIS REST
  MapServer layer; material, length, diameter; updated daily, accuracy varies by source).
  Query by AOI envelope; filter by asset type (culvert, not service line or main) and status
  (in service). They are *partial* inventories: council-owned assets only. Road culverts may sit in
  roading (RAMM) data instead, and private driveway and farm culverts are usually absent.
- *OpenStreetMap*: `tunnel=culvert` on waterways; useful but patchy.
- *International*: e.g. UK Watercourse Culvert nodes and links (data.gov.uk); ACT culvert assets
  (dimensions, invert levels, number of cells). Useful for the location-agnostic goal.
- *Manual labels* (QGIS review files, as now). These remain needed for private structures and for
  the false-positive classes.

**Design considerations**
1. *Snapshots, not live queries.* Asset layers change daily, so store each query result with its
   URL, parameters, retrieval time, record count and a content hash. Scores must be reproducible.
2. *Line assets to crossing points.* Culverts are polylines (pipes). Convert them to a reference
   point (the line's intersection with the road or embankment centreline where known, else its
   midpoint) and keep the line. Match candidates to the *line*, within a tolerance (e.g. 10 m),
   not point to point; long culverts would otherwise be missed.
3. *A common label schema*, versioned: location, class (culvert, bridge, ford, floodgate,
   `channel_obstruction`, `stopbank_gap`, `track`, `flow_path`, other), attributes where known
   (diameter or width × height, length, material, number of cells, invert levels), source,
   confidence, and labeller. The current review files are its first version
   (`culvert_y_n_unsure`, `what_is_it`).
4. *Recall needs an inventory scope.* Report recall against "council culverts in the AOI" and
   against manual inventories separately. Never treat absence from a partial inventory as a
   negative.
5. *Positional accuracy.* Asset positions can be metres off; record the source accuracy where given
   and use tolerances accordingly. Asset dimensions are the first ground truth for culvert sizes
   (see the 300 mm council minimum vs about 20 cm observed at AOI2).
6. *Licences and privacy.* LINZ data are CC BY 4.0; council terms vary. Labels describing private
   property stay out of public repositories, and so do all data (repository and OneDrive excluded,
   located by configuration).
7. *Storage and cache.* Cache keyed by source, item ID and checksum, outside the repository; this
   is the same tile index and metadata store as the data pipeline (§6 item 8), not a separate one.
8. *Interface to the core.* Clips (GeoTIFF, correct CRS), labels (GeoJSON, schema above),
   `site.json` provenance. The core's `run_aoi.py`, `review_candidates.py` and `score_labels.py`
   then run unchanged, and scoring can loop over all sites of a role.

### 7a. M1 implemented (Oct 2026): `terrain_s2.acquire`, `scripts/build_site.py`

Implemented as designed above and in the R2/R3 design document (Claude Doc, 7 Oct 2026):
site definitions (`sites/*.yml`), a source registry (`sites/sources.yml`), snapshot store, and
fetchers for LINZ elevation, ArcGIS REST (layer URL or Hub item id; envelope query with paging, or
object-id chunks when paging is unsupported), LINZ Topo50 WFS and OSM Overpass, with a harmoniser
to label schema v1. Decisions:
- LINZ STAC collections list tiles by name only (1,273 for canterbury_2020-2023), so a footprint
  index is built once per collection from the item records and cached; only the window is read
  from the COGs (HTTP range reads). The catalogue is read from S3 (not mirrored on GitHub).
- ArcGIS GeoJSON is requested in WGS84 and reprojected locally; features are built from the parsed
  JSON, not GDAL's reader, which pages through `exceededTransferLimit` on its own.
- LINZ WFS 1.0.0 (easting, northing always), with a check that returned features fall in the
  window; the API key comes from `LINZ_API_KEY` and is redacted from snapshots.
- Unverified or incomplete sources are in the registry but disabled, each with a note.
Tested with a fake HTTP layer (`tests/test_acquire.py`, 8 tests); live endpoints are not reachable
from the analysis sandbox, so the first live run is `--dry-run` on the workstation.

**First live run (Matt, 7 Oct 2026, canterbury1):** LiDAR (1 tile each, DEM and DSM; 2688 × 1767
cells, matching the manual clip), LINZ roads 34, tracks 2, rail 1, OSM roads 146, rail 1,
waterways 7, culverts 2, in 24 s. Waimakariri culverts and channels returned **0 features without
an error**: ArcGIS reports failures inside an HTTP 200 body (`{"error": …}`), which the first
reader treated as an empty result. Fixed: error bodies raise with the server's message; a refused
GeoJSON query falls back to Esri JSON (geometry converted locally); the dry run asks each ArcGIS
source for its count in the window; an enabled source with 0 features is a warning, with a
query URL to paste into a browser; `scripts/probe_source.py` diagnoses one source. Cause still to
confirm from the probe output.

**Buildings** (Matt: evidence for driveway culverts): LINZ NZ Building Outlines (layer 101290,
from LINZ aerial imagery, outlines ≥ 10 m², including garages and sheds) and OSM buildings
(closed `building` ways), both into `context.gpkg`.

**Sources verified 7 Oct 2026** (Gemini's list checked): Waimakariri layer 19 (network main,
facility pipe and culvert; EPSG:2193, GeoJSON, paging, 2,000 per query; `DIAMETER_mm`) and layer
18 (stormwater channel: network drain, receiving waterway, process channel, water race); Auckland
Stormwater Channel (Hub item `6c4196567eae4cd48f1c071911fe4105`; constructed channels only, no
streams); Canterbury Maps regional Three Waters (nodes and pipelines only, no channels, monthly;
Waimakariri not included at release); KiwiRail culverts, track centreline and bridges (via
data.govt.nz; service URLs to resolve); LINZ Topo50 roads 50329, railways 50319, tracks 50364. Not
yet checked: Christchurch, Waikato LASS, Kāpiti, New Plymouth, Gisborne.

### 7b. Waimakariri culverts in the Before U Dig service (8 Oct 2026)

- **Probe, canterbury1 window.** `3Waters/BUD_Query/MapServer/10` (Main_SW) is live: 84 features, all
  `CLASSIFICATION2 = 'Pipe'`, `CLASSIFICATION3 = 'Network Main'`. No culverts under any field.
- **The filter was on the wrong field.** Matt's export of the old `Stormwater_Assets_In_Service` pipes layer
  (`Stormwater_Pipes.shp`, 9,655 rows) has the type in CLASSIFICATION3 (shapefile `CLASSIFI_2`): 8,611 Network
  Main, 980 Culvert, 64 Facility Pipe; CLASSIFICATION2 is 'Pipe' throughout. `sources.yml` now filters on
  `CLASSIFICATION3 = 'Culvert'` (and `<> 'Culvert'` for `waimakariri_pipes`).
- **Culverts appear to be missing from Main_SW.** The export has 86 rows in the window: the same 84 mains plus
  two culverts, SW005887 (Revells Road, council, 29.9 m) and SW005886 (SH1 Northern Motorway, ownership
  'Private', 36.3 m), both 224 mm concrete, 1974. These match the manual reference count of 2.
- **Not in Before U Dig.** `--find "ASSNBRI IN ('SW005886','SW005887')"` (8 Oct, Matt): no layer of
  `BUD_Query` holds either asset, although the Main_SW layer description lists culverts. Likely a fixed
  definition expression on the Before U Dig layers (culverts are not buried services); the probe now prints it.
- **Found: the open-data layer.** Matt's export is the portal's "Stormwater Culvert Facility Pipe and Network
  Main" dataset (openmaps-waimakariri.hub.arcgis.com, item `9ab2c4f660dd4dc4a6b3a1ab3efea019_14`), served from
  `3Waters/Assets_Stormwater/MapServer/14` (13 is the same data styled by criticality). `Assets_Stormwater`
  appears to replace the withdrawn `Stormwater_Assets_In_Service`. `waimakariri_culverts` and `waimakariri_pipes`
  now use layer 14; `waimakariri_structures` points at layer 20 (Stormwater Structure - Point; unchecked).
- **`--find --scope folder` missed it.** It searched the `3Waters` folder but reported no match, so a layer
  that refused the filter was skipped silently. It now reports services and layers searched and lists refusals.
- **Hub items whose URL is the layer.** `resolve_layer` appended the layer index to an item URL that already
  ended in it (`.../MapServer/14/14`); fixed, with a test.
- **The live layer has a newer schema than the export** (8 Oct probe): `ASSET_ID` (e.g. "291404") and
  `AssetType` ("Stormwater-Pipe-Culvert"), coded values with `_DISPLAY` companions (`SERVICE_STATUS` "IN").
  `ASSNBRI` is absent, which is why every `Assets_*` layer "failed to execute" the `--find ASSNBRI IN (...)`
  query. The layer answers normally: canterbury1 has 4 culverts in the window (export: 2), canterbury2 7. The
  `BUD_Query` channels still use the old schema (`ASSNBRI`, "In Service"), so the two services may not be
  equally current; `Assets_Stormwater/MapServer/3` (Stormwater Channel) is the new-schema candidate for channels.
- **Silent schema drift guarded.** `harmonise` used to fall back to row numbers for a missing id field and NaN
  for missing sizes. The probe now checks the fields `sources.yml` relies on against the layer (and `--fields`
  lists them); `build_site` warns in both dry and real runs; `site.json` records the warning.
- **`sites/*.yml` matched `sources.yml`** (KeyError 'bounds' after the last site): the build skips the registry,
  and `load_site` names a file that is not a site definition.
- **Rows keyed on `ASSET_ID`** (new asset system); `Legacy_ID` carries the old SW numbers and stays in the
  `_raw` layer. `id_field` may list alternatives (`[ASSET_ID, ASSNBRI]`), so the old-schema fallback still keys
  rows. Channels moved to `Assets_Stormwater/3` (same 45 features and classes as `BUD_Query/12`, which is now the
  fallback), so culverts and channels share one service, schema and id system.
- **canterbury1 culverts, live (8 Oct):** 4 = the export's two (Legacy SW005887, SW005886) plus SW037568 and
  SW037640 (375 mm and 300 mm, 250 Revells Road), added since the export. One of the four is private (SH1).
- **M1 gate reference from the export** (window = AOI + buffer): canterbury1 2 culverts (SW005886 private,
  SW005887 council); canterbury2 7 in the window, 4 within the AOI (the manual count of 4, 3 distinct).
- **Probe options added:** `--values` (value counts of text fields in the window), `--layers` (service layer
  list), `--find WHERE` with `--scope service|folder`, `--url` and `--where` overrides, `--search` (ArcGIS
  Online items), and the layer's definition expression in the header. Fallback URLs (`fallback_urls`, `arcgis.first_working`) restored:
  the 7 Oct change had not reached the repository.
- **Benchmarks** accept the file names in Matt's clip folders; both pass in the sandbox on the uploaded clips
  (61 passed, 1 skipped: GPU).

### 7c. M1 gate and R1 on the assembled bundles (8 Oct 2026)

**Build** (Matt, all four sites, 20–50 s each): 0 errors except linz_rail at canterbury2.
- *Rasters:* every bundle DEM and DSM matches the manual clip cell for cell (same grid, shape and
  origin; |difference| ≤ 0.001 m in about 0.5 % of cells, LERC rounding).
- *Council labels:* canterbury1 4 culverts, 45 channels; canterbury2 7 culverts, 44 channels. Inside
  the AOI, council-owned channel length is 6.60 km and 9.17 km: the manual references (6.6, 9.2).
  Most culverts have no diameter in the new asset system; lengths are filled from the geometry
  when blank (`length_from_geometry`).
- *linz_rail, canterbury2:* WFS selects by bounding box, so the 346 km Main North Line came back for
  a window it never enters, and the axis-order guard misread that. The guard now raises only when the
  features' extent misses the window; otherwise the result is empty (`bbox_only` in `site.json`).
- *Whole features:* roads, rail and other context came back whole (SH12 roads 39.6 km for a 1.4 km
  window). Context layers and `roads.gpkg` are now clipped to the window; labels keep whole features.
- *KiwiRail culverts* added (national points; `ASSETNUM`); size units to confirm before mapping.

**R1 on the bundles** (sandbox, CPU). A = manual clips + manual roads (the R1 inputs); B = bundle
rasters + bundle roads clipped to the AOI; C = bundle rasters + roads clipped to the window.

| site | A vs B | B vs C (roads beyond the AOI) |
|---|---|---|
| canterbury1, canterbury2 | identical (reaches, classes, crossings, tiers) | identical |
| AOI2 | identical | one extra high crossing (road_end_pair at the AOI's north edge) |
| SH12 | 4 of 231 reaches and one crossing differ (medium → low, moved 5 m), from the ≤ 1 mm DEM differences | the bridge point moves 3 m |

Benchmarks on the bundles: SH12 4/4, AOI2 2/2 (65 passed, 1 skipped). So the automated bundles
reproduce R1; C (window roads) is the new default.

**Scoring against the bundle labels** (`scripts/score_site.py`, new; run C):
- *Culverts in the AOI:* canterbury1 3/3 found within 10 m (high 2, medium 1), including SW037640,
  added to the register after R1 (a blind find); canterbury2 4/4 (high 2, low 2). Culverts in the
  200 m buffer are outside the network and not scored.
- *Channels along the labels* (2 m samples, nearest reach within 5 m): stream/drain accuracy by length
  0.90 / 0.86 (canterbury1 / 2); council-owned 0.88 / 0.86; coverage 54 % / 82 % (council 68 % / 88 %).
  The method differs from §4k (0.91 / 0.89, reach-side), so the figures are not directly comparable;
  low coverage is mostly council lines drawn off the channel bed (M2: snap labels to the bed).

### 7d. Connectivity scoring, the national partition, Environment Southland (8 Oct 2026)

**Found is not enough.** Matt: the canterbury1 culvert under SH1 (OBJECTID 8081, asset 291725,
Legacy SW005886, 36 m) is missing from the prediction, and it is a critical feature. `score_site.py`
had counted it found, because a Test A candidate lay 3.5 m from one end of the culvert line. Culverts
are now scored at the crest (the midpoint of the line), and separately for *connected*: a predicted
reach within 3 m of the crest, i.e. the network passes through. In the AOI: canterbury1 found 3/3,
connected 1/3 (291725 nearest reach 13.3 m; 311935 6.8 m); canterbury2 found 4/4, connected 2/4.
Connectivity through culverts is the target measure for R3/R4: this class of model has reached the
point where fixing one case by parameters breaks others (Matt).

**Partition** (`terrain_s2.grid`, `scripts/partition.py`). LINZ names its elevation tiles on the
map-sheet grid (1:50k sheets 24 x 36 km, 1:10k tiles 4.8 x 7.2 km), so the grid is the partition:
- origin E 1,012,000, N 6,234,000, rows AS, AT, ... (no I or O); fitted to the tile names served to the
  four sites (all five tiles reproduced), and checked against cached footprints with `--check`;
- processing tile: 1:5k (2.4 x 3.6 km, 8.6 km2, about the size of the test sites), each inside exactly
  one LINZ 1:10k COG tile, so a tile reads one COG (plus neighbours for its buffer);
- the national index comes from the collection records alone (they list tile names), one request per
  collection, no item records;
- `split` is assigned per 1:50k sheet (hash of the id; 80/10/10), so neighbouring tiles never straddle
  train and test.
Other regions get a `RegularGrid` or their published tiling through a region profile (T1).

**Environment Southland** (layer pages read 8 Oct, to be confirmed live): `es_drainage` (MapServer/27,
ES Drainage Network: Name, District, Catchment, SmartId; no stream/drain class) and `es_stopbanks`
(MapServer/28, ES Flood Protection Network: ReachID, Scheme, River, Bank, ReachPurpose). Culverts are
not in either layer; `--layers` lists the rest of the service. The probe no longer needs a site: the
window is a tile (`--tile`), a box (`--bbox`) or the layer's extent.

- **KiwiRail sizes** (canterbury1 probe, 5 concrete pipes): `DIAMETER` 450–1300, so mm (mapped to
  `diameter_m`); `DEPTH` 1.9–4.2 m, probably cover or fill depth (kept raw; useful later as embankment
  height); `KRSTARTOFF` is line metreage in km.
- **Implied crossings** (`labels.gpkg`, layer `crossings_implied`): where a labelled channel crosses a road
  or railway, a structure must exist, recorded or not. Environment Southland publishes drainage lines that
  cross highways with no culvert layer (Matt: live, but the culverts are implicit); council registers miss
  private and some road culverts. `recorded` marks a labelled crossing within 15 m. canterbury1: 9 (7 in
  the AOI), none recorded (council channels stop at culvert ends, so recorded culverts do not intersect
  roads); canterbury2: 19 (8 in the AOI), 2 recorded. In the AOI: found 4/7 and 6/8, connected 2/7 and 2/8.
  Positions are only as good as Topo50 centrelines (1:50k) and council lines, so the 3 m connectivity
  test is strict for these; snapping to the DEM road crest is an M2 task.

### 7e. Partition built; source registry (8 Oct 2026)

**Partition, first national run** (Matt): `--check` 3,550 cached footprints, 0 disagree. 213 collections
(108 DEM, 105 DSM), 8,102 LINZ tiles. The first run gave 42,400 processing tiles and 366,336 km2 (more
than NZ), 42,164 of them in region "new-zealand": LINZ's national mosaic (`new-zealand/new-zealand/dem_1m`),
tiled by 1:50k sheet (sea included) and dated by its latest input, won every tile. It no longer chooses
surveys; tiles record `in_national` (useful to fill buffers where a survey ends; Matt: neighbouring tiles
are needed for the buffer, and surveys share the sheet grid, so only survey edges need care).

**Source registry** (`acquire/registry.py`): two files. `sources.yml` stays the hand-edited definition
(mapping, notes, optional `coverage: auto | nz | global | [bbox]`). `sources_coverage.geojson` is generated
by `scripts/index_sources.py`: for ArcGIS layers, a feature count per 1:50k sheet in the service extent
(limited to sheets with LiDAR via `--partition`), the coverage being the sheets with features; LINZ WFS
is national, OSM global. Sites default to `sources: auto` (optional `layers:`, `exclude:`), which gets
every enabled source whose coverage meets the window; zero-feature results are then normal and not
warned. All four sites moved to `auto` (their former lists kept as comments; the resolved set is
recorded in `site.json`). `scripts/tile_pool.py` joins the partition with the index: layer `pool`, the
tiles whose sheet has label features (crossings, channels, stopbanks), with the sources per type.
Re-run index and pool as sources are added.

### 7f. LINZ tile as the processing unit; tile-level coverage (8 Oct 2026)

**Partition rerun** (Matt): 7,678 LINZ tiles, 30,712 1:5k tiles (265,352 km2), 16 regions; national
mosaic on 424 sheets. **Processing unit changed to the LINZ 1:10k tile** (Matt: keep the full LINZ tile,
buffer into neighbours): 4.8 x 7.2 km, one COG, provenance per tile; `--scale 10000` is now the default
(5k / 1k remain for training chips). Each tile records `n_neighbours_lidar`, `n_neighbours_same_survey`
(0-8) and `survey_edge`, since the buffer crosses a survey edge where neighbours differ. With a 200 m
buffer a tile is 5.2 x 7.6 km, ~39.5 M cells at 1 m, ~8 x canterbury1 (141 s on Matt's CPU): about 20 min
per tile on CPU if it scales linearly; memory to be measured on one tile first.

**Coverage was per sheet, too coarse.** The pool claimed `kiwirail_culverts` for tiles far from the rail
(e.g. BV20_5000_0305: 76 KiwiRail culverts in its 24 x 36 km sheet, none near the tile). The index now
counts per 1:10k tile inside the sheets that have features; pool membership and `label_features` are per
tile. Sources with `url: TODO` (kiwirail_track) are recorded as unresolved, not queried.

**Held-out sheets.** BW24, the sheet of canterbury1 and canterbury2, hashed to train; any training
tile in it would neighbour the test sites. Sheets holding a test or validation site now take that role.

**Tiles as sites.** `build_site.py --tile <id> --partition <gpkg>` builds a bundle for a partition tile
(bounds, region, latest survey, split as role, `sources: auto`).

### 7g. Quadrant test units; first profile (8 Oct 2026)

**Full-tile run** (Matt, BW24_10000_0402, CPU): still running after 40 min; CPU 50-60 %, memory ~82 GB
(machine shared with Docker VMs, so not a clean figure). Production target: 192 GB, RTX 6000 Pro, 32 cores.

**Quadrants for testing** (Matt): `partition.py --unit quadrant` splits each LINZ tile into four 2.4 x 3.6 km
units named `BW24_10000_0402_NW/_NE/_SW/_SE` (they coincide with 1:5k tiles). `grid.tile_bounds` and
`build_site.py --tile` accept them. Production stays on whole tiles (`--unit tile`).

**Profile, canterbury1** (4.75 M cells, sandbox, 1 core): 117 s, peak RSS 1.34 GB (~280 bytes per cell,
so a buffered LINZ tile of 39.5 M cells should need ~11 GB; 82 GB is not explained by the arrays). Stages:
features 33 s (of which the 3 median filters, scipy `rank_filter`, 28 s), Test A 19, Test B 16,
floodplain 15 (HAND 10 s; flow accumulation recomputed), channel network 9, fills 8 (priority-flood
run 3 times). `run_network.py` now records stage timings and peak memory in `network.json` (`perf`), and
`--profile` writes a cProfile.

**Quadratic terms removed** (outputs identical on canterbury1: every layer, geometry and attribute):
- Test A copied the whole white top-hat grid (`np.nan_to_num`) once per path: O(paths x cells), 9 s at
  canterbury1, ~64 x at a full tile. Now once per run (Test A 18.6 -> 6.7 s).
- four all-pairs distance loops in `run_network.py` (reaches x culvert links, candidates x links,
  candidates x reaches): now spatial-index queries.
canterbury1 117 -> 97 s; the full-tile gain should be much larger, since these terms grew with area squared.

### 7h. First quadrant run; rasters; more sources (8 Oct 2026)

**BW24_10000_0402_SE** (Matt, CPU, 16 logical cores; 2800 x 4000 cells with buffer): 406 s. Test B 153 s,
features 69, floodplain 44, Test A 40, crossings 25, channel network 23, hydrology ~26. Test B is linear in
the number of breaches (sandbox: 1,525 breaches 7 s, 6,011 breaches 20 s), a per-breach Python loop: the
numba target. Peak memory not recorded (psutil missing; now a dependency). Labels: culverts found 11/15,
connected 4/15; implied crossings found 15/22, connected 8/22; channels covered 58 %, stream/drain 0.91.

**Hydrology once.** Flow directions are routed once (pipeline) and reused for HAND; outputs identical
(SH12, every layer and raster). The fill on the raw DEM (depressions) and on the breached DEM (routing)
are different inputs and both remain.

**Rasters** (`run_network.py --rasters all|hydro|none`, default all), cropped to the AOI so tiles mosaic
without overlap, float32, with `rasters.json` describing every band:
- `features.tif`, 17 bands: relief_med5/11/21, tophat_white and tophat_black 11/21/41, laplacian, ridge and
  valley at sigma 2 and 4 m, openness_pos/neg. (QGIS shows bands 1-3 as RGB by default: the "three layers"
  were the relief_med bands.)
- `hydro.tif`, 9 bands: hand_m, floodplain, log10_upstream_area_m2, breach_depth_m, depression_depth_m,
  channel_mask, channel_centreline, dsm_minus_dem_m, road_distance_m.
Size: SH12 AOI 44 MB; a quadrant ~0.6 GB; a full tile ~2 GB (production: `hydro` or `none`).

**Not used in processing:** buildings (context only so far); OSM roads (in context.gpkg; `roads.gpkg` is
LINZ Topo50 when present). OSM detail is uneven (some dual carriageways and footways, some centrelines
only): LINZ stays the barrier geometry; OSM is for tags (bridge, tunnel=culvert, layer, highway class).

**Sources added** (8 Oct searches): LINZ Topo50 bridges (50244, own label layer `bridges`; implied crossings
count them as recorded), embankments (50266), dams (50260), enabled. Disabled pending probes: ECan bylaw
stopbanks and drains (gis.ecan.govt.nz PlanningZones), BOPRC Defence Against Water (culverts, floodgates,
stopbanks), HBRC asset lines and drains (open data items), NIWA/ESNZ REC2 v2.5 river lines (national,
CUM_Area upstream area: edge seeding for upstream area and natural-stream labels). Not open: NZTA state
highway bridge and culvert locations (OIA 2022, declined for security). Known but not online: the NZ
Inventory of Stopbanks (Crawford-Flett et al. 2022, 5,284 km, via regional councils).

### 7i. Two more grid-scaling costs; probes of new sources (8 Oct 2026)

**Matt: the full tile is slow, the quadrant was fast.** Stage ratios for a quarter of canterbury1 vs the
whole (4 x cells) found terms growing faster than the area; all fixed with outputs identical (canterbury1,
every layer, geometry and attribute):
- Test B pond flood fill (numba) kept a hash set per breach; ponds reach the 2 M-cell cap on large
  windows, and nested breaches each refill the same pond. Now a reused visit-stamp array and queue
  (same visiting order): pond fills 9.0 -> 1.4 s, Test B 17.5 -> 10.0 s at canterbury1.
- Test A built `skeleton & ~toe` (a whole-grid array) once per path: now once per run.
- road x drain candidates: a 3 x 3 minimum filter of the whole DEM per intersection, intersection with
  the union of all roads per drain line, and an all-pairs loop over drain ends near roads with a distance
  to the road union per end. Now: one filter, spatial-index queries, k-d tree pairs (same pair order).
Remaining ratios ~4-5 x (Test A ~7 x, mostly more paths: 108 -> 615). The quarter vs full-tile timing on
Matt's machine is the check.

**Probes** (Matt, 8 Oct): ECan bylaw stopbanks (layer 17: 540 features, 115 LINZ tiles; 2019 amendment is
layer 4, now primary; drains are layers 3 / 16); BOPRC Defence Against Water publishes 6 stopbanks without
geometry (unusable); HBRC Asset Lines has Stopbank 601, Drain 572, Culvert 176, River Channel 125, Bridge -
Road 3 (split into hbrc_stopbanks / _culverts / _channels / _bridges by AssetType); REC2 fields are
CUM_AREA and StreamOrde. **REC2 is not for stream identification** (Matt: coarse source DEM, channels
missing or misplaced; GeoFabrics snaps it to a finer network): context for upstream area and flow
statistics where it snaps.

**National stopbank inventory** (Matt is an author; not released because not all councils agreed): may be
used for training but must not be released. Prefer the original council sources; if used, it needs a
restricted path (kept out of the repository, bundles, index and published products).

### 7j. Timings after the fixes; GeoFabrics bed estimation; ML decisions (8 Oct 2026)

**Matt's machine, CPU, outputs unchanged:** full tile BW24_10000_0402 (39.5 M cells) 2,557 -> 946 s
(15.8 min), peak 8.65 GB; quadrant _SE (11.2 M cells) 406 -> 252 s, peak 2.48 GB (~220 B per cell). Full
tile before -> after: Test B 1,277 -> 250 s, road crossings 364 -> 7, Test A 246 -> 77. Tile / quadrant is
3.53 x the cells and 3.76 x the time, so nearly linear; Test B is still 6.1 x (41 -> 250 s), the next
target (numba, or pond reuse between nested breaches). Largest stages now: features 251 s (median
filters: GPU), Test B 250, HAND/floodplain 124, Test A 77, channel network 70. Sizing for the 32-core /
192 GB machine: memory allows ~20 tiles at once; 7,678 tiles x 15.8 min / ~24 workers ~ 3.5 days CPU-only.

**Conditioned hydrology (Matt).** `hydro.tif` describes the DEM *before* detection: HAND has
discontinuities where drainage crosses undetected barriers. Proposed: after the network is assembled,
a second hydrology pass on a DEM conditioned with the result (culvert links set to the bed interpolated
between their ends, as GeoFabrics sets a tunnel to the minimum around it), giving flow, upstream area
(seeded from REC2 where it snaps), HAND to the mapped network, and residual depressions. Residual ponds
against a barrier with inflow are the "drainage completeness" signal: candidates for missed crossings
and an ML input. Cost about 3.5 min per tile (+22 %). A full second detection pass to be judged on it.

**GeoFabrics 1.1.30** (rosepearson/GeoFabrics, last commit 12 Mar 2026), river bed:
`RiverBathymetryGenerator` takes the main channel from REC (with flow and Manning's n per reach), aligns
it to the DEM with transects at `cross_section_spacing` (bank threshold above the water level; centre
re-estimated from the widths), smooths width, flat-water width, bank height and slope with an upstream
rolling mean of `cross_section_spacing x upstream_smoothing_factor` (km scale), fits the water surface
with a monotone penalised spline (`_unimodal_smoothing`, third-difference penalty lambda 100), and takes
depth from Neal et al. (uniform flow, d = (n Q / (W sqrt S))^(3/5)) or Rupp & Smart (hydraulic geometry,
d = (Q / (6.16 W S^0.305))^(1/1.745)), converted from bank-full to the depth below the LiDAR water surface;
a minimum slope is enforced. `WaterwayBedElevationEstimator`: OSM waterways and tunnels (culverts), a
tunnel's bed = the minimum elevation around it, open waterways forced downhill. `StopbankCrestElevation
Estimator`: crest = maximum around the stopbank. Where to smooth less (Matt): the km-scale rolling means
and the curvature penalty; a monotone fit without a curvature term (isotonic) keeps steps (weirs, riffles),
with width and slope smoothed only within a reach and Q from REC2 where it snaps.

## 8. Machine learning: decisions (8 Oct 2026, with Matt)

- **Target, first:** at every place a channel meets a barrier (road, rail, embankment, stopbank): culvert,
  bridge or no structure, and where there is one, the link through it. Then channels and classes; then bed
  elevation (with less smoothing than GeoFabrics).
- **Approach:** hybrid, building on the physics chain (candidates, evidence) rather than starting blind;
  grounded in the Swedish U-Net approach, alternatives tested later. A wide-area training set matters most.
- **Labels:** council data = reliable (high weight); Matt's labels = partially reliable; unlabelled = the
  target, never a negative. As council data accumulate they take precedence. Post-processing: every
  council-recorded crossing is in the final product even where the model misses it.
- **Evaluation:** primary, automated against council data over a wide sample of tiles; Matt's reviews
  secondary (limited time). Precision against a partial inventory is measured where the inventory claims
  completeness: on council channels at roads and rail (implied crossings), within council asset scope.
- **Compute:** development on Matt's workstation (RTX 4000 Ada), full training and inference on the
  RTX 6000 machine (192 GB, 32 cores).
- **Phases:** ML-0 dataset builder; ML-1 candidate scorer (gradient boosting baseline, then patch CNN);
  ML-2 link decisions and network assembly; ML-3 dense multi-task U-Net (channels with clDice, crests,
  crossing heatmap); ML-4 bed elevation.

### 7k. Conditioned hydrology pass (8 Oct 2026)

`terrain_s2/conditioning.py`, run by `run_network.py` after the network is assembled (default on;
`--no-conditioned`, `--burn-m 0.25`, `--context` for REC2, default the bundle's `context.gpkg`):
1. starting from the *original* DEM (not the breached one, so only mapped links drain barriers), channel
   cells (cleaned reaches, river polygons) go to their 3 x 3 bed less the burn; culvert links (accepted
   Test A paths) and gap repairs go to the bed interpolated between their ends (an invert), only lowering;
2. fill and D8 on the conditioned DEM; upstream area seeded where a REC2 river enters the window
   (up end outside, down end inside; CUM_AREA - CATAREA added at the mapped channel cell nearest the
   entry, within 30 m);
3. HAND from the original DEM to the mapped network along the conditioned flow (NaN where flow
   leaves without meeting the network);
4. residual depressions = fill(conditioned) - original DEM (the burn never counts); ponds >= 25 m2 and
   deeper than 5 cm, each with its outlet (the pond cell draining out of it with the largest upstream
   area), mapped channel in or beside it, candidates on the rim, road distance, and a status:
   `closed` (no mapped channel), `inflow_candidate_at_outlet` (a candidate within 15 m of the outlet:
   found, not linked), `inflow_no_candidate` (drainage blocked with no candidate: a missed crossing,
   or a wetland or closed basin).
Outputs: `conditioned.tif` (z_conditioned_m, hand_m, log10_upstream_area_m2, upstream_inflow_m2,
residual_depression_m, network) with `rasters.json`; `network.gpkg` layers `residual_ponds` and
`pond_outlets`; `network.json` `conditioned` summary. Existing layers are unchanged (the pass runs after).

Sandbox: canterbury1 +19 s (112 s total; 1.5 GB), 977 ponds: 813 closed, 65 with a candidate at the
outlet, 99 with inflow and no candidate; HAND defined on 84 % of the window. SH12 +5 s. Benchmarks pass.
Synthetic tests: a blocked channel ponds to the embankment crest and spills there; the link drains it
and flow passes; REC2 inflow is carried downstream. To check on Matt's machine: whether the
`inflow_no_candidate` outlets are where crossings are missing, and the HAND discontinuities.

### 7l. REM replaces HAND (8 Oct 2026)

Matt: HAND has gaps and discontinuities (one drainage elevation per cell, the nearest along flow).
Replaced by a relative elevation model (`terrain_s2/rem.py`) as in OpenTopography's RiverREM (Larrieu
2022): sample channel elevations, interpolate by IDW (k = 12 nearest, power 1), subtract from the DEM.
Samples: one per 10 m block of drainage cells (25th percentile of their elevations, at their mean
position); interpolation on a 20 m grid, upsampled bilinearly (Matt: a coarse intermediate raster is
enough for a smooth surface). Used in both passes: the floodplain mask (drainage = wide channels and
upstream area >= 0.1 km2; `--height-model rem`, the default; `hand` kept for comparison) and the
conditioned pass (drainage = the mapped network). Bands `rem_m` in hydro.tif and conditioned.tif.

**RiverREM is not a dependency:** it pins numpy < 2 (we need >= 2), GDAL 3.7-3.8 and osmnx < 2, works
through files (GDAL rasterize, shapefiles), takes one river from OpenStreetMap, and is GPL-3.0 (compatible
with our AGPL-3.0, but the pins are not). The method is ~60 lines; ours follows it, credited in the module.

**Verified** (sandbox, CPU; HAND vs REM): network and crossings unchanged at canterbury1 and canterbury2
(floodplain 1.0 either way: culverts found 3/3 and 4/4, connected 1 and 2; channel coverage and accuracy
identical); SH12 floodplain 0.568 -> 0.560, channels 9.30 -> 9.29 km; AOI2 0.582 -> 0.560, 7.67 -> 7.73 km;
crossing counts and tiers identical at all four; benchmarks pass (SH12 4/4, AOI2 2/2). Height jumps not
explained by the DEM (> 0.25 m between neighbours): HAND 0.45-1.1 % of neighbour pairs, REM 0. Conditioned
pass: defined on 84 % of the window with HAND, 100 % with REM. Faster: floodplain 11 -> 1 s, conditioned
20 -> 9 s at canterbury1 (total 114 -> 92 s).

**Caveats:** (1) edge bias: within ~60 m of the window edge the nearest samples are one-sided; inside the
200 m buffer. (2) IDW is planimetric: across a stopbank or terrace it blends river and landside drain
elevations (HAND follows flow); a river-only REM (wide channels only) is the variant for stopbank work.
(3) LiDAR returns water surface in wet channels, so the REM is relative to water surface there.
(4) the 10 m floodplain threshold now applies to the REM (AOI2 and SH12 floodplains ~1-4 % smaller).

- **Conditioned REM on streams, not drains** (Matt, 8 Oct): the secondary output is a river-and-stream
  REM: sampled on reaches classed `stream` (the identified ones, including small streams missing from mapped
  data) plus river polygons. Drains and culvert links are not sampled (a drain added anywhere would change
  the model; a link's original cells are the barrier crest), and a stopbank is judged against the river.
  Conditioning, routing and residual ponds still use the whole network. Falls back to the network if no
  stream is identified (`rem_basis` in network.json). canterbury1: 1,929 samples on 'streams and rivers',
  REM median 0.54 m (0.43 sampled on the whole network), mean |difference| 0.28 m; no gaps. The first-pass
  REM (floodplain) still uses wide channels and upstream area, since streams are not identified yet.
  Depends on the stream/drain classification (0.86-0.90 by length at canterbury1/2).

### 7m. Second-pass outputs move after ML (9 Oct 2026)

Matt: the remaining REM problem is misclassified streams, and class confidence is no filter (some
high-confidence streams are clearly wrong or do not exist). Fixing them is the ML chain's job, so the
second-pass secondary outputs (stream REM, conditioned hydrology) move after ML in the processing order.
The integration plan (section 7) already lets the second pass take the honest or burned DEM from S2-6.

## 9. Integration plan review (Stage 2 agent, 9 Oct 2026)

Review of `docs/EDDIE Terrain — Revised Stage 1 and Stage 2 Integration Plan_with_diagrams.md`, section 7,
against the repository at `508a5e0`. Items to settle before or alongside W1:

1. **Working in one repository.** Cowork and the Stage 2 agent both commit to `terrain-s2`. File ownership:
   Cowork owns `stage1/`, `io/`, `key.py`, `store.py`, `client.py`, `cli.py`, `eddie/`, `docker/`, `compose/`;
   the Stage 2 agent owns the existing modules and `run.py`, `condition.py`, `structures.py`, `tiles.py`,
   `acquire/elevation.py`. Shared files (`pyproject.toml`, `sources.yml`, `acquire/registry.py`, `README.md`,
   `DESIGN_NOTES.md`) change by one owner at a time. Stage 2 deliveries become git patches on the latest
   pushed commit (`git am`), not zips of whole files, so neither agent overwrites the other's work.
2. **Baseline commit.** "Outputs identical to 04d3107" (S2-1, section 7): since then the conditioned pass
   (6c9488a) and REM (508a5e0) were added; REM moved the SH12 and AOI2 floodplains by 1-4 %. Use 508a5e0.
3. **Two meanings of "conditioned".** `conditioning.py` (§7k) writes `z_conditioned_m`: every mapped channel
   lowered 0.25 m and every Test A link cut through its barrier. That is a routing device, not a product,
   and it contradicts P-7 and the 8.2 codes. Once S2-6 exists the second pass reads its honest or burned DEM
   and `z_conditioned_m` is dropped; `conditioning.py` becomes `hydro_pass.py` to keep `condition.py` (S2-6)
   unambiguous.
4. **Code 3 in the honest DEM** (8.2, "channel obstruction breached"). Test B breaches cut through roads and
   rail, which are structures. In the honest DEM, code 3 must apply only where no road, rail, track or
   embankment is within the breach corridor (vegetation, debris, DEM artefacts); otherwise it is a culvert
   and code 2 rules apply.
5. **Structure ids** (8.1, S2-8). With `source_version` in the id, a new survey checksum changes every id,
   which breaks review labels keyed by id. Proposed: `id` = hash of the rounded crest location and the LINZ
   tile; `source_version` stays an attribute. Same location, same id, across inputs and model versions.
6. **Tile ownership edge rule** (S2-8). "Half-open core bounds" must follow `grid.tile_id`: a point on a
   shared edge belongs to the tile to the right (east) and below (south).
7. **ML fields reserved** (8.1, 8.3). `tier` comes from the rules in `products._tier`; ML-1 replaces it with a
   score. Reserve `p_structure`, `p_class` and `model_version` in the structures layer, and let conditioning
   take `min_confidence` (tiers map to fixed values now) so the configuration survives ML.
8. **Shared elevation data** (S2-9, S2-10). Reading windows from S3 per bundle is fine for development, not for
   training over thousands of tiles and two stages. The shared reader should keep a local mirror of whole LINZ
   COG tiles, keyed by item id and `file:checksum`, under `TERRAIN_DATA_DIR` (a national DEM and DSM mirror is
   of the order of 1 TB). Newest-first needs a profile override list (a newer survey is not always better), and
   the national mosaic (1:50k sheets, dated by its newest input; §7e) is fill only, never the chosen survey.
   Whether the mosaic has a matching DSM for fill is to be checked.
9. **Acceptance wording.** "Every council culvert in the canterbury1 and canterbury2 bundles appears with
   recorded = true" (S2-7): per tile ownership, culverts in the 200 m buffer belong to the neighbouring tile;
   the test should count culverts whose crest is in the core.
10. **Vertical CRS.** Stage 2 rasters carry EPSG:2193 only; the contract uses the compound 2193+7839. Write the
    compound CRS on Stage 2 rasters too.

**Order proposed:** Cowork does W1 first (layout, extras, setuptools-scm). In parallel the Stage 2 agent does
S2-1 (`run.py`), then S2-9 and S2-10 (the shared reader and cache root), before Cowork reaches W3, so the
raster backend is built on the shared reader rather than beside it. ML-0 starts on `run.py` and the
partition; S2-7 and S2-8 come before ML-0 runs at scale, since the structures layer is the label and
prediction schema. The rest of section 7 follows in the plan's order.

## 10. Stage 1 and the EDDIE module (Cowork, 9 Oct 2026)

Work packages W1-W6, W8 and W9 of the integration plan (section 11) are implemented on branch `stage1/w1-w9`, on
`439f01d`. W7 (quality evaluation) and the live exits of W3, W4, W5 and W9 run on the workstation
(`docs/stage1_workstation.md`). W11 drafts are in `docs/w11_amendments_and_issues.md`. Existing Stage 2 modules
are untouched; the shared files changed are `pyproject.toml`, `__init__.py` (version), `.gitignore`, a README
section and this section.

**Layout (plan section 5).** `io/contract.py`, `key.py`, `settings.py`, `store.py`, `client/` (with `compat.py`),
`cli.py`, `stage1/` (`dem.py` entry point, `raster.py`, `gf.py`, `catalogue.py`, `land.py`, `aggregate.py`,
`aoi.py`, `source.py`, `profile.py`, `compare.py`, `profiles/nz.yml`, `templates/`), `eddie/` (distribution
`eddie-terrain`), `docker/`, `compose/`, `environment-worker.yml`. 127 tests pass (8 skipped): 38 new ones for Stage 1
and the module, the 89 existing ones unchanged.

**Verified in the sandbox.**

- GDAL reads `netcdf:"<file>":z` with the right transform and the compound CRS. FReDT's read path
  (`rioxarray.open_rasterio(...).sel(band=1)`, `.description`, `.spatial_ref.crs_wkt`, `.rio.bounds()`) works
  on our products.
- The raster backend on a fake STAC of local COGs: newest survey first, national fill, survey edge without gaps,
  checksums in the key and provenance, 8 m by block mean.
- GeoFabrics 1.1.30's real runner runs our template end to end (raw, then hydrologic DEM) on its coarse-DEM
  path, at 1 m and 8 m, with PDAL stubbed. The grid lands exactly on the snapped bounds; the output is
  finished to the contract.
- `eddie_terrain` against core `v4.0.0` and `v5-integration`:
  - discovery, the three tasks, the route to queue `terrain`, the blueprint routes;
  - no heavy imports (GeoFabrics, scipy, numba, dask, Stage 2) in the backend or the default worker;
  - the `ensure_dem` body end to end, with the shim finding the product for FReDT's `wkt_to_gdf` rectangle.
- `docker compose config` merges the overlay with core v4.0.0's compose file, with no host ports.

**Decisions taken while building (for review).**

1. **Product folder.** `<TERRAIN_PRODUCT_DIR>/<generator_key>/<grid_id>/`. The key has no AOI in it, so
   `grid_id` (a hash of the snapped grid and CRS) keeps two AOIs made from the same inputs apart. Clips go to
   `<key>/clips/<id>/`, a namespace builds never write.
2. **`terrain_product` columns added.** `config_key` (the key without the source version) and `grid` (the
   snapped grid box). With them, a larger product serves a smaller AOI (spatial reuse) when the inputs under
   the smaller one are unchanged (`store.sources_compatible`). When the grids coincide, the parent's files are
   registered for the new AOI.
3. **Key additions.** `backend` in the request part; a profile hash; the land file's sha256 for
   `land_source=file`. GeoFabrics processing settings (memory, cores, chunk size) stay out of the key.
4. **AOI from EDDIE.** WKT in EPSG:4326. With `TERRAIN_AOI_MODE=bbox` (the default), the product AOI is the
   projected bounding rectangle, as `eddie.tasks.wkt_to_gdf` gives FReDT. That is how the shim finds the
   product for FReDT's catchment.
5. **GeoFabrics paths.** GeoFabrics requires the result folder inside `local_cache`
   (`processor.get_vector_or_raster_paths`), so `local_cache` is the product folder and `downloads` is an
   absolute path to the shared LAZ cache (`$TERRAIN_DATA_DIR/geofabrics/downloads`). `chunk_size` scales as
   800 / resolution (100 at 8 m, as in Document 2). The runner skips stages whose outputs exist, so outputs left
   by an interrupted build are deleted first. Root logging, which GeoFabrics reconfigures, is restored after
   each run.
6. **Templates.** `datasets` and `dataset_mapping` sit in `default`, so the roughness stage sees the point
   clouds too. Roughness keeps LAS classes `[1, 2, 4, 6, 9]`, as in GeoFabrics' own multi-stage example (a W7
   check). Its other settings are GeoFabrics' defaults (OSM roads).
7. **otCatalog.** `include_federated=false` (only OpenTopography-hosted clouds can be fetched from `pc-bulk`).
   Survey dates come from `temporalCoverage`, else `dateCreated`; undated datasets rank last. The response is
   kept in the snapshot store.
8. **Land.** The polygon is clipped to the product grid + 100 m, not the AOI + 100 m, so a 200 m Stage 2
   buffer keeps its land. For GeoFabrics with `coverage`, the tile indexes are fetched first, to where geoapis
   keeps them.
9. **Build lock.** An OS file lock (`fcntl`/`msvcrt`), released by the kernel when a worker dies, so a killed
   build never blocks the queue.
10. **Worker image.** pip `--no-deps` for `geofabrics`, `osmpythontools` and the core; everything else from
    conda-forge, including `libgdal-netcdf` (conda-forge ships GDAL's netCDF driver separately).
    `TERRAIN_VERSION` and `TERRAIN_COMMIT` are required build arguments, because the generator key records the
    version and commit and the build context has no `.git`.

11. **Terrain worker pool: threads, not prefork** (corrects plan 9.2). GeoFabrics starts a dask `LocalCluster` with
    worker processes in every stage. A Celery prefork child is a daemonic process and may not have children:
    reproduced in the sandbox, it fails with "daemonic processes are not allowed to have children" and then
    "Nanny failed to start". In a thread of the main worker process the cluster starts normally (also
    reproduced). FReDT's worker uses `-P threads` too. Concurrency stays 1 per container; scale out with more
    containers, since each GeoFabrics run binds dask's dashboard port.
12. **Workstation deployment (12 Oct 2026).** The module runs as slot 5 of Matt's WSL multi-instance setup
    (`EDDIE_dev_env_install_guide.md`): `docs/wsl/eddie_step8_terrain.sh`, with steps in `docs/stage1_workstation.md`.
    - **Core instance:** pinned to v5-integration (v4.0.0 is one command away), built with Step 5's core harness
      plus `terrain-s2` (base install) and `eddie_terrain` in the backend and core-worker images.
    - **Terrain worker:** built from this repository's Dockerfile on the same core revision.
    - **Cache and products:** bind mounts under `~/eddie/data/terrain`, with the worker running as the WSL user
      (`TERRAIN_UID`/`TERRAIN_GID` build arguments).
    - **Build base:** the worker build now uses the same `continuumio/miniconda3:26.1.1` base as the core and
      module builds.

13. **Products in their own volume** (corrects plan 9.2, which put them under `stored_data/terrain`). A named volume
    takes its ownership from the first image that mounts it. The terrain worker (uid `TERRAIN_UID`) and the core
    images (their own `nonroot` user) then lock each other out. On the workstation the worker created
    `stored_data` first, and the backend could not create `/stored_data/geoserver/data`. Products now go to
    `terrain_products` (`/terrain_products`). Consumers mount it read-only at the same path, so registry paths
    resolve unchanged; the slot-5 backend and core worker already do.

14. **Worker logs and task errors** (core finding F3). The v5 core's `setup_logging()` sets `propagate = False`
    on the `celery` and `kombu` loggers. A worker on v5 then logs nothing after its banner: no "received", no
    "raised unexpected", no traceback. v4 is unaffected. The terrain worker image sets `TERRAIN_CELERY_LOGS=1`,
    and `eddie_terrain.tasks` then turns `celery` propagation back on, at import and on `after_setup_logger`.
    Other containers keep the core's choice. Separately, the core's `OnFailureStateTask` stores the traceback as
    a list of lines, which a client sees as a tuple. `GET /terrain/tasks/<id>` now returns it as text. Worth
    raising with the core team: a worker that hides its own failures is hard to operate.

15. **SQLAlchemy 2.0 in the worker.** The first live task failed with `No module named 'psycopg'`. The worker
    environment had SQLAlchemy 2.1, which maps a plain `postgresql://` URL (the core's `get_database`) to
    psycopg 3; the core pins 2.0.48 with psycopg2. The worker now pins `<2.1`, the build checks that the
    driver loads, `check` opens the registry from the worker, and the library's own default URL names
    `postgresql+psycopg2` explicitly.

16. **First GeoFabrics run (12 Oct 2026), and what followed.** SH12 at 8 m through GeoFabrics: 8 LAZ tiles of
    NZ18_North (65 MB) downloaded, raw and hydrologic DEM in 33 s, gaps 0. Against the raster backend at 8 m
    the range agrees within 0.1 m (min -0.08 vs -0.10 m, max 65.45 vs 65.36 m); W7 compares properly.
    - **otCatalog identifiers.** Point clouds are `OTLAS.<n>`, not `OT.<n>`; the hosted test now accepts
      `OT` plus a product code and a dot. The real reply is a test fixture.
    - **PDAL plugin errors.** conda-forge's PDAL ships `readers.hdf` and `readers.icebridge`, which need
      `libhdf5_cpp.so.320`, absent from the solved environment. PDAL loads all plugins at start-up and
      printed the failures on every use, though LAZ reading (built in) was unaffected. The image now drops
      plugins with missing libraries and the build fails if load errors remain.
    - **GeoTIFF at every resolution** (Matt's request; amends plan 4.3). `terrain network` checks the
      resolution itself.
    - **x/y without `_FillValue`** in our netCDF (CF coordinate variables); `spatial_ref` stays a coordinate.

17. **Roughness by default with GeoFabrics; the OSM cache** (12 Oct 2026). `TERRAIN_PRODUCT=auto` (the new
    default) gives `geofabric` (DEM plus roughness `zo`) with the GeoFabrics backend and `dem` with raster,
    resolved after any fallback (Matt's request). The first `geofabric` run failed with "Did not successfully
    download the OSM data in 3 attempts". GeoFabrics' roughness stage fetches OSM roads through
    OSMPythonTools, whose response cache defaults to `./cache` in the working directory, and the worker can't
    create that in `/app`. GeoFabrics catches the PermissionError as a failed download. `gf.osm_cache()` now
    points the cache at `$TERRAIN_DATA_DIR/geofabrics/osm`. `check` probes Overpass and OpenTopography.
    Stage 1 runs no GeoFabrics bed estimation (no river, waterway or ocean inputs). Channels without ground
    returns are interpolated (`data_source` 0); channel work is Stage 2's.

**Interfaces for the Stage 2 agent.**

- **S2-9.** `stage1/source.py` defines the interface the raster backend needs, and a stopgap reader
  (`InterimLinzSource`) built on `linz_elevation`: all `<region>/<survey>/dem_1m/2193` collections meeting the
  area, profile priority first, newest capture first, the national mosaic last (fill only), and a per-cell
  survey index. When `acquire/elevation.py` exposes `ElevationSource(profile, http=, cache_dir=, stac_root=)`
  with `plan(bounds, product)` and `read(plan)` as documented there, `get_source` uses it and the stopgap can
  go.
- **S2-2.** Until `dataio` reads netCDF, `terrain network --dem <Stage 1 product>` passes the 1 m COG copy.
  When S2-2 lands, set `dataio.READS_NETCDF = True` and the CLI will pass the `.nc`.
- **S2-13.** `key.stage2_components(...)` and `key.provenance(...)` are ready for `run.py`.
- **S2-1.** `cli.py` calls `terrain_s2.run.main(argv)` when it exists, and `eddie_terrain.tasks.ensure_network`
  calls `terrain_s2.run.network(dem, dsm, aoi, params=, out=)`. Until then, `terrain network` runs the script.
- **Tests.** The Stage 1 tests skip when `xarray`, `netCDF4`, `rioxarray` or `SQLAlchemy` are missing. The base
  install needs them (and `libgdal-netcdf` for GDAL's netCDF reads). `environment.yml` is left to the Stage 2
  agent: adding `xarray netcdf4 rioxarray sqlalchemy libgdal-netcdf` there runs everything in one environment.

**Open (needs Matt or the workstation).**

- An AOI that straddles two LINZ surveys, for the W3 exit.
- The otCatalog date check (W4); the commands are in the workstation notes.
- Tagging `v0.1.0`, so versions read `0.1.x` rather than `0.0.1.devN`.
- Push access for Cowork, or apply the patch series by hand.

## 11. ML-0 and ML-1 build (from 9 Oct 2026)

**Plan agreed with Matt** (phases in §8): tiles selected only where council data exist (Waimakariri, HBRC,
Environment Southland, Auckland, ECan); KiwiRail, LINZ bridges and OSM used as labels inside those tiles
but not to select them. Wave 1: council culvert registers (Waimakariri, HBRC; ~80 LINZ tiles) on Matt's
workstation (D:, 638 GB free: ~0.5 GB per tile with rasters off and ML patches, so ~40 GB); wave 2: council
channels only (ES, Auckland; ~320 tiles) on the RTX 6000 machine. Steps: 0 library entry point (S2-1);
1 tile selection and folds (leave-one-council-out, sheets held out within councils, BW24 test); 2 batch
runner (parallel, resumable, GPU feature stage for some workers); 3 labels per candidate; 4 features and
oriented patches inside the run; 5 dataset assembly; 6 gradient-boosting scorer (weighted PU); 7
evaluation; 8 patch CNN (GPU); 9 integration (`p_structure`, `p_class`, `model_version`; council records
always included).

**GPU** (Matt's RTX 4000 Ada, cupy-cuda12x 14.2, parity test passed): quadrant BW24_10000_0402_SE features
73 -> 3.1 s, identical counts; ~1/3 faster per quadrant. Used for the feature stage in step 2.

**Manual crossing labels** (R1 rounds; the round-2 crossing fields were never filled; round-2 channel edits
exist at SH12 only: 41 reaches `exists = n`, for ML-3). Union of the review files, labels matched at 5 m,
the later file winning:

| site | files | y | n | unsure | conflicts | not at a current candidate (10 m) |
|---|---|---|---|---|---|---|
| SH12 | v1 candidates_for_review, review2 (prev) | 3 | 38 | 2 | 0 | 4 |
| AOI2 | v1 candidates_for_review, review2 (prev) | 23 | 26 | 3 | 1 | 3 |
| canterbury1 | ranked_for_review, review2 (prev) | 22 | 39 | 7 | 2 | 0 |
| canterbury2 | candidates_for_review, review2 (prev) | 38 | 36 | 15 | 3 | 0 |
| total | | 86 | 139 | 27 | 6 | 7 |

**Step 0 done: `terrain_s2.run.network(...)`** (S2-1). The chain moved from `scripts/run_network.py` into
`src/terrain_s2/run.py` unchanged; the script parses arguments and calls it. Returns `NetworkRun(info, out,
layers, state)`; `keep=True` returns the in-memory state (window, pipeline result, network, REM, road
distance, conditioned pass, channels, crossings) for ML-0 feature extraction. Outputs identical to 439f01d
(SH12, AOI2, canterbury1 with a REC2 context: every layer, raster, rasters.json and network.json; new
`scripts/compare_runs.py`). Tests 97 passed (benchmarks included). On Matt's workstation (13 Oct): the
quadrant BW24_10000_0402_SE identical to its previous run; CPU and GPU runs identical in every layer.

**Merge with Stage 1** (13 Oct): `stage1/w1-w9` (Cowork, W1-W9, 22 commits from 439f01d) merged with main
(aa975d8). One conflict: both added a section 10 here; Stage 1 keeps 10, the ML build is 11.
**S2-1 aligned with the plan's signature**, which Cowork's callers already use (`eddie_terrain.tasks.
ensure_network`: `network(dem, None, geometry, params=..., out=...)`; `terrain network` calls `run.main`):
`network(dem, dsm=None, aoi=None, roads=None, params=None, out=None, **options) -> NetworkResult` (info,
out, layers, paths, provenance (S2-13), state; `perf` property); the AOI may be a path, a geometry or a
GeoDataFrame; `params` and keyword options are the script's flags (unknown keys raise); `run.main(argv)` is
the command line. Outputs identical to the old script again (SH12, AOI2, canterbury1, and through `terrain
network`). `compare_runs.py --layers-only` skips rasters (for runs with `--rasters none`). Test failures in
the sandbox after the merge are the Stage 1 branch's own, from optional packages not installed here
(OSMPythonTools, the EDDIE core for `eddie/tests`): the same 6 failures and 2 errors on stage1/w1-w9 alone.
On Matt's workstation (Stage 2 environment) the same: 7 failed, 2 errors. They were meant to skip: the guard
in `eddie/tests/conftest.py` tried `import eddie`, which succeeds without the core because the repository's
own `eddie/` folder is importable as a namespace package (the repository root is on `sys.path`). The guard now
looks for `eddie.tasks`, `eddie.app` and Flask; `test_product_auto_and_osm_cache` skips its OSM part without
OSMPythonTools (it comes with GeoFabrics). Sandbox: 123 passed, 19 skipped, none failing. (Guards in Cowork's
files, changed by the Stage 2 agent to unblock the merge; for Cowork's review.)

**S2-9: one elevation reader** (`acquire/elevation.py`, 13 Oct). `ElevationSource(profile=None, http=,
cache_dir=, stac_root=, mirror=True)` with `plan(bounds, product, surveys=None)`, `read(plan)` and `pair(bounds,
priority=None)`, to the interface in `stage1/source.py`; `get_source` now returns it, and Stage 1's tests pass
on it unchanged. Every 1 m collection meeting the area (any region: a site's or tile's region no longer picks
the survey); profile priority, then newest capture, then most recently updated; `exclude` never; the national
mosaic last as fill; `lidar_source` per cell; the DSM planned over the DEM's surveys in the DEM's order;
`source_version()` (collections, `updated`, item checksums) for the generator key. Mirror: whole COG tiles under
`TERRAIN_DATA_DIR/cog/<collection path>/`, checked against `file:checksum` (sha2-256), a JSON sidecar per tile;
read in place for `file://` items. Stage 2 does not import Stage 1 (the record types are defined in
`elevation.py`, with Stage 1's field names); Stage 1's `NoElevationData` is now the shared one.
**Bundles** (`build_site`) read through it: a site's `survey` is a priority, not the only survey; writes
`<product>.tif` and `<product>_source.tif` (lidar_source); `site.json` lists every survey with its items and
the source version. Checked on canterbury1 served as a two-tile fake STAC: DEM and DSM identical to
`linz_elevation.fetch_product` (grid, values), and network outputs identical; rasters now carry the compound
CRS EPSG:2193+7839 (section 9 item 10). Fixed on the way: the item-index cache key had no product, so a DEM and
a DSM collection without `linz:geospatial_category` could share an index; the key now includes a hash of the
collection URL (existing index files are rebuilt once).

**S2-10: one cache root.** `build_site --cache` and `partition.py --cache` default to `TERRAIN_DATA_DIR` (Stage 1's
setting, default `~/terrain_data`): `stac/` (documents, item indexes), `cog/` (mirrored tiles), `snapshots/`
(one snapshot store for both stages; `site.json` records its location; bundles no longer hold their own),
`linz_collections/` (partition). `sources.yml` gains `linz_coastline` (51153) and `linz_mangrove` (50296),
disabled for bundles (Stage 1's `land.py` fetches them through `linz_wfs` and the store). `environment.yml` gains
xarray, netCDF4, rioxarray, SQLAlchemy and libgdal-netcdf, so both stages' tests run in one environment.
Tests: 128 passed, 19 skipped (sandbox).

**Warnings** (14 Oct): the three pytest warnings come from rioxarray 0.23.0 (`_spatial_utils.py` composes
transforms with `*`, pending deprecation in affine 3; unchanged on its master). Our own code raises none
(the suite passes with deprecations as errors). Silenced narrowly in `pyproject.toml`, as for rasterio;
`affine` pinned `>=2.4,<4` until both use `@`. `pyarrow` added for Parquet (step 5).

**ML-0 steps 1-3** (14 Oct; `terrain_s2/ml/`, scripts `select_tiles.py`, `run_tiles.py`, `build_labels.py`,
configs `ml/config/wave1.yml`, `ml/config/labels.yml`):
- *Step 1, selection* (`ml/select.py`): a tile is selected for a council when that council's `select_by` sources
  (wave 1: crossings) have at least `min_features` in it (coverage index counts per LINZ tile); KiwiRail and
  other sources never select. Manifest columns: council, folds, partition fields, council counts per label type,
  every label source's count. Trial on the committed index: 83 tiles, Waimakariri 45 (3 sheets: BW22, BW23,
  BW24; 1,011 council culverts), HBRC 38 (8 sheets; 176). Folds: `council` (leave-one-council-out), `sheet`
  (blocked cross-validation groups), `holdout` (BW24, the canterbury1/2 sheet: 12 tiles never trained on). The
  partition's `split` is kept for reference only: with so few sheets per council it puts every Waimakariri tile
  in test or validation and every HBRC tile in train.
- *Step 2, batch runner* (`ml/batch.py`): per tile the bundle (`acquire.site.tile_site`, moved from the script)
  and `run.network`; `done.json` with the parameters, their hash and the code version (skipped when the hash
  matches; `--rerun`, `--rerun-older`); `failed.json` and the batch carries on; spawned worker processes,
  `--gpu-workers` of them with `device=gpu`; a worker that dies is reported. Rasters off by default.
- *Step 3, labels* (`ml/labels.py`): per candidate, from the bundle's `crossings` (council, other asset
  registers), `bridges`, `crossings_implied` and Matt's review files (in config order, the later file winning
  within 5 m; 251 labels: 85 y, 139 n, 27 unsure). Matching at the crest (culvert midpoint; bridge by distance
  to its line); nearest candidate in reach (15 m; manual 10 m); priority council/asset/bridge, then manual, then
  implied; disagreements are conflicts; other candidates within a positive's reach are `near_positive`; labels
  in the core and floodplain without a candidate are misses. Weights: council, asset, bridge 1.0; implied 0.7;
  manual 0.6; unlabelled 0 here (set in training). Sandbox, the four sites: SH12 +3 -34, AOI2 +22 -23,
  canterbury1 +26 -39 (3 council, 2 implied, the rest manual; 2 implied misses; 1 conflict, manual n against an
  implied road crossing), canterbury2 +39 -36 (2 implied misses; 1 conflict of the same kind).

**Wave 1 started** (Matt, 14 Oct): `select_tiles.py` gave the 83 tiles of the trial (manifest committed,
6576e2b). First two tiles (HBRC, BH41): 823 s on the GPU and 1,124 s on the CPU (build 180-345 s of it, the first
download into the COG mirror), peak 10.1 and 9.5 GB, 2,970 and 2,246 candidates. Labels: 14 and 8 positives,
almost all bridges and implied crossings (HBRC records 3 and 1 culverts there), no negatives: positives are
~0.3-0.6 % of candidates in HBRC tiles. BW24_10000_0402 (an earlier full-tile run, with canterbury1 and the
reviews): +104 -37, 64 council culverts in the core of which 17 have no candidate within 15 m (27 %, the same
rate as the quadrant's 11 of 15 found), and 16 of 64 implied crossings likewise: the recall gap ML-3 is for.

**ML-0 step 4: features and patches** (`ml/features.py`, 14 Oct). Inside the run (`run.network(..., keep=True)`;
the batch runner does it by default, `--no-features` to skip; `FEATURES_VERSION` is in the done.json hash, so
earlier tiles rerun once, reusing their bundles). Per written candidate, `ml_features.parquet`: its own evidence
(h_b, gap, deck, vegetation, road distance, tiers as ordinals, one column per proposing test or source), for each
of 26 raster bands (the 17-band feature stack; DSM - DEM, REM, log10 upstream area, breach depth, depression depth,
residual depression, channel mask, centreline, road distance) the value at the crest, maximum and minimum within
5 m and mean within 10 m, and the nearest residual-pond outlet (distance, volume, depth, inflow): 141 columns.
`ml_patches.npy`: 64 x 64 m at 1 m, float16, 14 bands (`z_rel`, the DEM relative to the crest, and 13 of the above),
rotated so the local channel axis (skeleton second moments, nearest centreline cell within 10 m) runs along the
patch x axis; `ml_patches.json` names the bands. Only inputs available everywhere; never council layers.
canterbury1: 6.5 s for 261 candidates, 0.2 MB of features and 30 MB of patches (~115 kB per candidate), so a full
tile adds ~10-20 s, ~1.5 GB of memory and ~350 MB of disk (wave 1: ~29 GB).

**Status document**: `docs/status.md` (done, in progress, next, ownership, data layout), kept current with these notes.

**ML-0 step 5: dataset assembly** (`ml/dataset.py`, `scripts/build_dataset.py`, 14 Oct). For each tile of the
manifests with a finished run with features: labels rebuilt when missing or older than the run (a rerun replaces
the candidates); features and labelled candidates joined on (x, y) (same layer, same order; a mismatch stops that
tile); manifest fields added (council, sheet, split, holdout, region, survey); `cand_id` and the patch reference
(`patch_file`, `patch_row`: the tile's own `ml_patches.npy`, not copied, ~29 GB saved for wave 1). Writes
`candidates.parquet`, `misses.parquet` (labels without a candidate: the recall denominator), `tiles.csv` and
`card.json` / `card.md` (counts per council, split, label kind and class; the 139 feature columns, location and
identifiers excluded; versions of code, features, label config and manifests). canterbury1 as a trial: 261
candidates, +26 (council 3, implied 2, manual 21), -39, 6 unsure, 2 implied misses. Fixed on the way: the label
builder failed on a bundle with no label layers.

**Wave 2 config** (`ml/config/wave2.yml`): councils with channels and no culvert register, selected by channels:
trial on the index 266 tiles, Environment Southland 165 (19 sheets; 336 drains, long lines) and Auckland 101
(13 sheets; 10,833 channels). Positives: implied crossings, KiwiRail, bridges.

**High-performance workstation** (`docs/wsl/terrain_hpc.sh`, `.md`): one script in a WSL distro, no Docker:
`setup` (checks cores, the memory WSL sees, disk and GPU; micromamba; the environment from `environment.yml` with
conda-forge CuPy; a mirror of `main`; `~/terrain/env.sh`; a `terrain-hpc` command), `update`, `check` (versions,
a CuPy kernel, the tests), `labels`, `partition`, `batch` (workers from memory, ~12 GB per tile, at most half the
cores, two on the GPU; logs) and `dataset`. Windows side: `.wslconfig` (WSL takes half the RAM by default; 176 GB
for the 192 GB machine) and the distro moved to the data drive. Passes `bash -n` and ShellCheck; untested on the
target (the sandbox cannot reach conda-forge).

**Wave 1 finished** (15 Oct): 80 of 83 tiles; median 797 s on the GPU, 1,074 s on the CPU; features 50-122 s;
peak 9.5-10.3 GB. Dataset `wave1`: 173,284 candidates, +1,522 (council 619, implied 474, bridge 216, asset 158,
manual 55), -73 (manual only; HBRC has no negatives), 925 near a positive; misses 941 (Waimakariri culverts 468,
implied 319, KiwiRail 72, bridges 49, HBRC culverts 33): the chain proposes no candidate near roughly half of the
Waimakariri council culverts, the recall gap for ML-3. Three failures, all fixed:
- *two workers placing the same mirrored tile* (BL37_10000_0204, BW23_10000_0201: WinError 5 and 32 on a shared
  `.part` name; neighbouring tiles share COGs for their buffers): each writer now uses its own temporary name, and
  a tile another worker placed first is accepted;
- *a bundle whose build had failed counted as built* (BJ39_10000_0303: `site.json` exists, no DEM): the batch
  rebuilds a bundle without `dem.tif` or with elevation errors;
- *OSM: Overpass 504* (BW23_10000_0201, non-fatal): Overpass now falls back to two public mirrors and retries
  after 20, 60 and 120 s.
Also: source flags were one column per combination (`src_bump+gap+testA`: 179 feature columns, different per
tile); features v2 has one flag per test (`SOURCE_FLAGS`), and `normalise_source_flags` converts v1, so wave 1
needs no rerun. The code version in `done.json` and the card was the editable install's, fixed at install time
(every tile `0.1.1.dev16+ga6a32dcb3`); it is now `git describe` of the checkout.

**ML-1, step 6-7: the scorer** (`ml/train.py`, `scripts/train_scorer.py`, `ml/config/scorer.yml`, 15 Oct).
HistGradientBoosting on the feature columns; `p_structure` with positives from every label kind (their weights),
Matt's "n" as negatives, unlabelled candidates as weak negatives (total weight = the positives', spread evenly:
biased PU, a ranking), near-positives and "unsure" left out; `p_bridge` among positives of known class. Folds:
leave one council out, GroupKFold by sheet outside the holdout, and the holdout (BW24). Metrics, for the model and
for the tier ordering: recall at 50 / 100 / 200 / 500 candidates per tile over positives plus misses (and without
misses), by label kind; average precision (lower bound); ROC AUC on Matt's y / n where present; bridge AUC.
Writes `model.joblib` (final models outside the holdout, feature list, versions), `report.md`, `report.json`,
`fold_scores.parquet`. Synthetic test: beats the tiers on every fold.

**HPC start, warnings** (15 Oct): on the RTX 6000 machine WSL reported 2 cores (`nproc`), so `batch` sized 1 worker
(and asked for 2 GPU workers): `.wslconfig` `processors=` had not taken effect. `batch` now warns below 8 cores,
caps GPU workers at the number of workers (also in `run_batch`) and says how to choose them. The 384 test warnings
on Matt's workstation came from joblib's loader (`array.shape = ...`, deprecated in NumPy 2.5; fixed in joblib
1.6.0), found in the Windows *user* site-packages (`AppData\Roaming\Python\Python312`), which shadows the conda
environment's packages. Scorer models are now plain pickles (`model.pkl`, `train.load_model`).

**HPC worker sizing, again** (15 Oct): `nproc` said 64 in the shell but 2 in the script: GNU `nproc` honours
`OMP_NUM_THREADS`, which `env.sh` sets to 2 per worker. The script counts cores with `getconf _NPROCESSORS_ONLN`.
GPU workers: the feature stage is the only GPU stage (~10 s of a ~12-16 min tile), so the limit is GPU memory
when stages overlap, not compute; but CuPy keeps its memory pool for the life of the process. `pipeline.run` now
frees the pool after the feature stage and reports what it held (`gpu_pool_gb` in network.json, done.json and the
batch lines); the script allows one GPU worker per 8 GB of GPU memory (an estimate until those numbers come in),
up to all workers: on the RTX 6000 (96 GB), 12 of 12. Without the pool release (the code before this), 6 GPU
workers is a safe choice (Matt's), since each process keeps its pool.

**ML-1, first results** (`scorer_wave1`, 15 Oct; dataset `wave1` with all 83 tiles: 179,905 candidates, +1,541,
-73, 949 misses; features v2, 124 columns). Against the tier ordering, on every fold: recall at 100 candidates per
tile 0.29-0.57 against 0.08-0.30; average precision 6-9 x (holdout 0.37 against 0.056); leave-one-council-out
recall@100 HBRC 0.35 (tiers 0.24), Waimakariri 0.29 (0.13); bridge against culvert AUC 0.86-0.95. But on Matt's
labels (y against n, Waimakariri and the BW24 holdout) the model is near chance (AUC 0.54 and 0.56) where the tiers
reach 0.81, and it ranks his "y" low (recall@100 0.04-0.07). Reading: with every unlabelled candidate a weak
negative, the model learns what the inventories record (council road culverts, bridges, implied road crossings),
not what a structure looks like; Matt's "y" include private and farm crossings that no inventory holds, so it
scores them as non-structures. Also: KiwiRail culverts in HBRC are rarely found (recall@100 0.01): the features
have no distance to rail (roads.gpkg is roads only). Recall is bounded by the misses: in Waimakariri 786 of 1,716
positive labels have no candidate (ML-3).
Changes (15 Oct): context features at the dataset level (`ctx_*`: distance to LINZ road, its lanes and surface, to
rail, to tracks, to any OSM way, to buildings, buildings within 50 m; no rerun of the tiles); scope-aware PU:
unlabelled candidates are weak negatives only within `unlabelled_scope_m` (20 m) of a road or railway, where the
registers claim completeness, and get no weight elsewhere; `manual_weight` to raise Matt's labels; permutation
importance on the holdout in the report. The manual-label AUC is the measure to watch.

**HPC, cont.** (15 Oct): `update` refreshed the mirror but not `~/terrain/terrain_hpc.sh`, the copy that runs, so
the core-count fix never reached it. `update` now replaces the copy from the mirror. The batch checks that the GPU
is usable before starting GPU workers, and runs them on the CPU otherwise (a GPU worker without CuPy would fail
every tile). Windows' `nvidia-smi` does not list WSL processes, and with the pool released after the ~10 s feature
stage, low GPU memory and utilisation between stages are expected; the batch lines' `GPU ... GB` and
`network.json` `device` / `gpu_pool_gb` are the check.

**ML-1, second round** (15 Oct; run in the sandbox on Matt's `wave1` dataset, 179,905 candidates). Folds: leave one
council out and the BW24 holdout; recall@100 per tile (council culverts, in brackets), and the AUC on Matt's labels.

| variant | HBRC out | Waimakariri out | holdout | manual AUC |
|---|---|---|---|---|
| tiers | 0.24 (0.22) | 0.13 (0.10) | 0.08 (0.06) | 0.81 |
| all features, every unlabelled a weak negative | 0.34 (0.11) | 0.30 (0.27) | 0.31 (0.26) | 0.57-0.60 |
| ... trained only within 20 m of roads / rail | 0.33 (0.10) | 0.28 (0.25) | 0.32 (0.26) | 0.53-0.59 |
| unlabelled weight 0 beyond 20 m (`unlabelled_scope_m: 20`, Matt's run) | 0.26 (0.15) | 0.05 (0.05) | 0.06 (0.06) | 0.38-0.40 |
| no road features | 0.37 (0.26) | 0.24 (0.23) | 0.27 (0.25) | 0.52-0.59 |
| no road features, one distance to any way (**chosen**) | **0.43 (0.28)** | **0.30 (0.28)** | **0.30 (0.27)** | 0.60-0.61 |

Unlabelled weight ratio 0.3 to 3: no difference. Findings:
- *The scope rule was harmful*: with no negatives far from roads, every such candidate looks positive and floods
  the top of each tile. Default back to `null`.
- *Matt's labels never trained the model*: all 128 lie in the BW24 holdout, so `manual_weight` 3 changed nothing
  (the two runs are identical). They only test.
- *Councils record different structures*: HBRC's council culverts lie a median 182 m from roads (scheme drains);
  Waimakariri's at 1.4 m (road culverts); KiwiRail's ~20 m (rail). Road-specific features (distance to LINZ roads,
  lanes, surface, the road-based sources) let the model learn one council's kind and miss the other's; a single
  distance to the nearest road, track, railway or OSM way (`ctx_dist_any_way_m`, derived in training) keeps the
  physical fact (a crossing is where a way meets a channel) and generalises: HBRC council culverts 0.28 against
  0.11, KiwiRail culverts 0.27-0.52 against 0.01-0.27.
- *Matt's "y" are mostly small crossings*: median upstream area 2.8 ha against 25 ha for council and implied
  positives, ~10 m from roads against ~1.5 m (driveways, side drains); they separate from his "n" by local relief
  (`relief_med5_min5`, AUC 0.86), which the inventories hardly exercise. Matt (15 Oct): missing those is acceptable;
  council culverts (larger) matter most.
- *Misses*: 257 of 949 have a candidate 15-25 m away (label positions: council lines, 1:50k road centrelines),
  so the 15 m label radius undercounts; the rest (690, of which 367 Waimakariri council culverts) have none within
  25 m: candidate generation, ML-3.
Chosen configuration in `ml/config/scorer.yml` (`exclude_features`, `include_features`); its full report is
`ml/results/scorer_wave1_physical.md`: every fold 1.4-3.6 x the tiers at 100 candidates, AP 0.20-0.36 against
0.02-0.07, bridge AUC 0.86-0.95. Permutation importance: distance to any way 0.27, upstream area 0.07, tier 0.06,
DSM - DEM 0.05, then small contributions from the DEM features.

**Wave 2 stopped overnight** (16 Oct, RTX 6000 machine): 77 of 266 tiles done, no `failed.json`; the batch ran in the
foreground of a WSL terminal, which was gone in the morning (a Windows sleep or restart, a closed terminal, or the
VM's memory: 14 workers were then started, ~170 GB at ~12 GB each against 173 GB). GPU pool per tile 4.0-4.4 GB,
so the 8 GB per GPU worker estimate is safe. `terrain_hpc.sh` now has `start` (detached with `setsid nohup`,
restarted after an interruption until every tile is done, at most 5 attempts; Windows kept awake through
`SetThreadExecutionState` while it runs; out-of-memory kills from the kernel log recorded), `status` and `stop`, and
warns when the workers would need more than 85 % of WSL's memory.

**HPC, the overnight stop** (16 Oct): no Windows restart or sleep in the event log for that night, so the WSL session
itself ended (the terminal, or the VM). `start` (detached, restarted) is the guard; if it recurs, the supervisor log
says whether the kernel killed processes for memory.

**ML-1 step 9: scores in the run** (`ml/apply.py`; `run.network(..., crossing_model=...)`, `run_network.py
--crossing-model`). The candidates' features are computed as in training (the run's arrays, the bundle's context,
the derived distance to any way); the `crossings` layer gains `p_structure`, `p_bridge` and `model_version`; register
structures (council and asset sources of `ml/config/labels.yml`, or `record_sources`) in the AOI are matched to a
candidate within 15 m (`recorded`, `record`), and those without one are added as rows (`source` = `record:<source>`,
`tier` = `recorded`, `p_structure` = 1), so every recorded structure is in the product. The tiers stay.

**Misses, automated** (`ml/probes.py`, `scripts/diagnose_misses.py`). Inside the run, every register structure,
bridge and implied crossing in the core is sampled at its crest (the candidate features, distance to the nearest
candidate, to the channel map, to the network centreline, floodplain) and given the step where the chain lost it:
`found` (a candidate within 15 m), `position` (within 30 m), `outside_floodplain`, `no_channel` (no channel map
within 10 m), `not_in_network` (channel map but no centreline: cleaned away), `no_crossing_test` (the network passes
but no test fired). The batch writes `ml_probes.parquet` for every tile from now on (outside the done.json hash, so no
reruns); `diagnose_misses.py --compute` reruns the network for tiles run before (outputs unchanged) to add it, and
reports the reasons by council and label kind with the crest medians of lost against found labels.

**ML-1b: the patch CNN** (`ml/cnn.py`, `scripts/train_cnn.py`, `ml/config/cnn.yml`). PyTorch; the 14 oriented bands
plus a valid-cell band, robust scaling; flips along both axes; four convolution blocks (32-128 channels), global
pooling, one logit. Training as the scorer (label weights, Matt's "n", unlabelled as weak negatives), unlabelled
re-sampled each epoch (10 per positive), the epoch chosen on validation tiles by AP. Folds: leave one council out and
the holdout; reports the CNN, the gradient-boosting fold scores (`--scorer`), their ensemble (mean of per-tile
percentile ranks) and the tiers. Not run in the sandbox (no PyTorch, no patches here): the data handling is tested,
the network runs first on Matt's workstation.

**First runs of step 9, the probes and the CNN** (16 Oct). Scored quadrant BW24_10000_0402_SE: 13 candidates matched
to recorded structures, 2 recorded structures added. `diagnose_misses.py` found no runs and the CNN wrote to
`C:\Users\<user>\terrain_data`: `TERRAIN_DATA_DIR` was not set in that PowerShell session, so every default path
pointed at the home folder. Scripts now say so (once, on stderr), and `diagnose_misses.py` names the folder it looked
in. The CNN ran on the CPU: a CPU build of PyTorch (2.7.0+cpu) in the Windows user site-packages shadowed the
environment, and pip saw it as installed. `train_cnn.py` now stops when it has a CPU build and an NVIDIA GPU is present
(`--cpu` to go on). Smoke run (2 epochs, CPU): CNN recall@100 0.13-0.25, between the tiers and the scorer; the
ensemble below the scorer alone; manual AUC 0.60-0.64. To be judged on the GPU with 15 epochs.

**Miss diagnosis, Waimakariri** (16 Oct, 12 tiles, 305 labels): council culverts 58 found, 14 within 30 m, and of the
57 lost, 43 have *no channel* mapped within 10 m, 11 have the network passing with no crossing proposed, 3 were cleaned
out of the network; implied crossings likewise (49 of 54 lost: no channel). Lost labels sit on tiny catchments
(median upstream area 10^2.7 = ~500 m2 against 10^5.1 for those found), low DEM barriers (0.34 m against 0.92 m)
and 32-49 m from the channel map: small field and roadside drains the channel map does not see. A scorer cannot
recover them; channel detection must (ML-3). The 30 m "position" cases (36 of 305) and the 257 wave-1 misses with a
candidate 15-25 m away point to the label radius: 25 m from now for council, asset, bridge and implied labels.

**ML-1b, the CNN on the GPU** (`cnn_wave1`, 15 epochs): below the scorer on every fold (recall@100 0.20-0.27 against
0.30-0.43; holdout AP 0.22 against 0.34); the rank-mean ensemble no better than the scorer except at 500 candidates;
manual AUC 0.56-0.62 (scorer 0.60-0.61). The patches lack the scorer's main signal (distance to any way: tracks, OSM
ways, rail; the patch has LINZ road distance only). Next for it: the scalar features into the CNN head (hybrid), or
the CNN score as a stacked feature of the scorer; behind ML-3 in priority.

**Wave 2** (16 Oct): 259 of 266 tiles; 7 Auckland tiles (AZ32, BB33) failed every retry, CPU or GPU, with "Expecting
value: line 1 column 1 (char 0)" in the elevation step: an empty or half-written JSON cache file (parallel workers
writing one STAC cache entry, or a worker stopped mid-write) that every retry read again, or a non-JSON response.
Cache files are now written atomically and re-fetched when unreadable (`acquire/cachefile.py`: STAC documents, item
indexes, mirror sidecars, partition collections); `Http.json` names the URL and the first bytes when a body is not JSON.

**Waves 1 + 2** (17 Oct, RTX 6000 machine; `ml/results/scorer_waves12.md`): dataset `waves12`, 345 tiles, 686,305
candidates, +4,090 (bridges 1,529, implied 958, KiwiRail 830, council 718, manual 55), 1,085 misses; labels at 25 m.
Scorer, leave one council out, recall@100 per tile: Auckland 0.51 (tiers 0.21), Environment Southland 0.73 (0.45),
HBRC 0.53 (0.25; wave 1 alone 0.43), Waimakariri 0.30 (0.13); holdout 0.30 (0.09); AP 0.29-0.48 against 0.02-0.07;
bridge AUC 0.92-0.98; manual AUC 0.60-0.65 (wave 1 0.60). Over labels that have a candidate only (scoring alone):
council culverts 0.37 (HBRC) to 0.45 (Waimakariri), implied crossings 0.47-0.81, KiwiRail 0.45-0.74, bridges
0.67-0.85. Distance to any way remains the main feature (0.28), then DSM - DEM, upstream area, breach depth.
Four wave-1 tiles (BW23_10000_0201, 0202, 0302, 0303) were skipped: features and labels disagreed. They were among the
tiles `diagnose_misses.py --compute` reran, which rewrote network.gpkg (on the GPU, where the batch had used the CPU)
without the features: a few candidates differ between the two runs. `--compute` now runs in a scratch folder and leaves
the tile's run as it was; the four tiles need `run_tiles.py --rerun`. (CPU and GPU runs agreed exactly on the quadrant
compared on 13 Oct; on these tiles they do not.)

**ML-3 draft**: `docs/ml3_channel_model.md` (labels and snapping, chips, U-Net with clDice, integration into the run,
phases, decisions for Matt).

**Folds, revised** (17 Oct, with Matt): leaving a council out tests transfer to a different kind of area whose
registers record different things; single tiles would be too optimistic (neighbours share drains and surveys). The
primary folds are now spatial blocks (a sheet's tiles two 1:10k rows at a time) dealt into 5 folds with every council in
each (`train.folds`, `blocks`; StratifiedGroupKFold); leave one council out is the second measure; the BW24 holdout
stays. Scorer on `waves12`, out of fold over blocks: recall@100 0.59 against the tiers' 0.29, AP 0.42 against 0.03;
over labels with a candidate, council culverts 0.55, implied 0.73, KiwiRail 0.59, bridges 0.84
(`ml/results/scorer_waves12_blocks.md`). Waimakariri has few blocks and spreads unevenly across folds.

**ML-3 decisions** (17 Oct): `docs/ml3_channel_model.md` section 7: per-council label weights (Environment Southland
higher; Auckland lower, its unrecorded detections ignored, since its network runs underground), the block folds, saved
rasters (`--rasters all`, ~1 TB of the RTX 6000 machine's ~10 TB free) rather than chips made in the run, width from the
council's attribute with fallbacks, and review sets from model-data disagreement (Matt uses the LINZ basemap).
Handover for the work from ML-3a on: `docs/handover_ml3.md`.

**HPC, the VM stopping** (16 Oct, the `--rasters all` rerun): WSL closed every ~20 minutes (the terminal dropped
back to PowerShell; the supervisor log had no "ended" line). The Windows System log had "low virtual memory" events
(Resource-Exhaustion-Detector 2004) naming vmmemWSL at 161-165 GB just before each stop: `.wslconfig` gave WSL 176 GB of
191 GB (our own advice in `terrain_hpc.md`) and Windows had no page file (commit limit = RAM). Linux used ~100 GB for
10 workers (peaks 9.6-10 GB per tile, unchanged by the rasters) and filled the rest with file cache from writing the
rasters; Windows counts all of it. Very probably the cause of the overnight wave-2 stop too. Fix: `memory=150GB`,
`autoMemoryReclaim=dropCache`, a page file, and the file cache emptied every minute during a batch (WSL returns freed
pages to Windows). `terrain_hpc.sh` now reports Windows' margin beside WSL (`check`, `start`; warning under 32 GB),
empties the cache while a batch runs (`start`, through sudo), and counts the tiles finished since the batch started
(`status`: a rerun with new parameters leaves the old done.json until each tile is redone). The distro's disk was at its
1 TB default with 648 GB free against ~550 GB of rasters still to come: enlarge it with `wsl --manage terrain --resize 2TB`.

**ML-3a step 1: channel widths** (17 Oct; `scripts/probe_source.py --fields --values` on the four sources, and the raw
attributes in the 349 bundles). None of the four records widths usably:
- *Waimakariri* (3,174 features): `TOP_WIDTH_m`, `BASE_WIDTH_m`, `WIDTH_m`, `CHANNEL_FORM` exist but are empty
  (`DEPTH_m` on a handful). Mapped anyway, so values flow through if the council fills them.
- *HBRC* (809) and *Environment Southland* (358): no width, depth or form field; Environment Southland has no class
  field either (Name, District, Catchment, maintenance schedule), so its lines take the drain class.
- *Auckland* (12,142): `SW_WIDTH_TOP_MM` (~1 % filled, median ~3.5 m) and `SW_WIDTH_BASE_MM` (~4 %, but most of those
  1-3 "mm": metres in a mm field, presumably). Mapped as mm; ML-3 drops widths outside 0.3-30 m rather than guessing
  units. `SW_ASSET_TYPE` gives a form: unlined 9,107, lined 1,658, swale 1,296, flume 71.
So the half-width comes from the fallbacks (`ml/channel_labels.py`, `ml/config/channels.yml`): the council's width if
plausible; a line mostly inside a wide-channel polygon (network.gpkg `rivers`) takes the polygon; the physics channel
map's half-width along the snapped line (distance to the edge of `channel_mask`, median, clipped to 0.5-4 m) where at
least half of the line lies in the mask; otherwise a default by class (drain 1 m, stream 2 m, race 0.75 m). Council
lines are harmonised again from the bundles' raw layers with the current `sources.yml`, so new mappings need no bundle
rebuild. Per-line weight: the council's positive weight (Environment Southland 1.5, Waimakariri and HBRC 1.0, Auckland
0.7) times a form weight (swales 0.5, to be confirmed). The channel label schema gains `form`, `width_m` and
`base_width_m`.

**ML-3a step 3: snapping council lines to the bed** (17 Oct; `ml/snap.py`, `channel_labels.tile_channels`,
`scripts/snap_channels.py`; first on a 1 km clip of BW24_10000_0402, Waimakariri, 10 lines, 4.8 km). Least-cost path
in a +-15 m corridor; cost per metre `0.02 + exp(-depth / 0.15) + 0.3 (d / 15)^2`, with depth = max(11 m black
top-hat, half the 21 m one): the 21 m top-hat alone is high in paddock hollows (field median 0.04 m, 90th percentile
0.18 m), the 11 m one less so (0.02, 0.09). Long lines go in 200 m pieces, each starting where the last ended. A line
counts as snapped when 60 % of its path has the 11 m top-hat >= 0.10 m; otherwise it keeps its council geometry at
half weight. The check is independent of the cost: at points every 5 m, is the DEM's lowest point across the line
(+-6 m) within 2 m of it?
- *On the clip*, over the drains (rivers excluded: their polygons are the label): the check rose from 0.46 (council
  geometry) to 0.82 (snapped), median move 2.9 m. Two drains the physics map does not hold at all (286602, 0.3-0.6 m
  deep and ~5 m wide; 286656, 0.1-0.3 m deep) were found 3-6 m from their council lines: the kind of drain ML-3 is for.
- *A doubtful case*: 286253 runs parallel to a large drain ~18-20 m away, on a raised strip (a road or a bank), with
  only a faint hollow beside it; its path is on a bed for 64 % of its cells, so it snaps, just. The corridor keeps it
  off the large drain. `min_bed_frac` is to be set from the per-council distributions over all tiles
  (`channels_summary.csv`), not from one clip.
- *Widths after snapping* (clip): physics 37 % of the length, default 37 %, river polygons 27 %.
Swales (Auckland): Matt (17 Oct) wants them in at reduced weight provided they do not harm the model, so ML-3b compares
swale weight 0.5 against swales ignored on Auckland's held-out blocks.

**Snapping, first full pass** (17 Oct; 217 tiles with finished rasters, `channels_summary.csv`; length-weighted;
"check" is over non-river lines that snapped, council geometry -> snapped geometry):

| Council | Tiles | km | Snapped | Check | Median move | Widths: physics / default / river |
|---|---|---|---|---|---|---|
| Waimakariri | 43 | 1,088 | 85 % | 0.50 -> 0.79 | 2.6 m | 41 / 49 / 10 % |
| HBRC | 30 | 690 | 82 % | 0.82 -> 0.89 | 0.3 m | 47 / 25 / 28 % |
| Environment Southland | 41 | 258 | 91 % | 0.25 -> 0.61 | 4.3 m | 19 / 67 / 14 % |
| Auckland | 101 | 805 | 84 % | 0.52 -> 0.72 | 1.3 m | 14 / 19 / 66 % (council 1 %) |

The check never got worse except on 4 Auckland tiles. HBRC's lines are drawn on the bed already. Questions, before the
label rasters: (1) Auckland's 66 % "river" (36 of 101 tiles over half): constructed stormwater channels lying mostly
inside the physics wide-channel polygons, which would make the polygons Auckland positives; tidal flats or broad
urban channels in the polygons? (2) Environment Southland's scheme drains are moved furthest (4.3 m) and mostly take
the 1 m default width, though they are large drains: are they outside the physics channel mask? (3) Its check stays
low: on a wide flat bed the DEM has no single lowest point, so the check now also accepts a line lying in the lowest
quarter of a cross-section with at least 0.2 m of relief (SNAP_VERSION 2; on BW24_10000_0402, 0.49 -> 0.86). Clips of
BA31_10000_0305 and CD08_10000_0502 (`scripts/clip_run.py`) to look at (1) and (2). The summary's per-council width
shares averaged over the tiles that had each source (they summed past 100 %); now a missing source counts as 0 %.
Running the snapping beside the batch stopped WSL again (memory): run them one after the other.

**Snapping, the two clips** (17 Oct; `clip_run.py` windows of BA31_10000_0305 and CD08_10000_0502):
- *Environment Southland: false snaps.* The council lines are coarse (DR-0111: 12 vertices over 3 km) and drawn ~25 m
  off the scheme drain. With +-15 m the drain was out of reach, and the path followed paddock furrows (11 m top-hat
  0.1-0.3 m, common on Southland pasture), passing the 0.10 m bed test: "snapped", 25 m from the drain. The bed check
  passed it too (0.62), so it does not catch this. Corridor and bed tested on the clip: +-25 m reached the drain at
  0.10 m, +-40 m at 0.10 or 0.30 m (1.5 m from the drain, check 0.89); at +-15 m with a 0.30 m bed the line is
  correctly left unsnapped. Now per-council snapping parameters, Environment Southland +-40 m and a 0.30 m bed; on the
  clip 97 % snapped, check 0.24 -> 0.90, and the widths come from the physics map (97 %) instead of the 1 m default.
  So the first pass's Environment Southland figures (91 % snapped, 4.3 m move) included false snaps.
- *Auckland: the "river" lines are gully streams.* 52 of the tile's 67 km of council line lie in 200 wide-channel
  polygons about 8-17 m across (2A/P), along the incised stream gullies of west Auckland: channels, not tidal flats,
  but wider than the stream bed, and branching into gully arms that hold no council line. A river line now labels its
  polygons only within 20 m of itself (`width.river_reach_m`). Widths in these gullies stay generous; the U-Net's
  output is skeletonised to centrelines (ML-3c), so this matters less than the positions.
- *A new diagnostic*, `physics_frac`: the share of a snapped line within 3 m of the physics channel mask (BW24 0.47,
  BA31 0.96, CD08 0.88). With `bed_frac` and the move, it flags snaps onto weak features for review.
- *Footprints*: `ml_channels.gpkg` now also has `council_footprints`, the label polygons per line (the half-width
  buffer, or the river polygons within reach), with council, width source, snapped and weight: step 4 rasterises them.
- Vectors are written in NZTM (EPSG:2193) even where the rasters carry NZTM + NZVD2016: the compound code written by
  one PROJ could not be read by another. SNAP_VERSION 3.

**Snapping, all 349 tiles** (17 Oct, SNAP_VERSION 3, run alone; length-weighted; check over non-river lines that
snapped, council -> snapped; `physics_frac`: share of the snapped length within 3 m of the physics channel mask):

| Council | Tiles | km | Snapped | Check | physics_frac | Move | Widths: physics / default / river |
|---|---|---|---|---|---|---|---|
| Waimakariri | 43 | 1,088 | 85 % | 0.56 -> 0.87 | 0.62 | 2.6 m | 41 / 49 / 9 % |
| HBRC | 38 | 758 | 82 % | 0.88 -> 0.95 | 0.90 | 0.3 m | 45 / 23 / 31 % |
| Environment Southland | 165 | 1,393 | 92 % | 0.51 -> 0.92 | 0.92 | 3.2 m | 47 / 10 / 43 % |
| Auckland | 101 | 805 | 84 % | 0.63 -> 0.85 | 0.63 | 1.3 m | 14 / 19 / 66 % |

No failures; the check got worse on 2 tiles (Auckland). Environment Southland now lands on the physics map (0.92;
its scheme drains are large, many over 8 m wide, hence 43 % river), where the +-15 m pass had moved its lines onto
paddock furrows. Waimakariri and Auckland have the most snapped length off the physics map (0.62-0.63): drains the
physics chain does not hold, the reason for ML-3. Ready for the label rasters.

**Wave 3, first tranche** (17 Oct; Matt agreed the plan: ML-3 end to end on waves 1+2, wave 3 alongside, then
brought in). Enabled in `sources.yml` from `sites/candidates/sources_candidates.yml` (probe findings kept in their
comments): `waikato_lds_drains`, `wrc_floodgates` (licence to confirm), `hauraki_land_drains`,
`otago_scheduled_drains`, `gisborne_rural_drains`, and `ecan_drains` replaced by the 2019 bylaw layer with its
filter. `ml/config/wave3.yml`: selected by channels, at most 60 tiles per council (most council lines first), tiles
of waves 1 and 2 excluded (`exclude_manifests`; ECan's drains also cover Waimakariri tiles, whose labels stay as
they are), and Gisborne held out whole (`holdout_councils`: a new landscape never trained on, the test of a national
rollout). Councils added to `channels.yml` at weight 1.0 (scheme drains only, unrecorded detections ignored), with
the default snapping until their first pass is checked; `wrc_floodgates` added to the council crossing sources
(through stopbanks, not under roads: report them apart). Ownership: this thread keeps `sources.yml`, `ml/` and the
scripts; the council-data thread keeps `sites/candidates/` (licences, tranche 2, and visual checks of wave 3's
snapping from a brief).
**Wave 3 manifest** (17 Oct; Matt on the workstation): the six sources indexed (LiDAR tiles with features:
Waikato 113, ECan 115, Gisborne 44, Hauraki 28, Otago 28; floodgates 58), then `select_tiles.py`: 220 tiles, none in
waves 1 + 2 (349 excluded): ECan 60 of 115 (14 sheets), Waikato 60 of 113 (11 sheets), Gisborne 44 (9 sheets, all
held out), Hauraki 28 and Otago 28 (all). Every tile has a DSM. Council lines per tile: median 23 (Waikato), 28
(Hauraki), 11.5 (Otago), 5 (ECan), 1 (Gisborne: the held-out set is thin, 422 lines over 44 tiles). Floodgates in
the tiles: Waikato 256, Hauraki 125. ECan's tiles are mostly at survey edges (87 %; eight Canterbury surveys).

**ML-3a step 4: label rasters** (17 Oct; `ml/channel_rasters.py`, `scripts/build_channel_labels.py`, run by
`terrain_hpc.sh channels` after the snapping): `ml_channel_labels.tif` per run, on the saved rasters' grid, bands
`label` (1 / 0 / 255 ignored) and `weight`. Rules in order: positives are the footprints of snapped lines at their
line's weight (overlaps take the larger); an unsnapped line's corridor is ignored rather than positive (a departure
from the design's "down-weighted": a line the snapping could not put on a bed is drawn beyond the corridor or not
visible in the DEM, so a positive at its council position would be wrong either way; `labels.unsnapped: positive`
restores the design); a 3 m ring around positives ignored; unrecorded physics channel cells ignored; everything else
negative at the council's weight (0.05), except under `negatives: flat` (Auckland), where incised ground (11 m
top-hat >= 0.05 m or 21 m >= 0.10 m) is ignored; cells with no data ignored. Matt's channel reviews (hard negatives)
are not in yet: their files are site runs, not tiles. On the three clips: Waimakariri positive 2.9 %, ignored 3.6 %;
Environment Southland 0.24 % and 1.3 %; Auckland 0.9 % and 40.6 % (the flat rule ignores most urban ground). The
positive : negative weight ratio, 0.07-0.6, is left to the loss (class weighting in ML-3b). Brief for the
council-data thread's visual check of wave 3's snapping: `docs/qa_wave3_snapping.md`.

**HPC: the data on their own disk, and the system disk lost** (16 Oct): `~/terrain_data` (1.0 TB, 17,392 files) was
copied with rsync (17 min at ~900 MB/s) to an ext4 VHDX on E: attached with `wsl --mount` (a logon task reattaches it)
and linked from `~/terrain_data`; rsync's check listed only `lost+found` (made by mkfs, root's: now excluded). The
optional compaction of the system disk (diskpart, attach read-only, compact) reported success, but WSL then refused the
file (`HCS/ERROR_FILE_CORRUPT`) although it copied cleanly, was neither sparse nor compressed, and chkdsk found the
drive clean; cause unknown. The distro was rebuilt in under an hour (`terrain_hpc.md` section 5): the data disk was
untouched. Lessons in the doc: back up before compacting (now marked optional), link the data before `setup`, fetch
the script from GitHub (a Windows clone's copy has CRLF endings), and `update` installs it into `~/terrain`.

**ML-3a step 4 on waves 1 + 2** (16 Oct; `channel_labels_summary.csv`, 349 tiles, no failures): positives 0.24 %
(Waimakariri), 0.28 % (HBRC), 0.13 % (Environment Southland), 0.20 % (Auckland) of cells, 21.7 M cells in all;
ignored 4.2 %, 13.3 %, 4.7 %, 39.1 % (Auckland's flat-only negatives); 21 tiles without positives (lines unsnapped or
at the edge). Positive weight is 4-7 % of the negative weight: the sampling (half the chips on channels) and the loss
rebalance it.

**ML-3a step 5: chips** (16 Oct; `ml/chips.py`, `scripts/build_chips.py`, `terrain_hpc.sh chips`). 128 m windows of
23 bands (features.tif's 17; REM, log10 upstream area, breach and depression depth, DSM - DEM from hydro.tif; the
distance to any way, capped at 500 m, rasterised once per tile into `ml_ways.tif` from the bundle's roads, rail,
tracks and OSM ways, so the scorer's key context is an input without saying whose inventory a way is in) with the
label raster's label and weight; read across tile edges from the other runs of the manifests (a cell no run covers
is ignored). The physics channel mask is not an input. 300 per tile: half on positives, a quarter hard (unrecorded
physics channels; crests of labels the chain lost, `no_channel` and `not_in_network` in the probes), the rest random,
centres jittered by up to 32 m and 40 m apart. Stored float16 per tile (`<dataset>/chips/<tile>.npz`, ~0.38 MB a
chip compressed, ~115 MB a tile, ~65 GB for waves 1-3) with `chips.parquet` (tile, council, wave, holdout, kind,
positive and ignored shares: `train.folds` applies to it as to the scorer's dataset) and the card (counts per
council and kind; per-band mean and standard deviation for normalisation). On the three clips, 60 chips each:
positive, label and ways aligned; Environment Southland's sparse positives filled with random chips.

**Wave 3: the LINZ key, and DSM gaps** (16 Oct). The rebuilt distro's `env.sh` had an empty `LINZ_API_KEY`, so the
first wave-3 bundles had no LINZ roads, tracks, rail, buildings, bridges, embankments or dams (each source's failure
is recorded in site.json and the build carries on, and a bundle with a DEM counts as built). Stopped, key set, the
affected bundles' site.json and runs' done.json removed, restarted. The batch log then filled with numpy's all-NaN
warnings from `crossings.py` (DSM - DEM over a crest where the DSM has no data: water, or a survey edge where the
DSM covers less than the DEM); harmless (the values are NaN, which the scorer takes), now computed quietly
(`_dsm_stats`). `scripts/check_runs.py` (`terrain_hpc.sh check-runs`) scans a manifest's bundles and runs after a
batch, and after the channel and chip steps: source errors (the LINZ key called out), DEM and DSM valid fractions and
DSM gaps, done / failed, the outputs a finished run has, probes errors, then snapping, label rasters, positives, the
ways raster and the chips; one row per tile with its issues, and `--list ISSUE` for a rerun list.

**Wave 3: OSM failures** (17 Oct; `check_runs.py`). After the batch, 70 of 220 bundles had no OSM layers (Overpass
failed on every server through all retries); rebuilding them with 6 workers left 22. The public Overpass servers
limit each address to a couple of concurrent queries, so parallel workers fail however patient each one is. OSM feeds
no labels, and road crossings use the LINZ roads, but OSM ways are part of the distance to any way (the scorer's key
feature, and a chip band), so tiles without them would skew it. `acquire.build.refresh_source` fetches one source
again for a built bundle and merges it (that source's rows replaced, others kept; site.json's error removed);
`scripts/refresh_source.py` does it one tile at a time with pauses and retries, then removes done.json so the next
batch reruns the network and features with the bundle as it is (it counts as built, so it is not rebuilt).

**OSM from a local extract** (17 Oct). Overpass stayed slow and kept failing even one tile at a time, and was
probably part of why the batches were slow. Matt downloaded Geofabrik's `new-zealand-latest.osm.pbf` (386 MB).
`scripts/osm_extract.py` converts it once (GDAL's OSM driver through pyogrio, streamed in batches) into
`<data>/osm/new-zealand-osm.gpkg`: layer `ways` (highway, railway, waterway and tunnel=culvert ways, with the
same tags Overpass returned, `other_tags` parsed) and `buildings` (polygons, multipolygon relations included), in
NZTM, R-tree indexed, with a .json giving the source file's date. The `osm` entry of `sources.yml` names it
(`extract`); when the file exists, bundle builds and `refresh_source.py` read the window from it (no network, any
number of workers), and the source record says which extract and its date; otherwise Overpass as before. Not the
Geofabrik shapefile or GeoPackage: they drop tags such as tunnel=culvert.

**Wave 3: snapping and labels** (17 Oct; all 220 tiles, default snapping; length-weighted, check over non-river
snapped lines, council -> snapped):

| Council | Tiles | km | Snapped | Check | physics_frac | Move | Widths: physics / default / river |
|---|---|---|---|---|---|---|---|
| Waikato | 63 | 1,796 | 98 % | 0.50 -> 0.92 | 0.93 | 1.8 m | 83 / 4 / 13 % |
| ECan | 60 | 970 | 98 % | 0.62 -> 0.91 | 0.86 | 1.4 m | 72 / 12 / 15 % |
| Hauraki | 26 | 678 | 99 % | 0.78 -> 0.98 | 0.98 | 0.8 m | 69 / 0 / 30 % |
| Otago | 28 | 510 | 94 % | 0.47 -> 0.90 | 0.93 | 1.5 m | 76 / 8 / 16 % |
| Gisborne (held out) | 44 | 581 | 68 % | 0.86 -> 0.97 | 0.98 | 0.5 m | 40 / 13 / 47 % |

(Councils by line length per tile, so Hauraki and Waikato share some tiles.) No tile got worse; the scheme drains of
the new councils snap cleanly with the default settings. Gisborne's 32 % unsnapped are its long river lines (13-16 km
in a tile) on wide flat beds, where the 11 m top-hat bed test fails; their tiles had no positives (12 of 44), because
unsnapped lines' corridors were ignored. A river line's label is the polygon wherever the line was drawn, so river
lines are now positive whether snapped or not (LABEL_VERSION 2), and the footprints are rebuilt in the label step: a
river line takes its polygons within max(20 m, the polygon's mean width 2A/P) of it, so a line along one bank of a
wide river still labels the river across, while a short line in a gully still does not label the side arms. Labels
and chips rerun; the snapping stands. Labels before the fix: positives 0.19-0.39 % of cells, ignored 5-15 %.

**ML-3b: the U-Net, first version** (17 Oct; `ml/unet.py`, `scripts/train_unet.py`, `ml/config/unet.yml`,
`terrain_hpc.sh unet`). A plain U-Net (32 channels at the top, 4 levels, group norm) on the 23 bands standardised by
the card. Loss on cells not ignored: BCE balanced between the classes (the label weights rank cells within a class)
plus 0.5 x soft clDice (its soft skeletons reward unbroken centrelines). Chips sampled with councils balanced
(weight ~ council size ** -0.5), flips and quarter turns (every band is direction-free), bfloat16 on the GPU,
one-cycle learning rate, early stopping on 10 % of the training tiles, which also set the threshold (best centreline
F1). Each tile's chips are unpacked once into memory-mapped .npy files (~230 MB a tile, ~130 GB for waves 1-3).
Evaluation per council, against the physics channel mask as the baseline (kept in the chips from CHIPS_VERSION 2, not
an input): AP over cells not ignored, centreline recall and precision at 3 m (skeletons; predicted centreline in
ignored cells is not counted against precision), and recall by upstream area (< 0.1 ha, 0.1-1 ha, 1-10 ha, > 10 ha):
the design's check is recall well above the physics map's below 1 ha. The physics map's precision and AP are not
reported: its channel cells off council lines are ignored in the labels (unrecorded channels), so it cannot score a
false positive and would show 1 by construction; the model's precision is judged by the review sets. Folds from `train.folds` (blocks, council,
holdout) and "final"; `--subsets` trains on a share of the training tiles for the learning curve. Chips overlap, so
the measures compare model and physics on the same cells rather than measure lengths. First check on CPU, the three clips
(120 training chips, 6 epochs, base 16, BW24 tested): AP 0.76, centreline recall 0.72 (physics 0.78), precision 0.63;
it learns, and nothing more can be read from so little.

**PyTorch in the test run** (17 Oct): on Matt's Windows workstation (PyTorch in the conda environment), the full
test run aborted ("Fatal Python error: Aborted") in numpy.linalg.solve under rasterio's rowcol in `test_acquire`:
`test_ml_unet` imported PyTorch at collection, so its OpenMP runtime sat in the pytest process next to numpy's, and on
Windows that kills the process at the next threaded linear algebra. The U-Net checks now run in their own process
(`tests/unet_cases.py`, started by `test_ml_unet`), so the pytest process never loads PyTorch.

**Chips for waves 1-3** (17 Oct; `ml3_waves123`): 170,700 chips from 569 tiles (300 each): positive 57,454,
hard 42,675, random 70,571; positive cells 2.2 % of a chip on average, ignored 12.7 %. The scan after the chips:
19 tiles without positives, 23 mostly sea, the 3 DSM gaps; 11 "failed" were failed.json files left by earlier
attempts of tiles done since (now reported as `stale_failed`); and 60 bundles of waves 1 + 2 (Environment Southland
53) still lack OSM from the original Overpass fetches. Their chips' distance-to-way band misses OSM-only ways
(driveways, farm tracks); the fix: `refresh_source.py --keep-done` from the OSM extract (no network rerun: the network
uses LINZ roads), then `build_chips.py --redo <tiles>` remakes their ways rasters and chips, and the U-Net unpacks
chips newer than its cache again. Their scorer features (ctx_dist_osm_way_m) wait for the next scorer dataset, which
reruns those tiles. First U-Net run (blocks:1/5, holdout) started on the RTX 6000 machine.

**ML-3b, first run** (17 Oct; `unet_v1`, RTX 6000 machine). Fold blocks:1/5 (111,900 training chips, 42,000 test
chips in blocks never seen): stopped at epoch 29, best at 23; validation loss noisier than training but falling with
it. Test: AP 0.87, centreline recall at 3 m 0.86 (physics map 0.80), precision 0.78. Per council, by upstream area
and the holdout to follow (`report.md`). During the holdout run WSL stopped and the data disk was detached; the
U-Net reads its chips through memory-mapped files, so Linux's file cache fills as on 16 Oct, and only `start` emptied
it. Now `channels`, `chips` and `unet` run the cache guard too, and `guard-setup` installs a sudoers rule (tee to
/proc/sys/vm/drop_caches only) so it works in detached runs; and `terrain_hpc.sh` attaches the data disk itself
after a WSL restart, by running the logon task through Windows interop.

**ML-3b: unet_v1 results, and measuring beyond the physics map** (18 Oct). Holdout (BW24 and Gisborne): AP 0.97,
recall 0.96, precision 0.97, threshold 0.8; but physics recall 0.96 too, and below 1 ha 0.95 against 0.96. Fold
blocks:1/5: recall 0.86 against physics 0.80 (below 1 ha 0.84 against 0.78), the gains in Waimakariri (0.62 against
0.45) and Environment Southland (0.94 against 0.87), below the physics map in Auckland (0.80 against 0.85) and
Hauraki (0.96 against 0.98). The design's test (recall well above the physics map's below 1 ha) is not met on these
measures, and the measures favour the physics map: river labels are the physics polygons and most other labels
were snapped onto beds the physics map holds, so on most positive cells it cannot miss; the drains that matter (the
lost culverts' small catchments) are a small share of the cells; and validation chose a precision-leaning
threshold (0.8, best F1). Precision below 0.75 (Environment Southland, Hauraki) is partly unrecorded private drains
off the physics map, which count against the model. So the evaluation now also gives, per council: recall of the
council centreline cells more than 3 m from the physics map (what the physics chain misses), the model's new
centreline cells off the physics map and the share of them on council channels, and recall and precision at
thresholds 0.3-0.8; `train_unet.py --evaluate` measures saved models again without training.
`scripts/predict_channels.py` (`terrain_hpc.sh predict`) predicts whole tiles (windows of the chip size,
overlapping by half and blended with a taper: the group norm makes the output depend on the window, and 512-cell or
abutting windows left seams on BW24_10000_0402; a later version could use batch norm) into
`ml_channel_prob.tif`, and with `--review` builds the review set (`review.gpkg`: model_only reaches and
council_missed pieces, `exists` y / n / unsure to fill; `docs/review_channels.md`) for test tiles of a fold.

**Learning curve and recall off the physics map** (18 Oct; fold blocks:1/5, 25 / 50 / 100 % of the training tiles,
threshold 0.8): AP 0.863 / 0.864 / 0.870 (flat: dominated by the large drains), recall 0.837 / 0.848 / 0.878, recall
below 1 ha 0.807 / 0.823 / 0.854 (physics 0.784), Waimakariri recall 0.538 / 0.582 / 0.659 (physics 0.453): still
rising where it matters, so more labelled tiles should pay, for the small drains. Re-evaluated with the new
measures, unet_v1 finds 35 % (fold 1) and 20 % (holdout) of the council centreline cells more than 3 m from the
physics map: the gap ML-3 is for, well short so far at this threshold. The first whole-tile prediction ran on one
CPU core with the GPU idle: each 128-cell window was read from the files (~48 ms a window on the clip, ~8,800 windows
a tile); now the tile and a window's margin are read once (`Mosaic.read_inputs`, ~1.6 s for 1.5 km2 on the clip,
the same probabilities) and the windows sliced in memory. Epoch times and chips/s are now in the training log.

**First review, labels v3 and unet_v2** (18 Oct). Matt reviewed 164 reaches of unet_v1 (fold 1 model, its test
tiles BB35_10000_0501 Hauraki, BW23_10000_0301 Waimakariri, CE10_10000_0301 Environment Southland), using the aerial
imagery most, with the features and hillshade. Model-only reaches (off the physics map and council lines): 57 y,
31 n, 18 unsure, so 65 % of confident answers are real drains (Southland 28 / 34, Hauraki 17 / 25, Waimakariri
12 / 29); their probabilities barely separate (y 0.89, n 0.84 median). Council-missed pieces: 31 y, 21 n, 6 unsure;
where the model's mean probability was at most 0.05, 18 n and 2 y (the n from two Waimakariri lines); between 0.05
and 0.8, 29 y and 3 n, with a median of 0.46 for the y: real drains cut by the 0.8 threshold. So: (1) labels v3
(LABEL_VERSION 3, `channel_rasters.corrections`): pieces of snapped non-river council lines whose out-of-fold
probability averages <= 0.05 and which lie on the physics map for <= 10 % of their length are ignored, not positive;
review answers override (council n -> ignored, model-only y -> positive, model-only n -> hard negative at weight 1,
unsure -> ignored); reviews are read from `<data>/labels/manual/review_*.gpkg`. (2) Out-of-fold probabilities for
every tile (`predict_channels.py --fold oof`: each tile by the model of the fold that held it out, recorded as
`held_out`, which the cleaning requires). (3) unet_v2 settings (`ml/config/unet_v2.yml`): loss weight x3 on positive
cells more than 3 m from the physics map, chips holding such cells drawn twice as often (`chip_stats.parquet`), and
the threshold chosen for recall off the physics map with centreline precision >= 0.7 (a lower bound, per the review).
(4) `train_unet.py --evaluate` on another dataset keeps the models' own metrics (`metrics_<dataset>.json`,
`report_<dataset>.md`), so v1 and v2 can be compared on the same labels. Aerial imagery as input bands is left for a
controlled experiment after v2 (dates, registration and colour differ between surveys; DSM - DEM already carries
some vegetation). Stage 1 merge (`stage1/rivers`, 9 commits) and `main` (34 commits since 14 Oct) touch no file in
common. `docs/stage2_summary.md`: what Stage 2 is, its results and status, and where each part is documented.

**Flags from the documentation review (19 Oct)**, F1-F7: a `LICENSE` file (AGPL-3.0-or-later, the text from SPDX;
`pyproject.toml` already declared it); the restricted-source guard (S2-11): restricted sources are defined only in
`sites/sources.local.yml` (gitignored; one in the tracked `sources.yml` is an error), are never chosen by `sources:
auto` nor written to the committed coverage index, may provide label layers only (a context or road layer is an
error), and land in their own `labels_restricted.gpkg`, which the chain never reads and `clip_run.py` never copies;
training will read it only when asked (`use_restricted`, not built until such a source exists); `run.py`'s docstring
lists the seven layers a run writes and the scored fields; `environment-gpu.yml` is `environment.yml` plus
`cuda-version` and CuPy (a test keeps them in step), with the PyTorch install for Blackwell, and both headers say how
to install the package and the `terrain` command; product `auto` is `dem` with either backend (roughness off by
default, close-out C3; `geofabric` on request); the tag (v0.2.0) is Matt's; the CPU/GPU difference on four wave-1
tiles waits for a free GPU (`compare_runs.py` on one tile run both ways). Also `.gitattributes` keeps shell scripts
LF whatever the checkout (the CRLF failure of 16 Oct), and the U-Net's loss is summed on the GPU (a `float()` per
batch made the GPU wait each step: ~50 % busy), with batch 128 in `unet_v2.yml`. A correction to the 15 Oct notes:
the scorer is saved as `model.pkl`, not `model.joblib`.

**unet_v2 against v1, and ML-3c** (20 Oct). Labels v3 on all 569 tiles: 281,075 positive cells cleaned (0.5 %;
Waimakariri 2.5 %, Otago, Waikato, ECan ~0.7-0.8 %), the 164 reviewed reaches applied. On the same labels, fold 1:
v1 at 0.8 recall off the physics map 0.42 (precision 0.77), at 0.7 0.53 (0.67); v2 at its threshold 0.7 0.65
(0.64), at 0.8 0.57 (0.74): 12-15 points more at the same precision; recall below 1 ha 0.91 against the physics
map's 0.81 (the design's test, met on fold 1); by council off physics Southland 0.86, ECan 0.69, Waimakariri 0.64,
HBRC 0.54, Waikato 0.38, Otago 0.24, Auckland 0.14. Holdout: 0.32 against v1's 0.25 at 0.8; below 1 ha level with
the physics map (Gisborne mostly rivers; BW24's noisy labels). Two copies of the v2 run overlapped by accident (a
second start while the first was on the holdout); the first copy's holdout result evaluated a model file the second
had overwritten, the saved models and report are the second copy's own. `unet.run` now takes a lock on the model
folder (`.run.lock`, the process id; a stale one is ignored).
ML-3c, the U-Net in the run (`run.network(..., channel_model=<run folder>, channel_threshold, channel_min_cells)`):
after the floodplain step the 23 input bands are assembled in memory as the chips have them (features; REM, upstream
area, breach and depression depth, DSM - DEM as `_write_rasters` writes them; distance to any way from the run's
roads and the bundle's context layers, `channel_predict.ways_distance`), the U-Net runs over the window in
blended chip-size windows (`predict_windows`, shared with the tile prediction), its mask (threshold, fragments under
30 cells dropped, restricted to the buffered floodplain like the physics map) joins the physics channel map by
union, and the chain goes on unchanged: the network, classes, Tests A and B, road crossings and road-end pairs see
the model's channels. Outputs: `channel_source` (physics / ml: a reach mostly on cells only the model mapped) on
`channels`, `ml_channel` on `crossings`, band `ml_channel_prob` in `hydro.tif`, a `channel_model` summary in
`network.json`. In a batch, `--param channel_model=<models>/<name>` with that folder's `oof_map.json` (written by
`predict_channels.py --fold oof`) gives each tile the model of the fold that held it out. The end-to-end check,
`scripts/compare_ml3c.py`: runs A (without) and B (with) against the labels' probes, per council and label kind:
found (a candidate within 15 m), no_channel, recall@100 by the same scorer, candidates per tile; on wave 3, which
the scorer never saw.

**F7 explained: CPU against GPU** (20 Oct; BW23_10000_0201 run on each into scratch folders, `compare_runs.py`).
features.tif: relief and top-hats identical; the Gaussian-derivative bands (laplacian, ridge, valley at s2 and s4)
and openness differ by at most 3.6e-5 (float32 sums in another order on the GPU). A few channel-mask cells at the
threshold flip, and the rest follows: channels 2,380 against 2,379 reaches (146.41 against 146.36 km, 0.03 %),
crossings 2,261 against 2,259 (two low-tier, 0.09 %), the conditioned hydrology different where a flow path reroutes
(z_conditioned up to 1.15 m on a few cells), pond counts identical. Floating-point non-determinism between devices,
not a fault; computing those bands on the CPU would roughly double the run for nothing practical. A limitation
(under 0.1 % of candidates, near the channel threshold); `done.json` records each tile's device; for exact
reproduction, rerun on the same device. F7 closed.

**ML-3c smoke test** (20 Oct; unet_v1, the first 6 tiles of wave 3, all ECan; each tile with its held-out fold's
model, 12-13 s of U-Net a tile on the GPU): 34-161 km of model-only reaches a tile, but candidates barely changed
(10,010 against 10,262 over the 6 tiles), because Tests A and B (68 % of candidates) do not depend on the channel
map, and because the U-Net draws channels through culverts (as the council lines it learned from do): on the
merged network gaps fell 24 % (1,104 -> 843) and bumps rose 20 % (2,121 -> 2,551), road crossings +63, road-end
pairs -22. Labels found and no_channel unchanged (these tiles had almost no label without a channel: 0-2 %);
recall@100 within noise (bridges 0.75 -> 0.80, implied 0.76 -> 0.73, 20-70 labels). So the gap evidence at
culverts was being lost to a weaker-looking bump. Now, with a channel model, the candidates are those of the merged
network plus those of the physics network alone (merged within 8 m, keeping every source): the model only adds
candidates and evidence. For the full check, wave 1 (Waimakariri, HBRC: where labels lack a channel) joins wave 3;
found and no_channel do not depend on the scorer, recall@100 is honest on wave 3 only.

**ML-3c end to end, and the second review** (21 Oct). unet_v2 trained on all five block folds (at their chosen
thresholds 0.6-0.7, recall off the physics map 0.51-0.67, measured precision 0.64-0.82) and predicted every tile out
of fold. ML-3c on waves 1 and 3 (303 tiles, each tile with its held-out model; `compare_ml3c.py`): labels with a
candidate within 15 m rise almost everywhere, most in Waimakariri (council culverts 0.526 -> 0.617, implied 0.597 ->
0.675, bridges 0.692 -> 0.762; no channel within 10 m for council culverts 0.211 -> 0.131), HBRC implied 0.832 ->
0.905, ECan, Waikato and Hauraki +1-4 points. Recall@100 by the unchanged scorer holds or moves a little either way
(Waimakariri council 0.375 -> 0.366, HBRC council 0.705 -> 0.665, implied -1 to -3 points in several councils,
bridges +1-3): 5-17 % more candidates per tile compete for the top 100, and the scorer was trained without channel-
model runs. The design's test is half met: more labels reachable, ranking not yet better; the scorer has to learn
on runs with the channel model. Second review (unet_v2 fold-1 model at 0.7; BA31_10000_0205 Auckland urban,
BH41_10000_0303 HBRC, BT27_10000_0404 ECan braid plain; 186 reaches): model-only reaches 6 y, 83 n, 25 unsure
(urban 1 / 33, HBRC 4 / 29, braid plain 1 / 27), against 57 y / 31 n on the rural drain tiles of the first review;
council-missed 21 y, 18 n, 33 unsure (n mostly where the probability is <= 0.05). Matt's reading: urban "drains" are
stormwater pipes and road drainage, which the DEM cannot show and for which the council network should be the
reference; the probability raster is good where drainage is clear (tight lines of high probability), and the false
cases are where it is spatially smudged, as on the Canterbury braid plains, whose flow paths are hydrologically
active but are geomorphology, not drainage. So: `channel_predict.component_quality` measures each model component's
contrast (probability on its skeleton minus 2-5 m outside it), width, mean probability and building cover
(`building_cover`, LINZ and OSM buildings within 50 m), and `run.network` can drop components by
channel_min_contrast, channel_max_width_m and channel_max_urban before they join the physics map;
`scripts/review_features.py` calibrates those rules against both reviews (AUC per measure, best single thresholds,
best combined rules).

**The first calibration of the filter** (21 Oct; `review_features.py`): only the second review's answers were read
(128 confident on 3 tiles; the first review's copy under `labels/manual` had no y / n answers, apparently the
unedited file), so 6 y against 83 n. Component contrast did not separate them (AUC 0.51; medians 0.68 y, 0.76 n),
nor width (0.44); mean probability (0.73) and building cover (0.63) did somewhat. A component of the model's
channels can be a long network mixing clear and smudged parts, so its figures blur the reach that was reviewed.
Now local measures: `channel_predict.sharpness_map` (per cell, the probability minus its mean in a square ring
5-8 m around: ~0.7-0.8 on a clear drain up to ~10 m wide, ~0.1 on a smudged flow path), taken on the reviewed reach's
own cells, and the building cover along the reach; `run.network` gains channel_min_sharpness (cell by cell, with
channel_max_urban and the fragment filter, `keep_sharp`). `review_features.py` warns when a review file has no
answers and lists the answers per review and kind.

**The filter's calibration, ML-3c filtered, labels v4 and unet_v3** (21-22 Oct). Both reviews read (268 confident
answers on 6 tiles; model-only 58 y, 106 n). The false detections differ by landscape: smudged and wide on the
braid plain (BT27: sharpness median 0.07, width 13 m), sharp but urban in Auckland (BA31: sharpness 0.71, building
cover 0.21), sharp and rural on BH41 (HBRC: road edges, fences or tracks?, nothing separates them); so overall AUCs
mislead (sharpness 0.43, building cover 0.68). Rule chosen: channel_min_sharpness 0.15, channel_max_urban 0.05 (0.02
scored a little better but would drop a drain beside a farmhouse): keeps 46 of 58 real reaches and drops 61 of 106
false ones (model-only precision 0.35 -> ~0.51), by length ~63 % of real against ~10 % of false. ML-3c with it
(waves 1 + 3, runs_ml3c_f): candidates +2-5 % a tile (unfiltered +5-17 %); found keeps about half the unfiltered
gain (Waimakariri council 0.526 -> 0.556, unfiltered 0.617; implied 0.597 -> 0.643; no channel 0.211 -> 0.160);
recall@100 back to about the physics run's (Waimakariri council 0.375 -> 0.371, HBRC council 0.705 -> 0.676, ECan
bridges 0.786 -> 0.811, Hauraki implied 0.745 -> 0.748). So the unchanged scorer gains nothing from the extra
reachable labels: it was trained on physics runs and has no feature for the channel model's evidence. Labels v4
(v2's out-of-fold predictions for the cleaning, both reviews: 350 reviewed reaches applied; cleaned 0.1-2.4 % of
positive cells, Waimakariri most) and unet_v3 on them (v2's settings): fold 1 at 0.8 recall off physics 0.53,
precision 0.71 (v2 at 0.8 on labels v3: 0.57, 0.74); holdout at 0.7 0.39, 0.92 (v2 0.37, 0.93): about the same.
The reviews' tiles are fold-1 test tiles, so only the holdout model trained on their answers. v2 stays the model
for ML-3c. Next, the scorer on channel-model runs: `dataset.channel_features` gives each candidate ml_channel (on
a reach only the model mapped), ml_prob_max and ml_sharp_max (the U-Net's highest probability and sharpness
within 5 m, from the out-of-fold raster: the same held-out model the batch used); `build_dataset.py
--channel-probs` adds them, `train_scorer.py` uses them as features, and `compare_ml3c.py --scorer-b` scores B with
the new scorer (A keeps the physics scorer), on wave 3, which neither scorer trained on.

**The scorer on channel-model runs, first attempt: built too early** (22 Oct). The commands were run in one go:
`start` (wave 2's ML-3c batch) is detached and returned at once, so the dataset was built while the batch ran and
kept 91 of 349 tiles (waves 1 and 8 Auckland tiles; 258 "no run with features"), and the scorer trained on 79 tiles
(151,666 candidates; the physics scorer had ~345 tiles). Its block folds (recall@100 0.38-0.69) are not comparable
with the physics scorer's. Even so, on wave 3 (neither scorer trained on it; physics runs with the physics scorer
against channel-model runs with it), implied crossings rose in every council (ECan 0.772 -> 0.824, Gisborne 0.732 ->
0.782, Hauraki 0.745 -> 0.813, Otago 0.664 -> 0.736, Waikato 0.636 -> 0.722) and council culverts in Waikato (0.188 ->
0.219) and Hauraki (0.088 -> 0.112), while assets fell (ECan 0.620 -> 0.547, Otago 0.687 -> 0.590, Waikato 0.527 ->
0.418) and bridges were mixed; ml_sharp_max and ml_prob_max ranked 4th and 5th in permutation importance (after
the distance to any way, upstream area and DSM - DEM). To be redone on all 349 tiles. `dataset.build` now stops
when more than 2 % of the manifest's tiles are not ready (`build_dataset.py --allow-missing` to override).

**The scorer on channel-model runs, full test** (22 Oct). Wave 2's ML-3c batch finished (569 runs in runs_ml3c_f;
`check-runs` on waves 1 + 2 there: only dem_mostly_empty, 12 mostly-sea tiles, and no_saved_rasters on all 349,
since the ML-3c batches ran with `rasters=none`, which the scorer dataset does not need). Dataset `waves12_ml3c`
rebuilt on all 349 tiles: 722,058 candidates (+3.9 % on `waves12`; Environment Southland +5.5 %, Waimakariri +5.0 %,
Auckland and HBRC +2.2 %), 135 feature columns (+ ml_channel, ml_prob_max, ml_sharp_max). Its label config hash
differs from `waves12`'s (floodgates added to `labels.yml` for wave 3), but positives plus misses per label kind agree
within 4, so the gains are labels recovered from the misses: council 739 -> 763 positives, implied 973 -> 1,010,
bridge 1,539 -> 1,556, asset 830 -> 834 (asset misses 173 both); misses 1,125 -> 1,044.

The baseline had to be retrained: `scorer_waves12` (15 Oct 07:36) was trained on an earlier build of `waves12` (345
tiles; final model on 333) half an hour before the current one (349), and before the spatial-block folds (its report,
`ml/results/scorer_waves12.md`, uses sheet folds; the block result 0.59 was a sandbox run on the 345-tile build). So
`scorer_waves12_r`: `waves12`, today's code, the same block folds as `scorer_waves12_ml3c` (folds depend only on the
tiles, councils and seed). One confound remains: the OSM refresh (17 Oct) gave 60 wave 1 + 2 bundles (Environment
Southland 53) OSM ways after the physics runs, so `waves12_ml3c`'s ctx_dist_any_way_m (the scorer's strongest
feature) is better there than `waves12`'s; Environment Southland is the least clean comparison.

Cross-validation (`scorer_waves12_r` 118 features -> `scorer_waves12_ml3c` 121; recall@100, the label sets of each
fold within 9): blocks mean 0.601 -> 0.610 (4 of 5 folds up; misses 833 -> 770, and ~49 more labels in the top 100
of the 63 newly reachable); leave-one-council-out Auckland 0.506 -> 0.507, Environment Southland 0.730 -> 0.747 (AP
0.483 -> 0.450), HBRC 0.530 -> 0.526, Waimakariri 0.308 -> 0.315; holdout 0.302 -> 0.325 (holdout AP 0.323 -> 0.372).
By label kind, pooled over the block folds: council 0.387 -> 0.417, implied 0.514 -> 0.543, bridge 0.742 -> 0.744,
asset 0.490 -> 0.486 (2 fewer of 940; down 2-5 labels in the Environment Southland, HBRC and Waimakariri council
folds, up 2 in the holdout). Permutation importance: ml_prob_max 3rd (0.037 of holdout AP) and ml_sharp_max 5th
(0.033), after ctx_dist_any_way_m and log10_upa_max5; ml_channel not in the top 15. The ablation (the ML-3c dataset
without the ml_* features) was not run: the extra candidates exist only with the U-Net, so its evidence comes at no
extra cost, and the importances show the scorer uses it.

Wave 3 (220 tiles, which neither scorer nor the U-Net folds that ran them trained on; `compare_ml3c.py`, A the
physics runs with `scorer_waves12_r`, B runs_ml3c_f with `scorer_waves12_ml3c`; `runs_ml3c_f/compare_scorer_r.csv`):
found 0.794 -> 0.809, recall@100 pooled 0.651 -> 0.686 (per tile 0.723 -> 0.754), candidates +4.3 % a tile; every
council up (ECan 0.749 -> 0.777, Gisborne 0.762 -> 0.783, Hauraki 0.594 -> 0.629, Otago 0.672 -> 0.697, Waikato
0.571 -> 0.619). By kind: implied 0.703 -> 0.753 (+129 hits but +47 found, so mostly ranking; 75 tiles up, 14 down),
council 0.105 -> 0.160 (+21; Waikato 0.121 -> 0.203), bridge 0.754 -> 0.760, asset 0.616 -> 0.610 (-3 of 541; 11
tiles up, 11 down, the largest loss BY20_10000_0405 -3 of 13; found +3). So the first attempt's asset fall came from
its 79 training tiles; what is left is noise. Two cautions: implied crossings are defined from the same labelled
channels the U-Net learned to draw (out of fold, so not leakage, but not independent evidence of structures); the
independent kinds (council, bridge, asset) together gain 24 hits of 1,856 (+1.3 points). Floodgates stay poorly
ranked either way (Hauraki council labels 46 % found, recall@100 0.072 in both): they sit at stopbanks and the scorer
learned road crossings, a scorer question rather than ML-3c's. The design's test (found rises, recall@100 rises or
holds) holds: unet_v2 + the filter + `scorer_waves12_ml3c` is the candidate ML-3c set. Before freezing it: whether
to test aerial imagery as U-Net input first (Matt), whether the final scorer should include the 12 holdout tiles,
and how the run provides the probability raster (the scorer's ml_* features read `ml_channel_prob.tif`, here the
out-of-fold one in runs/; a channel-model run keeps the probability only in `hydro.tif`, when rasters are saved).

Datasets and models so far (the chip datasets' suffixes are label versions, the U-Nets' are model versions):

| dataset | kind | from | models |
|---|---|---|---|
| `waves12` | scorer | physics runs, waves 1 + 2 | `scorer_waves12` (earlier 345-tile build), `scorer_waves12_r` |
| `waves12_ml3c` | scorer | runs_ml3c_f + unet_v2's out-of-fold probabilities | `scorer_waves12_ml3c` |
| `ml3_waves123` | chips, labels v2 | physics runs, waves 1-3 | `unet_v1` |
| `ml3_waves123_v3` | chips, labels v3 | the same | `unet_v2` (in use) |
| `ml3_waves123_v4` | chips, labels v4 | the same | `unet_v3` (fold 1 + holdout) |

`check_runs.py`: no_saved_rasters is now an issue only at the channels and chips stages (the snapping and the label
rasters read the rasters); the batch stage prints the saved-rasters counts instead, so a channel-model batch checks
clean.

**Aerial imagery, the cheap check first** (22 Oct). Before imagery is tried as U-Net input (a cycle like
ML-3c's: chips, folds, out-of-fold prediction, batch, scorer), Matt and the Stage 2 agent agreed a staged test,
stopping at the first stage that says no: (1) does imagery separate the model's real drains from its false
detections on the reviewed reaches, where sharpness and building cover cannot (BH41's sharp rural lines above
all)? (2) the U-Net with RGB bands on fold 1 + holdout (the reviews' tiles are fold 1 test tiles); (3) the full
cycle. Integration work that does not depend on the model's inputs can go on meanwhile, with the model set
declaring the bands it needs. Stage 1's code: `acquire/imagery.py` (`ImagerySource`: LINZ nz-imagery, a static
STAC of RGB / RGBNIR COGs like nz-elevation's; collections narrowed to the regions of the tile's elevation
surveys; satellite and scanned imagery and surveys coarser than 0.5 m left out; items chosen by map-sheet id
without fetching every item document; surveys ordered newest first or by capture closest to a date; `read`
mosaics on a regular grid, survey by survey, honouring the alpha mask, and reads only the COG blocks a window
needs) and `scripts/review_imagery.py`. Per reviewed reach: cross-profiles every 2 m (core +-1 m against both
banks 5-8 m out, one lateral shift per reach within +-2 m for misregistration), indices brightness, excess
green and NDVI (where a survey has NIR), standardised per tile and survey; measures core / side levels, line
(core against both banks the same way), edge (bank against bank: a road edge or field boundary is a step, not a
line), twoside and consistent (shares of points). Evaluated as `review_features.py`: AUC with bootstrap
intervals overall, per review, on the reaches the current filter keeps and per tile; filter + one imagery
threshold with the threshold chosen leaving each tile out. Default survey: closest to the LiDAR (what a U-Net
would be given); `--prefer newest` is nearer the basemap the reviews were answered on, so partly circular.

**Imagery check results; integration begins** (22-23 Oct). The cheap imagery check ran on the 268 reviewed reaches
(the reader worked against the live catalogue: per tile the survey closest to the LiDAR, 0-1.1 years apart, or the
newest, 1.6-4 years). On the reaches the filter keeps (46 real, 45 false) the best measures, the brightness line
measures (`bright_absline`, `_twoside`, `_consistent`), reach AUC 0.66-0.68 (0.64-0.66 counting only pairs within a
tile, so not a tile effect; excess green 0.47-0.55 within tiles); the newest imagery gives about the same (0.64-0.68
within tiles), so the reviews do not simply echo the basemap. At a practical threshold (keeping 90 % of the
filter's real drains) `bright_twoside` loses ~5 real drains to drop ~12 false detections (precision ~0.51 ->
0.54), short of the gate (+15 points of false for a few real); at least 10 % of real drains show no line in the
imagery at all. BH41 cannot be judged (3 real reaches kept); the one balanced tile, BW23, is at ~0.5 on every
measure. NIR was not read from the two RGBNIR surveys (13 reaches; the band labels, to fix); a third of reaches
took the full +-2 m shift, real and false alike (noise rather than misregistration). Decision (Matt): stage 1
gives a weak no; integration first, on the LiDAR-only ML-3c set; imagery stays the first follow-up experiment
(stage 2, aimed at the drainage layer's precision; Matt to look at the saved BH41 windows).

**Integration plan, Stage 2 side** (agreed order): (1) model sets and the scorer's channel features in the run
(below); (2) a production tile runner (bundle + run) for EDDIE's `ensure_network(tile_id=...)`: the model set needs
the tile's DSM and context (roads, OSM ways, buildings), which the Stage 1 DEM route does not supply; (3) S2-7
structures layer; (4) S2-6 honest and burned DEMs (model-only reaches not burned by default: a false drain would
cut the terrain); (5) S2-8 tile ownership, ids, `merge_tiles`; (6) S2-13 provenance and the generator key with the
model set; (7) the EDDIE module wiring and the WSL + Docker test.

**Model sets** (step 1). `ml/model_sets/<name>.yml` names the frozen ML parts a production run uses together;
`run.network(model_set=...)` (CLI `--model-set`) fills the options from it (paths relative to `TERRAIN_DATA_DIR`;
an option given explicitly wins) and `network.json` gains `model_set` (the file's hash; each model's folder,
weights sha256, dataset or name and code). `ml.model_set.load` checks before a run: the files exist, the U-Net's
bands are `chips.BANDS`, and a scorer with ml_* features comes with a channel model. First set `ml3c_v1`:
unet_v2's `holdout` model (trained on every tile outside the Waimakariri holdout, the same training set as
"final"), min_cells 30, the filter (sharpness 0.15, building cover 0.05), `scorer_waves12_ml3c`. A gap closed: the
in-run scorer (`ml.apply.score_run`) did not compute the channel features (ml_channel, ml_prob_max, ml_sharp_max),
so `scorer_waves12_ml3c` in a run would have scored with them missing; `dataset.channel_features` now takes the
probability in memory and the run's candidates, `apply.model_features` adds them when the scorer needs them
(the same values as the training path, tested), and a scorer that needs them without a channel model is refused.
`scripts/check_model_set.py` checks a set on real tiles against the tested reference (runs_ml3c_f, scored offline
as `compare_ml3c.py` did); `--parity` uses each tile's held-out fold, as the batch did, so the candidates should
match one for one and the scores to rounding.

**Model set parity; the plan refined with Matt; steps 2 and 3 started** (23 Oct). `check_model_set.py` on two wave
3 tiles (BY20_10000_0405, CF15_10000_0501; 2.5-4 min a tile, GPU machine). With each tile's held-out fold
(`--parity`): candidates one for one (1,107 and 3,246, all matched), scores median difference 0, rank correlation
0.997-0.998, max difference 0.23-0.26 on a few candidates. Likely cause: the scorer's training probabilities were
predicted on the physics runs' saved rasters, cropped to the tile, while the run predicts over its 200 m buffer
too, so within about one U-Net window of the edge the run's probability has context the stored one lacked (the
check now reports the top-100 overlap and where the large differences lie; `--reuse` compares without
rerunning). With the set's own U-Net (holdout model; it trained on these tiles, so a stability check): 93-94 % of
candidates matched (72 and 127 new), rank correlation 0.986-0.988, median score difference ~0.002.

Matt's points (23 Oct): (a) the tile route uses Stage 2's own acquisition (the bundle), which already covers OSM
and context; Stage 1's DEM route stays an option (Input A). (b) S2-7 is the structures layer of plan 8.1 (one row
per structure: cutline, class, recorded match, inverts, widths, barrier and crest heights, scores, burn outcome).
(c) Burning in the plan is of structures (8.2/8.3: culverts cut through embankments where the channel is wide
enough, decks removed, obstructions breached, repairs; never raising the DEM), not channels. Channel bathymetry is
open (code 5, ML-4): estimate stream beds below the LiDAR water surface, possibly with REC1 flows from Stage 1;
streams burned by default, drains not. A methods note comes before code. "Model-only reach" means a reach only the
U-Net mapped (`channel_source = ml`), not one absent from council or OSM data; these are targets and stay in;
the burning rules decide which candidate culverts are burned. (d) A connectivity clean-up comes before
conditioning: the network should be connected; a small gap should join the end nodes, and lines that nearly touch
away from their ends (one curving away) must be handled too. (e) The public `eddie_terrain` module carries the
code and the model set (the U-Net for on-demand networks), not the data; the national run's results are hosted
for on-demand use (design open: e.g. per tile the structures, network and a sparse modification raster over the
LINZ DEM, found through a STAC catalogue by tile and generator key; licences of training labels to check before
publishing weights; CPU inference time to measure). (f) A full documentation set, and the move to
`GeospatialResearch/eddie_terrain` (history to check for anything not to publish).

Revised order: 1 model sets (done), 2 the tile route + CPU timing, 3 connectivity clean-up (measured first), 4 S2-7,
5 S2-6 (structures as planned; the bathymetry methods note before code), 6 S2-8 and S2-13, 7 module contents,
hosting, Docker test, 8 documents and the move (alongside, finishing last).

**Step 2: the tile route.** `run.tile(tile_id, model_set=..., out=...)`: the tile's bundle (`tiles.ensure_bundle`:
built through `acquire.build` when missing or unusable, the batch's logic moved into the new `tiles.py`, which
the batch now uses), then `network` on it with the bundle's 200 m buffer and no rasters by default; network.json
gains `tile` (id, bundle, build errors). `scripts/run_tile.py` is its command line and prints the device, total
and U-Net times and peak memory (`--device cpu` for the CPU timing). For EDDIE (eddie/ is not the Stage 2
agent's): `ensure_network(tile_id=...)` should call `terrain_s2.run.tile(tile_id, model_set=..., out=...)` rather
than the Stage 1 DEM route, with the model set from the module's configuration.

**Step 3, measuring first.** `connectivity.measure` (and `scripts/network_fragments.py` over manifests):
components of touching reaches (0.5 m); anchored if they reach the tile edge, a river polygon, a residual pond
(a dangling end within 5 m) or the floodplain restriction's limit (a dangling end 40 m or more outside the
floodplain: the run cut the channel there), else isolated; each component's nearest other component and the
kind of near-meeting (end to end, end to line, line to line: Matt's curving-away case); the isolated length left
if gaps up to 2, 5, 10, 20 and 50 m were joined; the isolated length's U-Net-only and drain shares. Per tile
`fragments.gpkg` (components, connectors) on request, for QGIS. Nothing in the runs is changed.

**Channel network v2: the design and stage C begins** (23 Oct). The connectivity measures (569 tiles) and Matt's
look at CF15_10000_0501 showed the network is not ready for production: about 970 pieces per tile in both the
channel-model and the physics runs, the anchors too lenient (residual ponds anchored ~177 pieces a tile), large
rivers missing where a wide flat bed gives weak channel evidence, and the nearest-neighbour connectors (diagnostic
only) crossing roads, which is why blind joining is wrong. The parity check's larger score differences turned out
not to be near the tile edge (median 641-1,046 m; top-100 overlap 0.97): unexplained, small, set aside. CPU timing
(BY20_10000_0405): 604 s a tile on CPU against 142 s on GPU (U-Net 292 s against 11 s); ~10.5 GB peak either way.

Design (the Claude Docs note "Channel network v2: design note", 23 Oct; agreed with Matt): connected by
construction, main rivers always present, minor drains left out, classification in network context, crossings
where the connected network meets barriers, the LiDAR deciding position. Three stages: C, the first pass per tile
(U-Net channel and class probabilities, river extents from OSM areas refined on the DEM, the reach graph and
candidate links with their evidence); B, clean-up per tile (join gaps the terrain supports, cross barriers only
with crossing evidence, drop minor drains and fragments, keep open ends at tile edges); A, catchment mode per
sea-draining catchment (stitch tiles, walk upstream from each outlet, connect or drop what is left, classify in
context, write back per tile). Decisions (Matt, 23 Oct): prototype on the SH12 test site's catchment; a minor drain
is decided by width and depth on the LiDAR (a council class is a guide only, never implying size); wide rivers from
OSM water areas refined on the DEM, the U-Net for channels up to about 30 m; OSM waterways as a U-Net input band;
drains ending on tidal flats or estuaries are outlets; where LiDAR ends inside a catchment, a provisional outlet;
coastline and lakes from OSM; catchments from MfE's sea-draining catchments (layer 99776, CC BY 4.0, extracted from
DOC's FENZ v1.0), not REC2 (derived from coarse elevation, poor for small catchments); REC2 not used for position;
council lines secondary (labels and checks, snapped); REC1 later, for stream bathymetry, snapped to the network;
stopbanks kept where identified (lower priority), and a culvert in a stopbank flagged but never burned (usually
one-way). B and A are developed on today's C outputs while unet_v4 (rivers, a class head, the OSM band) is trained.

**Stage C, first part** (this change). OSM: the extract and Overpass now also give `water` polygons with
`water_kind` (river_area: natural=water with water=river / stream / canal / oxbow / riverbank or waterway=riverbank;
lake; tidal: tidal flats, salt marsh, mangrove, mud) and `coastline` lines; bundles gain `osm_water` and
`osm_coastline` (the extract must be converted again; `guidance.load` reads them from the extract for bundles built
before). `guidance.py`: `river_extent` (OSM river areas refined on the DEM: a local water level from the area's lower
cells carried to a 15 m band, cells within 0.5 m of it and connected to the area; a polygon 7 m off the bed lands
on it in the tests) and `snap_waterways` (OSM river, stream, canal and drain lines snapped onto the bed by the
council-line snapping, corridors 30 / 20 / 20 / 15 m; only lines landing on a bed are used; parts inside river
extents left to the river's centreline). Run options `osm_guidance` (river extents join the rivers, snapped lines
the skeleton, within the floodplain restriction; reaches gain `osm_share` and `osm_waterway`; network.json
`guidance`) and `c_outputs` (`channel_prob.tif`, the U-Net probability over the window as a uint8 COG; the
`links` layer: candidate links from each dangling end to up to two other pieces within 30 m and line-to-line near
meetings, with rise above the higher end, drop, U-Net probability, channel-mask share, road crossing, the best
crossing tier within 10 m and the anchors; network.json `c_outputs` with the connectivity measures). Model set
`c_proto` = ml3c_v1 + both. `catchments.py` and `scripts/catchment_tiles.py`: the catchment holding a site or a
point, its partition tiles plus a 500 m band as a manifest, and the catchment saved for stage A.

**Stage B and the labels for unet_v4** (23 Oct). SH12's sea-draining catchment (MfE id 1373): 43 km2, 8 tiles (6
with area inside, 2 in the 500 m band), wholly under LiDAR; its stage C batch runs as `runs_c` (model set
`c_proto`). To do (Matt): fetch the sea-draining catchments through the data service's API, as the LINZ layers are
(data.mfe.govt.nz is a Koordinates service like LINZ's), instead of a manual download; the layer's name field was
not recognised (`catchment_name` None).

Stage B (`cleanup.py`, `scripts/stage_b.py`; on stage C's stored outputs, writing `network_b.gpkg` and
`stage_b.json` beside them): (1) candidate links accepted shortest first, one per dangling end, no loops, when short
enough for their kind (end to end 20 m, end to line 15 m, line to line 10 m) and either flat enough (rise at most
0.3 m above the higher end) with channel evidence (U-Net probability 0.2, channel mask 0.3, or under 5 m), or across
a barrier (a rise or a road) with a crossing candidate of tier high or medium on them, which is then the evidence
(an embankment has no channel on it) and the link a crossing; (2) minor drains (class drain, not river, not OSM
river / stream / canal; width under 1.5 m or depth under 0.3 m, on the LiDAR) removed from the network's ends
inwards, links that become leaves with them, reaches at the tile edge kept for stage A; (3) fragments under 100 m
that drain nowhere removed (anchors: tile edge, river polygons, OSM lakes, tidal flats and coastline, the floodplain
limit; residual ponds no longer). Longer isolated pieces stay, flagged, for stage A. Every removal is in `rejected`
with its reason; `--sweep` gives the length the minor-drain rule removes at widths 1-2 m and depths 0.2-0.4 m, for
choosing the thresholds. `connectivity.measure` gained `outlets`, `ponds_anchor` and a given channels layer.

Labels v5 (`ml/config/channels_v5.yml`, `channel_rasters.osm_labels` / `class_band`; LABEL_VERSION 5, written to
`ml_channel_labels_v5.tif` beside the earlier labels so earlier chip sets stay reproducible; the chip set "labels
v4" was version 3 with both reviews): OSM river extents (refined on the DEM) positive at weight 1.0, snapped OSM
river / stream / canal / drain lines positive as footprints (half widths 3 / 1.5 / 2.5 / 1.0 m) at 0.7; they overrule
ignored and negative cells, their ring is ignored, the corridor of an OSM line the snapping could not place is
ignored; the review answers still overrule them. A third band, `class`: river 1 (river extents, council river
footprints), stream 2, drain 3 (OSM tag first, then the council class; a council class never implies size), 255
unknown or not positive. Next for unet_v4: the OSM waterway band as an input (with dropout), chips reading the v5
labels and class band, and the class head. (An old quirk seen on the way: with no positives at all,
`distance_transform_edt` measures from outside the grid's corner, so the ring step of labels v3 ignores a few
corner cells of such tiles; left as it is, since it changes no labelled tile, and guarded in the v5 step.)

**SH12 stage B, labels v5's first build, chips 3 and unet_v4** (23 Oct). Stage B on SH12's catchment (8 tiles,
`runs_c`): 1,372 km of channel -> 1,271 km; components per tile 1,182 -> 486; isolated share of length 21.5 % ->
7.8 % (541 isolated pieces left for stage A); minor drains 14.3 km removed (1 %), fragments 103.2 km (7.5 %);
10,651 candidate links, 3,849 accepted (end to line 2,702, line to line 883, end to end 264; 67 across a barrier
with a crossing candidate); the rest too long 4,954, already joined 900, barrier without a crossing 494, end used
251, weak 203. The minor-drain sweep barely moves (1.2-1.9 % of length over widths 1-2 m and depths 0.2-0.4 m), so
the defaults stay. Matt (23 Oct): the network looks good.

Labels v5, first build (569 tiles, none failed): OSM lines 32,390, of which 23,567 snapped (73 %); Matt: the class
raster of CF15_10000_0501 looks very good (rivers clear, drains too, classes sharp). But OSM added 150 million positive
cells against 46 million council ones, 122 million of them river extents, concentrated in the wide-river tiles (median
0 a tile): wide rivers' interiors would have swamped training. So river extent cells more than `osm_river_band_m`
(15 m) inside the extent's edge are now ignored (the U-Net is for channels up to ~30 m; wider rivers come from the OSM
areas at inference); the labels are to be built again (`--rerun`). The counts now hold the final shares
(`positive_final` etc., which the script prints), and the interior cells ignored.

Chips version 3 (`chips.py`, `build_chips.py --labels v5 --osm-band --class-shares river=0.2,stream=0.4,drain=0.4`):
an optional 24th band `dist_osm_waterway_m` (distance to any OSM waterway line or river area, capped at 500 m;
`ml_osm.tif` per run, `osm_raster`; `BANDS_V4`), the v5 labels with their class array per chip (`cls`), and the
positive chips split by the class of their centre so drains keep their share. `Mosaic` takes the bands and the label
file. unet_v4 (`unet.py`, `ml/config/unet_v4.yml`): a head of 1 + 3 outputs (channel; river / stream / drain), the
class cross-entropy on positive cells with a known class at `class_weight` 0.5, the OSM band set to "none within 500
m" on 30 % of training chips (`osm_dropout`), the class accuracy and each class's recall in the evaluation and the
report; `model.json` records `n_classes`, `classes`, `label_file`. Inference follows each model's own bands
(`channel_predict.model_bands`, `run_inputs(bands=...)`, the OSM band from the bundle in the run); model sets accept
`BANDS` or `BANDS_V4`; `predict_channels.py --prob-file` writes a new model's probabilities beside unet_v2's (whose
`ml_channel_prob.tif` the scorer's features and the label cleaning were made from). Class probabilities in the run
(for stages B and A) come with stage A.

**unet_v4, first results; stage A** (23-24 Oct). Labels v5 rebuilt with the wide rivers' interiors ignored:
positives per council 0.38-1.23 % of cells (council-only labels v4: 0.14-0.40 %). Chips `ml3_waves123_v5`
(version 3, 24 bands): 170,700 chips, mean positive share 3.75 % (v4: 2.15 %); positive cells river 71.0 million,
stream 17.3 million, drain 13.4 million (wide rivers' banks still dominate the cells, though not the chip
centres). unet_v4 (fold 1 + holdout, 30 epochs each, validation loss still falling a little at the end): fold 1 AP
0.935, recall 0.964, precision 0.691 at 0.4, recall off the physics map 0.918 (physics recall 0.629); holdout AP 0.960,
recall 0.983, precision 0.773 at 0.3; class accuracy 0.88 (fold 1; river 0.93, stream 0.83, drain 0.74; Southland's
drains 0.22 on few cells, Auckland's 0.43; Waimakariri weakest, 0.69) and 0.90 (holdout; Waimakariri streams 0.49).
These numbers cannot be set beside unet_v2's (fold 1: off physics 0.65 at precision 0.64, on labels v3): unet_v4 is
scored on labels v5, whose OSM banks and waterways are easy and which its OSM band points at. So
`scripts/compare_channel_models.py`: models predict the same whole test tiles (``--per-council`` per council) and are
scored on one label raster (default the council labels, no OSM) as the U-Net's evaluation scores chips, at each
model's threshold and 0.5-0.8; ``--drop-osm`` scores an OSM-band model again with the band set to "no OSM".
Class probabilities now reach the run: ``predict_windows(classes=True)`` blends the class softmax like the
probability; with a class-head model the run gives each reach ``ml_class`` and ``ml_class_p`` (the mean class
probabilities over its cells) and stage C stores ``channel_class.tif`` (a band per class).

Stage A (`catchment_mode.py`, `scripts/stage_a.py`): per catchment, (1) each tile's stage B reaches clipped to its
core (S2-8's ownership: no duplicates from the buffers), within the catchment plus 500 m; reaches whose interior
another reach's end touches split there; dangling ends on a core edge joined to another tile's within 5 m; (2) outlets:
nodes within 20 m of OSM coastline, tidal flats or lakes; dangling ends at the band's outer edge and at the edge of
LiDAR coverage inside the catchment (provisional); the lowest dangling end when nothing is on the coast; (3) shortest
upstream paths from the outlets (Dijkstra; a reach's length plus 50 per metre it would run uphill beyond 0.5 m),
each reach flowing to its end nearer an outlet, Strahler order and upstream length on the tree, uphill reaches
flagged; (4) each unreached piece gets a least-cost path (U-Net probability, cost 1 + 9 (1 - p); roads +20 unless a
high or medium crossing candidate lies within 10 m) from its lowest node (the one nearest the network among equals)
to the connected network, accepted within 60 m, rising at most 0.5 m (or through a crossing), with mean probability
0.3 or under 10 m; then oriented again; still unconnected: dropped under 500 m, else kept and flagged isolated;
(5) class_v2 (river: river polygon or flag, OSM river, the U-Net's class; stream: OSM stream, the U-Net's class, order
3+ with stream probability 0.5, or stream probability 0.5; else drain), and minor drains left as leaves removed; (6)
`<catchment>/network_a.gpkg` (channels drawn downstream, outlets, connections, attempts, dropped), `stage_a.json`,
and each tile's `network_a.gpkg`.

**Stage A on SH12, unet_v4 against unet_v2, and stage A version 2** (24-27 Oct). Stage A (version 1) on SH12: 278 km of
stage B pieces, 158 outlets (142 coast, 16 band), only 5.6 % of the length reaching an outlet in round 1 (7.5 % after
17 of 884 connections), 4,130 pieces in large components kept as isolated, 4,582 of 4,741 reaches classed river. The
river-polygon check (Matt): 239-773 river polygons a tile, 40-178 ha, holding 42-68 % of the channel length, against
almost no OSM river area (0-12 ha; the tidal harbour 171-816 ha in three tiles). Cause: since ML-3c, river polygons
come from the merged channel mask, and the U-Net's mask is wider than the channels it marks; `river_mask="physics"`
(new run option, set in `c_proto`; "merged", the default, keeps ML-3c as tested) draws them from the physics network's
mask. And B counted touching a river polygon as anchored while A needed a path of lines. Matt (27 Oct): too many
outlets; the sea-draining catchment should be the primary control, with one outlet at the coast (more only for a very
good reason); the SH12 culvert stream (1642255.6, 6075854.7), found by the physics chain and the early ML runs, is no
longer a crossing; streams flow into drains and upper-catchment streams stay disconnected, which basic terrain
processing would avoid: a coarse (5-10 m) DEM through a river-network algorithm as the first input; hard cut-offs
(rise, crossing distance) replaced by probabilities (crossings' p_structure, the stream / drain classes).

unet_v4 against unet_v2 (`compare_channel_models.py`, fold 1, 29 test tiles, council labels v4): at about the same
precision (~0.30) unet_v2 recall 0.946 (off physics 0.713) at 0.6, unet_v4 0.916 (0.576) at 0.7, unet_v4 with its OSM
band blanked 0.940 (0.678) at 0.6 (precision 0.27): unet_v4 is worse on council channels, and its OSM band hurts
(blanking it improves recall and precision). Precision is low for every model on whole tiles (unrecorded drains count
as false) and the measure cannot credit v4's rivers and OSM channels. Matt: not convinced leaving OSM out is right (OSM
gives the large rivers, which are easy and needed), but unet_v5 (labels v5, the class head, no OSM band) may be tried
after the stage A changes are checked.

Stage A version 2 (`routed_network.py`; `scripts/stage_a.py`, `--v1` for the first version): (1) a conditioned 5 m
DEM tile by tile: the 1 m DEM lowered along stage B reaches by 2 m x their evidence (physics 1, U-Net-only their mean
probability, joins 0.5) and along each crossing candidate's cutline by 5 m x its p_structure (by tier when unscored),
then each 5 m cell the lowest 1 m cell in it; OSM tidal flats and coastline are sea; depressions breached by least
cost (`hydro.breach_least_cost`, up to 200 m: an embankment no candidate opens is cut at its thinnest rather than
filled into a lake, which in the tests sent the routing anywhere across the flat). (2) One outlet: routed with every
edge an outlet, the mouth beside the sea with the largest upstream area (else the largest); routed again with that cell
alone (pyflwdir, outlets "min"); the other mouths reported. (3) The routed network over 0.5 ha, as segments between
confluences, drawn downstream. (4) How far up, as a probability: evidence along a segment (stage B reaches within
6 m by their evidence, or the U-Net probability) and a prior from upstream area (logistic in log10 area, 0.5 at 10 ha),
p_channel = 1 - (1 - e)(1 - p_area); heads removed while below 0.5, and each head left trimmed where the smoothed
p_channel first reaches 0.5 (hand-set; to be learned). (5) Segments redrawn on the 1 m channels: the least-cost path
between their ends through a 10 m corridor over the U-Net probability. (6) Stage B drains too small to route joined
by probability: p_join = p_evidence (1 - (1 - mean U-Net probability)(1 - exp(-length / 10 m))) x p_barrier (the
crossing candidate's p_structure where the path crosses a road, 0.05 without one) x exp(-rise / 0.3 m) >= 0.5. (7)
Classes from OSM areas and tags, the U-Net's class, the stage B class, a very large upstream area; then consistent
downstream (nothing below a stream is a drain). (8) Crossings where the network meets a road, each with the nearest
candidate's p_structure, or `needs_structure`. `--trace X,Y` reports what each stage has near a point. Stage B's joins
by probability too (`cleanup.judge_links`: across a barrier with a candidate, the candidate's probability; otherwise
p_evidence x p_barrier x p_rise; accepted at 0.5; the length limits only bound the search).

**Stage A version 2 on SH12; the outlet from OSM and the network on the 1 m channels** (27-28 Oct). Matt: one outlet,
but in the wrong place, which then shapes the network upstream (it was the edge cell beside the sea collecting the most
area in a first routing; at SH12 the harbour's tidal flats line a long stretch of the catchment's edge, so "beside the
sea" covered far more than the mouth); the network otherwise reasonable, with a spatial shift from the coarsening and
spurious channels in places (expected worse on flat land such as the Canterbury plains); crossings reasonable, and the
SH12 culvert is crossed. Agreed order (also in the design note): (1) the outlet where the catchment's main OSM waterway
leaves it; (2) the network redrawn on the detected 1 m channels and the bed, its offset measured; (3) the channel
probability learned from council and OSM lines; (4) a second prototype on flat land, sea-draining catchment catch_id
1589 (fid 655), low-lying beside the braided Ashley River; (5) the U-Net choice, the aerial imagery test (stage 2:
the U-Net with RGB bands) and the scorer retrained on the new network's crossings, then the integration steps.

(1) `routed_network.osm_outlet`: the OSM rivers, canals and streams in the catchment joined into connected systems;
the main one has the most rank-weighted length inside the catchment (river 3, canal 2, stream 1) times the square of
its share inside (so a river along the boundary, as the Ashley beside 1589, loses to the catchment's own waterway);
the outlet is the lowest, on the coarse DEM, of its crossings of the boundary and its ends at the sea, snapped to the
nearest edge cell within 100 m; `outlet_xy` overrides it; the routing method remains the fallback, and the summary
says which was used (`method`). (2) The segments' ends moved to the cheapest cell within 5 m, shared ends together,
and each segment redrawn between them through a 10 m corridor over `cost_window`: 1 + 9 (1 - p), p the larger of the
U-Net probability and the stage B channels' evidence (a detected channel is followed where there is one), plus 5 x
the height above the lowest cell within 11 m over 0.5 m, capped at 1 (the bed elsewhere). `offsets` in the summary:
median distance and share within 3 m of the network from the stage B channels and from the council lines (bundles'
labels `channels`), before and after the redrawing; the synthetic test's median falls from 2.5 m to under 1 m.
`catchments.by_id` and `catchment_tiles.py --id / --fid` (MfE's id field is `catch_id`, now recognised: the "1373"
printed for SH12 was the row number).

**Stage A version 3, the channel presence model, and the weekend pipeline** (29 Oct). Matt on version 2 (SH12 and
catchment 655, the right one by fid; `--id 1589` had matched the feature id because the id field was not
recognised): the outlet is right by the OSM rule; both problem crossings on SH12 are captured; but spurious streams
remain (surface flow paths on hillslopes at SH12; flow paths across the floodplain at 655, where 1,023 of 4,309 kept
segments had no stage B channel along them, kept by the area prior alone), and the main river at 655 left its course
across a field while OSM maps it. New rule (Matt): the network is additive and refining, not subtractive: OSM and
council lines are always represented (their position corrected, attributes added); detected channels missing from them
are added where the evidence supports them; routing makes no channel of its own. Paths without evidence that connect
evidence-backed network to the outlet are kept as a `flow path` class (for later post-processing). Deferred to a later
phase: LiDAR-derived catchments with a defined coastline (the tidal-zone outlet at SH12, drains likely flowing north out
of the catchment; coastal-strip "catchments" such as the Kaikoura one, whose streams reach the sea separately).

Version 3 (`routed_network.run_catchment`): (1) OSM waterways (river, stream, canal, drain, ditch) and council channel
lines in the band, cut into 400 m pieces and redrawn through a 20 m corridor over `cost_window` (towards detected
channels and the bed); (2) the coarse DEM burned 5 m along them and by evidence along stage B reaches (2 m x
evidence), crossing cutlines carved by p_structure, breached, routed from the OSM outlet; (3) evidence along each
routed segment: a mapped line, or a stage B reach whose evidence reaches the threshold (the channel presence model's
probability and calibrated threshold, else the hand-set evidence and 0.5), within 6 m; no area prior; heads pruned
where less than half a segment has evidence and trimmed to where it starts; (4) redrawn on the 1 m channels as before;
(5) each segment split into channel and flow-path pieces by its evidence (runs under 20 m merged); classes from the
mapped lines' tags (OSM river / stream; canal, drain, ditch as drain; council stream or drain), OSM river areas, the
U-Net's class, the stage B class; (6) the mapped lines the network misses (over 20 m) added; (7) stage B reaches the
network misses and whose evidence reaches the threshold added where they join by probability (the join itself a flow
path); (8) classes consistent downstream through flow paths; (9) width and depth on every piece: stage B's where a
detected reach runs along, else median cross-sections of the 1 m DEM every 20 m (depth = the lower bank's top above
the bed, width = between the half-depth points); upstream area on every piece. Summary: mapped lines' coverage (to be
~1), what was added, class lengths with flow paths, road crossings on flow paths. `catchments` id field matched ignoring
case (and any field named like a catchment id), printed. `_mosaic` opens only the files meeting a window.

Channel presence model (`ml/channel_presence.py`, `scripts/train_channel_presence.py`): per stage B reach, width,
depth, length, bendiness, straightness, corners, slope, roadside share, U-Net probability along it, physics or U-Net
only, stream probability, the U-Net's class; label: council or OSM lines along it (positive-unlabelled: it learns
P(recorded)); cross-validated by council; threshold set on the channel reviews (the lowest probability whose reviewed
precision reaches 0.7). Stage A uses `<data>/models/channel_presence/model.pkl` when it exists.

The weekend pipeline (`scripts/pipeline.py`, `terrain_hpc.sh pipeline | pipeline-status | pipeline-stop`, plan
`ml/pipelines/weekend_2026_10_31.yml`): unattended, resumable, steps with dependencies, retries, reports and a summary.
Steps: stage C on the 569 training tiles with `c_proto` and unet_v2's held-out folds (`runs_c3`), check, stage B, the
channel presence model, the scorer dataset and scorer on the new network's candidates (waves 1 + 2) and its wave 3 test
against `scorer_waves12_r`, stage A v3 on SH12 and 655 (new folders), chips `ml3_waves123_v5n` and unet_v5 (labels v5
and the class head, no OSM band), the imagery test's stage 2 (`imagery_rasters.py`: 8-bit RGB on every run's grid
from the survey closest to the LiDAR; chips `ml3_waves123_rgb` with 26 bands on labels v4; unet_rgb with unet_v3's
settings, unet_v3 its control), and every U-Net on the same fold 1 tiles and council labels.

**Windows test failures after the 29 Oct patch** (30 Oct). Five failures on Matt's Windows clone: (1-2) the channel
presence tests: scikit-learn 1.9 (Windows; 1.8 in the sandbox passed) cannot bin a column with fewer than two distinct
values ("window shape cannot be larger than input array shape"), and real reach tables have such columns (the U-Net's
class columns without a class head, an all-missing U-Net probability); `channel_presence.fit` now uses only the features
that vary (`usable`, listed in the model and the report), and the scorer's `train.fit` the same through
`VaryingColumns` (the estimator on the varying columns, predicting from the full table; models saved before load as
they were), since the weekend's scorer step would have hit it too; both checked under scikit-learn 1.8 and 1.9. (3) The
U-Net checks timed out at 600 s on Windows (CPU PyTorch) after the unet_v4 case was added: the case is smaller and
the limit 1,800 s. (4-5) The pipeline tests: plans run their steps with bash, so the run test is skipped on Windows
(the runner is for WSL), and the dry-run test no longer assumes forward slashes. pyflwdir 0.5.12's pending deprecation
(transforms composed with `*`) is silenced as rasterio's is.

**Stage A version 3 on catchment 655, first try** (30 Oct): 11,766 stage B pieces (595 km), 349 mapped pieces (125 km:
OSM 70, council 55), the outlet on Stony Creek; then stopped on weights summing to zero where widths were transferred
from stage B: a piece could pass the half-length test on reaches without a width while the ones with a width only
touched it. `widths_from_reaches`: only reaches with a width and some length along the piece count; tested, with a
whole synthetic run on reaches lacking widths.

**The first weekend run** (31 Oct - 1 Nov). After growing the data disk by ~600 GB: chips_v5n, unet_v5, imagery and
chips_rgb done; batch_c3 failed after 350 min (all that needed it skipped); unet_rgb failed after 2 min with the disk at
0 GB free. Causes: the U-Nets' unpacked chip caches (`datasets/<name>/cache`, ~135-145 GB a chip set, kept after
training; earlier trainings had left theirs) filled the disk; `run_tiles.py` exits with an error when any tile fails, so
a handful of failing tiles made the whole batch step fail, through its retries. Fixes: `run_tiles.py
--max-failed-share` (exit 0 when at most that share of all the manifest's tiles lacks a finished run; the plan uses
0.02, as the dataset build allows); `pipeline.py` steps may say `needs_gb` and fail at once ("no space") with less free;
the plan removes a chip set's cache once its U-Net is trained, and gives every heavy step its space.
The batch's failing tiles (1 Nov): 38 tiles (CG11, CF15 and others) failed in stage C with "'GeoDataFrame' object has no
attribute 'waterway'": a tile with no OSM river, stream, canal or drain lines got an empty table without columns from
`guidance.snap_waterways`, which `run._osm_guidance` read unconditionally. The empty result now keeps its columns
(waterway, snapped, bed_frac, offset_med_m) and the run guards it; tested on a tile with only a weir and one with no
waterways layer (the test fails as the batch did without the fix). 38 of 569 is 6.7 %, over the plan's 2 %: the
restarted plan reruns just them.

The weekend run completed (2 Nov) except `dataset_c3` (so the scorer and its wave 3 test were skipped): the crossings
layer of the `c_proto` runs held `ml_channel` as text ("True" / "False"), since the scorer adds recorded structures
without the value and pyogrio writes such a column as a string; `dataset.channel_features` read it as numbers.
`dataset.bool_float` reads it whatever its stored type (booleans, numbers, text, gaps), and the run now writes it as
1 / 0 / NaN; `runs_c3` needs no rerun (the test reproduces the batch's error without the fix).

**The weekend run's results** (2-3 Nov). All steps done after the fixes (`runs_c3`: all 569 tiles; 38 stale failure
records, 22 mostly-sea DEMs, 3 DSM gaps). Stage B over the 569 tiles: 119,630 -> 114,039 km; components per tile 1,035
-> 341; isolated share 35.5 % -> 16.2 %; 324,571 links accepted (24,088 across a barrier at a crossing candidate);
minor drains 3,455 km and fragments 4,206 km removed.

U-Nets on the same fold 1 tiles and council labels (29 tiles), at precision ~0.30: unet_v2 recall 0.945 (off physics
0.710); unet_v4 with its OSM band dropped 0.934 (0.652); unet_v3 0.930 (0.625); unet_v5 0.926 (0.606); unet_v4 0.917
(0.577); unet_rgb 0.908 (0.506). unet_v2 stays the channel model. The imagery test's stage 2 is negative: unet_rgb is
below its control unet_v3 (same labels and settings) at every threshold, on top of stage 1's weak result; imagery is
not pursued as U-Net input. unet_v5 (no OSM band) is below unet_v4 with the band dropped, and its class head weaker
(fold 1 stream recall 0.52 against 0.83): the OSM band helps training more than inference. Classes stay with stage A
(OSM and council tags, network context).

Channel presence model: 1,785,812 reaches, 11.1 % recorded; held out by council AUC 0.861, AP 0.504 (councils 0.82-0.91);
the U-Net class features constant (unet_v2 has no class head) and left out. Calibration failed in effect: only 19 of the
268 reviewed reaches matched a stage B reach of `runs_c3` (the reviews came from other runs, and most reviewed false
detections are gone after the ML-3c filter), giving a threshold of 0.0072, which passes nearly every detected reach;
stage A's SH12 and 655 runs used it. Now: the report gives also the out-of-fold threshold that best separates recorded
reaches (`threshold_f1_recorded`), and stage A takes `presence_threshold`.

Stage A v3: SH12: outlet on the Whirinaki River (by OSM; in the tidal zone, as the catchment layer puts it); OSM 51.9 km
mapped (no council lines), 99.7 % covered, 18.9 km added; 328 detected pieces joined (22.4 km); network 187 km (river
22, stream 137, drain 9, flow path 19); 86 road crossings, 82 with a candidate. But the SH12 culvert: its candidate is
4 m away (p_structure 0.65), the network 16 m away, its nearest network crossing 107 m away: to look at. 655: OSM 70 +
council 55 km mapped, 99.1 % covered, 42.5 km added; 578 detected pieces joined (57.7 km); network 447 km (river 27,
stream 300, drain 65, flow path 56); 439 crossings, 57 needing a structure (41 on flow paths); offsets: stage B median
0.86 m, council 3.72 m (council lines misaligned). Stream against drain at 655 (a plains catchment) looks too
stream-heavy: to look at.

Scorer on the new network (`scorer_waves12_c3`): its council and asset figures are not valid. With a crossing model,
the run adds every recorded structure without a candidate as a row of its own (`tier = recorded`, wanted in the
output), and those rows reached `ml_features.parquet`, the labels, the dataset (asset and council misses 0; positives
asset 1,062 and council 1,139 against 834 and 763 before) and the wave 3 test (asset and council found 100 %). The fair
kinds on wave 3: implied 0.703 -> 0.747 and bridge 0.754 -> 0.764 (the ML-3c set: 0.753, 0.760). `features.added_records`
now marks those rows; the labels (`label_run`), the dataset rows and `compare_ml3c.score_table` leave them out; the
plan's dataset step relabels (`--relabel always`): rerun with `--from dataset_c3`.

**Picked up again (23 Nov): fair scorer figures, the cut-off, the production set**. The 5 Nov reruns: wave 3 recall@100
with the added records left out: physics runs and `scorer_waves12_r` 0.651, the new network and `scorer_waves12_c3`
0.686 (implied 0.703 -> 0.750, bridge 0.754 -> 0.758, council 0.105 -> 0.165, asset 0.616 -> 0.621; every council up
1.5-5 points), the same as the ML-3c set: no gain from the new stage C for crossings, and no loss. Stage A on 655 at the
stricter presence threshold (0.258, `threshold_f1_recorded`): network 447 -> 193 km, streams 300 -> 75 km, detected pieces
joined 578 -> 29, first-order channels 37 -> 1.6 km, flow paths 56 -> 70 km. Matt (23 Nov): SH12's classification looks
reasonable (some spurious flow pathways remain, stricter unlikely to help); its other large highway culverts are found,
but the main culvert under the high embankment in the lower catchment is missed (the trace: candidate 4 m away,
p_structure 0.65; network 16 m; nearest network crossing 107 m, at a candidate of p 0.75). At 655 the two versions are
hard to tell apart, the channels and drainage look reasonable, the culverts checked are right, and the site is near
what can be had. Decisions: the lenient threshold (the model's own); the new review postponed; `network_v2` the
production set (unet_v2 holdout, `c_proto` stage C with `scorer_waves12_c3`, stage B defaults, stage A v3 with the
presence model): `ml/model_sets/network_v2.yml`, whose `stage_b` / `stage_a` sections `stage_b.py` and `stage_a.py` take
with `--model-set`.

Stage A carves a probable crossing candidate's cutline (p_structure at least `carve_p`, 0.5) down to the lower bed at its
ends, instead of 5 m x p_structure: a culvert passes the flow at bed level whatever the embankment's height, and a
proportional carve opens a less likely candidate under a low road more than a likely one under a high embankment. A
test of the SH12 situation (a 10 m, 40 m wide embankment with the culvert at p 0.65, a 4 m stretch 100 m along with a
candidate at p 0.75) passes with both carves, since the breaching cuts the valley's path: SH12's miss has another cause
still to find, and `scripts/clip_point.py` clips every layer and raster around a point for it. `compare_ml3c.py` counts a
label found only when a real candidate is within the probes' 15 m (the added records had made asset and council 100 %).

**SH12's main culvert: the cause** (24 Nov). The clip of every layer around it (`clip_point.py`) showed all 80 crossing
candidates as points: stage C builds candidates at their crest (`products.merge_test_candidates` keeps the crest and
the gap length, `gap_m`, not Test A's cutline), and stage A carved only candidates with a line, so on real data it had
carved no culvert at all. Across the road at the culvert: an embankment 4.5-5 m high and about 30 m wide (crest 5.9 m,
beds 0.9 and 1.3 m), kept whole in the routed 5 m DEM. `routed_network.cutlines` rebuilds a point candidate's cut
perpendicular to the nearest road (within 15 m), `gap_m / 2 + 10 m` either side (at most 50 m; 15 + 10 m when the gap is
unknown); candidates with a line keep it; recorded structures count as certain (`tier_p` recorded 1.0). Stage A on the
SH12 clip as a catchment of its own (real DEM, candidates, stage B channels, roads, OSM): as run on 24 Nov the network
crossed 132 m away, at the river bridge; with the cuts rebuilt, through the culvert, 0.9 m from it (p_structure 0.65).

**Stage A v4: the catchment from the LiDAR; the reconciliation; the structures layer** (3 Dec). Matt (3 Dec): at SH12 a
side channel drains into the main channel downstream (north) of the sea-draining catchment's boundary, so clipping to
it made stage A find another path; MfE's boundaries come from LINZ's 1:50,000 MHWS line and are generalised alike.
Agreed: process a buffered area; extend the outlet downstream below spring high water (the LiDAR is flown within three
hours of low tide), along the main channel only; redefine the catchment from the LiDAR on the coarse DEM, with guards;
join neighbouring catchments by two passes (pass 1 independent, pass 2 one reconciliation, the same whatever the
order), not a first-come register. Second site: catch_id 4383, draining to a shared estuary, with a small MfE
"catchment" (8680) wholly on the estuary at its outlet, an artefact: reconciliation by outlets merges it into 4383.

`catchment_refine.refine` (stage A v4, default on; `refine_catchment: false` for v3): over the catchment plus 1 km, on
the conditioned 5 m DEM, breached; the exit where the main OSM waterway leaves MfE's polygon (else the routing's mouth);
the reference level the median height of MfE's boundary within 100 m of the exit (about MHWS); down the routed flow
until the ground within 25 m is 2 m below it (or 1 km, or the DEM's edge); the processing area MfE's polygon + 150 m
plus the path + 100 m; the catchment the cells draining to the path's end; guards: MfE's polygon kept under 0.5 km2,
or when the area changes by more than 30 % or the overlap (IoU) is under 0.7. A LiDAR catchment keeps its flats (not
masked as sea). Summary `catchment_area` (source, areas, IoU, gained and lost, levels, extension); layers `catchment`
and `outlet_path`. A synthetic SH12-like test (a side channel turning across MfE's line to join the main channel):
with MfE's polygon, the side channel ends 185 m from its junction and 0.67 km of flow paths carry it elsewhere; from
the LiDAR, it reaches its junction, no flow paths. `network_v2` stage A: `overlap_m` 1000.

`scripts/reconcile_catchments.py` (pass 2): merge where a catchment's outlet lies in another's pass 1 catchment (the
group takes the identity of the largest, `merged_ids` the others); contested ground to the MfE owner, else the larger;
unclaimed ground stays with its MfE owner; `--write-back` puts `catchment_final` and `outlet_final` in each kept
folder's `catchment.gpkg`, which stage A then uses as is (merged members get `MERGED.json`).

S2-7, the structures layer (`structures_layer.py`, stage A's `structures` layer): one row per road crossing of the
network, with the design's fields (§6.2): cutline upstream -> downstream (the candidate's, else rebuilt across the
road), class (culvert, bridge, recorded, unknown = needs a structure), confidence (p_structure, a ranking), inverts
(lowest DEM within 5 m of each end, dn <= up), crest, barrier height and length, channel width and class, upstream
area, opening estimate and on-stopbank null for now, evidence JSON, source version, id from the location.

Windows (3 Dec): every stage A run failed in the refinement: pyflwdir 0.5.12's `path` passes the grid's transform to
compiled code, which numba cannot type (0.6.0, in the sandbox, accepts it). `catchment_refine.trace_down` follows the
downstream-cell array instead; checked under 0.5.12 and 0.6.0, and the SH12-like comparison is unchanged.

Catchments 4383 and 8680 (3 Dec): stage A kept MfE's polygons ("too different from MfE's polygon") and the outlets did
not move, so the reconciliation had nothing to merge. Cause: pyflwdir makes every cell beside missing DEM an outlet, and
real LiDAR has holes (water without ground returns): one hole in a river captures all the drainage above it, leaving a
sliver for the new outlet. `catchment_refine.fill_holes` fills missing cells enclosed by data from their nearest valid
cell before the refinement's routing (missing data open to the window's edge stays missing); a test with a hole in the
river fails as 4383 did without it. The guard's reason now gives the areas and IoU; the summary `holes_filled`;
`network_a.gpkg` layer `catchment_lidar` holds the LiDAR catchment whether used or not; `stage_a.py` prints
`catchment_area` and `structures`.

4383 and 8680 again (3 Dec), with the holes filled (none were): the path ran the full 1 km (`extend_stop: distance`):
the estuary's water surface never lay 2 m below the reference level, and on flat water the routed path only wanders.
The catchment, delineated to the path's last cell on a routing masked to a narrow corridor, then came to 0.01 km2 (4383,
IoU 0) and 0.44 km2 (8680): on the flats the water left the corridor sideways first. Fixes: the path stops at open water
(cells flat within `flat_m`, 0.02 m, over 3 x 3 cells on the LiDAR's surface before breaching, below the reference
level, or beside them), before wandering across or along it; the catchment is every cell whose flow on the same
routing reaches any cell of the path, within MfE + 150 m and the path's corridor, keeping the parts joined to the path.
A test of a flat estuary above the target level fails as 4383 did without the fixes; with them the path runs 146 m to
the water's edge, IoU 0.93.

4383 from the LiDAR (3 Dec): catchment 278.67 -> 276.35 km2 (IoU 0.964), outlet moved 998 m down the Waipapa River
(stopped by distance), 8680 merged into it by the reconciliation; Matt: the catchment is delineated quite well and the
network reasonable, but the 100 m corridor round the outlet path left a 200 m strip down the channel and cut out ground
to the north and south that clearly drains through the new outlet; the catchment should be delineated from the new
outlet with nothing excluded away from the river. Now: the window is MfE + `window_m` (1.5 km, at least the extension
+ 200 m) and the catchment every cell of it whose flow on the same routing reaches the new outlet; `window_edge_km`
reports catchment edge on the window's edge. Without the corridor, a path run on down a shared estuary channel would
take in other rivers, so it stops where another channel joins adding more than 20 % (`join_jump`) and at least 0.5 km2
(`join_min_km2`) of ground lying mostly outside MfE's polygon (a channel from inside the polygon that joins outside it,
as SH12's side channel, is the catchment's own and does not stop it). The reconciliation no longer gives unclaimed MfE
ground back to its owner by default (it had added 629 ha back to 4383, undoing its LiDAR boundary): it is reported and
left for the neighbour it drains to; `--unclaimed mfe` gives it back, for when every neighbour has been processed.
Tests: ground beside the extension (fails on the corridor code), the confluence rule, unclaimed ground.

4383 + 8680 with stage A v4 (4 Dec; runs `catchments/c4383d`, `c8680d`, `reconciled_4383d.gpkg`; the folders
without a suffix are an earlier attempt): catchment from the LiDAR 278.67 -> 282.38 km2 (change 1.3 %, IoU 0.970
with MfE); exit where the Waipapa River leaves MfE's polygon, reference level 0.29 m, outlet moved 262 m down the
river and stopped at open water (a flat surface below the reference level); gained 6.13 km2 that drains through the
outlet, lost 2.42 km2 (241.96 ha unclaimed, left for its neighbour). 8680 (an MfE polygon almost wholly on the
estuary) merged into 4383 by the reconciliation; its own LiDAR attempt was rejected by the guard (IoU 0.53), as
expected. The final stage A rerun on the reconciled catchment (`outlet_method: reconciled`) matched pass 1 exactly.
21 tiles; network 1,620.8 km (1,547.1 km inside the catchment): river 88.7, stream 1,314.4, drain 77.7, flow path
140.0 km; mapped (OSM) 319.2 km in 841 pieces, 99.5 % covered, 78.4 km added; detected reaches 2,899 joined of 4,394
tried (189.7 km added; 1,116 improbable, 216 no network near, 163 too far); 1,328.7 km pruned. Crossings 386 (361
with a candidate, 25 needing a structure, 9 of them on flow paths); structures 373 (culvert 278, bridge 71, unknown
24). Matt (3 Dec): "Success. It looks good." Remaining visible issue: channel lines are blocky (paths through 1 m
cells), the next item (smoothing at output).

Tests isolated from the machine's data folder (8 Dec, first Claude Code session on the GPU workstation): the baseline
there had 6 failures (248 passed, 20 skipped), all stage A tests on synthetic scenes (`test_routed_network.py`,
`test_catchment_mode.py`), while the same commit passed on C002IT. Cause: stage A takes its evidence from
`<data>/models/channel_presence/model.pkl` when it exists (`presence_evidence`); on the workstation it does, so the
trained model scored the synthetic reaches (evidence sum 45.05 against 50.00 without it, on
`test_stage_a_v4_catchment_from_the_lidar`), the conditioned DEM differed, and the LiDAR catchment came to 1.17 km2
instead of 1.80 (IoU 0.63: MfE's polygon kept). The code was right; the tests depended on the machine.
`tests/conftest.py` now gives every test an empty temporary `TERRAIN_DATA_DIR` (tests that need one set their own).
The environments also differ (workstation numpy 2.5.4, numba 0.68.0, shapely 2.2.0, scipy 1.17.1; C002IT numpy
2.5.3, numba 0.67.0, shapely 2.1.2, scipy 1.18.1; both GDAL 3.13.3, GEOS 3.14.1): not the cause here.

**The channel product (8 Dec; design §6.3, handover next step 1; branch `stage2/channel-product`).** Matt (3 Dec): the
channel lines are blocky (least-cost paths through 1 m cells). New module `channel_product.py`, stage A step 9:

- *Smoothing at output* (`smooth_lines`): each line resampled every metre and smoothed by a moving average (7 m, two
  passes) between fixed points that never move: its ends and every point where another line's end touches it within
  0.5 m (joins, tributaries meeting it part-way), so shared nodes stay shared. A smoothed point moves up to 0.5 m
  freely and up to 1 m only where the 1 m DEM is no more than 0.25 m above the raw line's bed there; otherwise it is
  pulled back towards the raw point (half, a quarter, none). Douglas-Peucker 0.1 m per piece. Applied to `channels`
  and `mapped`; the raw lines are kept as `channels_raw` and `mapped_raw` (`reach_id`). Widths, crossings and
  structures use the smoothed lines.
- *Attributes from cross-sections every 5 m* (`attributes`): `bed_elevation` (median section minimum within 2 m of
  the line) with `bed_start` / `bed_end` from a straight-line fit; `bank_height_m` (median of the lower bank top above
  the section's bed; a bank top is where the profile, having risen 0.05 m, stops rising by 0.05 m over 3 m; a valley
  side still rising at the section's end is no bank) and `bank_elevation` = bed + bank height; `hydroflattened` (at
  least 3 valid sections, half of them with the surface within 0.02 m of the bed over at least 20 m); then the width
  is the flat surface's where wider (`flat_widths`); `bed_estimate_method`; `confidence` (provisional: share of valid
  sections x agreement of the section minima with their fit, relative to the bank height; at most 0.25 when
  hydro-flattened). Sections are 15 m either side, or 0.75 x the width + 10 m, widened once (x 3, up to 150 m) where
  the profile is flat to its ends or finds no bank. `xs_layer: true` writes them (`cross_sections`).

Checked on SH12 (`catchments/sh12_cp`, `runs_c`), Ashley 655 (`ashley_655_cp`, `runs_c2`) and 4383 (`c4383_cp`,
`runs_v2`, the reconciled catchment), against current `main` on the same inputs (`sh12_base`, `ashley_655_base`;
4383 against `c4383d`): the raw network is identical (197.8, 479.4 and 1,620.8 km); smoothing shortens it 3.2-3.4 %
(the steps of the 1 m paths); connections (line ends within 0.5 m of another line) kept: 6,013 -> 6,015, 10,704 ->
10,709, 47,572 -> 47,614; distance from the raw line per reach (Hausdorff) median 0.78-0.85 m, 95th percentile
1.13-1.14 m, maximum 1.32 m (the 1 m cap is against the line resampled every metre: the raw corners lie a little
further); 2.4-4.8 % of points pulled back to stay in the bed; vertices +21 to +47 %. Crossings 66 -> 64 (SH12), 442
-> 436 (Ashley), 386 -> 374 (4383), structures 56 -> 54, 398 -> 393, 373 -> 361: at 4383 every lost crossing had
another within 15 m (a blocky line crossing a road twice); at SH12 and Ashley three pairs were channels running along
a road (0-7 degrees, within 0-2 m of its centreline for 30 m and more) whose steps crossed it; none was a real
crossing, recorded structures unchanged (4 at Ashley), needs_structure unchanged. The SH12 main culvert is found as
before (network 0.2 m, crossing 0.9 m, p_structure 0.65). Bed found on 100 % of the length, bank on 98-100 %; bank
height median: SH12 river 3.2, stream 2.4, drain 0.5 m; Ashley stream 0.8, drain 0.4, river 0.2 m (low: to check);
4383 stream 2.6, river 1.7 m. Hydro-flattened: 11.0 km at 4383 (87 reaches, 9.65 km of river on the Waipapa estuary,
flat widths 20-91 m, median 47 m), none at SH12 or Ashley. Run time: SH12 1.5 min, Ashley 2.9, 4383 23.4 (as before
the change); peak memory 1.6 GB.

Fixed on the way (first run): bank medians and bed medians over different sections put the bank below the bed on 157
(SH12) and 123 (Ashley) sloping reaches, hence `bank_height_m`; single sections on flat ground called 12 (SH12) and
31 (Ashley) reaches of 1-3 m hydro-flattened, hence 3 sections at least; the existing width rules gave 0 m on the
hydro-flattened estuary (stage B and cross-sections both read a flat profile as no channel), hence `flat_widths`.
Tests (`test_channel_product.py`, 10): a blocky path along a V channel (nearer the channel, ends and a mid-line
junction kept, length within 3 % of the true channel's); a right-angle bend in a 1 m channel (the corner is cut onto
the bank without the bed check); a trapezoidal channel; a 40 m hydro-flattened river (width known or not); banks on
part of a steep reach; a valley side; a short reach on flat ground; `flat_widths`; the DEM sampler; stage A writing
the new layers. For Matt's review in QGIS before merging.

**Matt's review of the channel product; the chain written out; production-set reruns** (9 Dec). Matt (QGIS, SH12,
4383, Ashley 655):
- the smoothing is good, but the lines still miss the centreline;
- short two-node fragments joined at one end only;
- the same channel twice, a short way apart;
- 4383's routed DEM and catchment cut off on the north side of the channel at the lower end;
- widths reasonable upstream, but about 3x too narrow at the outlet and estuary, and about 10x at Ashley's lower
  reach (6 m at fid 3932);
- some streams should be rivers and some drains or flow paths;
- a 0.2 m bank height on Ashley's river reaches is unlikely;
- the crossings and culverts look in good shape (the original aim: a better DEM for hydraulic modelling, with the
  missed culverts corrected).

Matt: without a clean network with reasonable attributes, what is generated may need rethinking. Before further
decisions he asked for the processing chain written out: `docs/channel_network_v2_chain.md` (flow diagrams, each
step's logic and settings, where each attribute comes from, what is learned and what hand-set, and the review's
problems traced to the steps, with figures).

The causes, as measured with `~/terrain/diag_net.py`:
- **Fragments:** 95 % of the short two-vertex pieces with a free end are stage B reaches added whole by stage A's
  detected-channel step (median 2 m).
- **Duplicates:** stage A adds mapped lines and detected reaches by a 6 m distance test, and nothing says "same
  channel". Detected + routed pairs are the largest share at 4383 (100 pairs, 3.7 km); OSM + OSM and council + OSM
  pairs also occur.
- **Widths:** cannot exceed what the channel mask sees (top-hats at 11 and 21 m, the U-Net), or 30 m in stage A's
  cross-sections; river widths reach at most 22 m on all three sites. No check against catchment size; Chang et al.
  2024 (WRR, doi:10.1029/2023WR036733), on width from catchment predictors, was added by Matt as a lead.
- **River class:** only from OSM. **Stream or drain:** almost entirely stage C's hand-set prior (C11) through the
  stage B vote, which favours stream (SH12 91.1 km stream / 1.8 km drain from that vote; Ashley 203.4 / 38.4). The
  default `stream` covers under 1 km per site (corrected after first blaming the default).
- **Presence model:** at 0.0072 it lets almost everything through.
- **4383:** likely the single-outlet catchment, which leaves out flats draining straight to open water. To be
  confirmed on `catchment_lidar` and the reconciliation's `unclaimed` layer.
- **Not produced yet:** the conditioned and burned 1 m DEMs (design §6.1).

Matt asked why SH12 and Ashley were on older stage C runs:
- `network_v2` (23 Nov) is `c_proto`'s stage C with the retrained scorer, so `runs_c2` (28 and 30 Oct) was not rerun.
- The 8 Dec SH12 runs (`sh12_base`, `sh12_cp`) read `runs_c` (23 Oct, before `river_mask: physics`) by mistake; the
  reviewed SH12 runs since 28 Oct read `runs_c2`.
- Both sites were rerun with `network_v2` through C, B and A into `runs_v2` (15 tiles, 12 min) and
  `catchments/sh12_v2cp`, `ashley_655_v2cp`:
  - SH12: 196.5 km; 84 crossings, 67 structures; the main culvert crossed 0.9 m from it (p 0.67). `sh12_v4`: 198.4
    km, 86, 69.
  - Ashley 655: 463.2 km and the same 436 crossings as on 8 Dec.
  - The problems are the same: SH12 576 fragments and 35 duplicate pairs; Ashley 548 and 74.

Decisions (Matt):
- no clean-up of `terrain_data` until the method is finalised;
- in production, finished catchments will move in the background to a network drive with ~10 TB spare.

### Direction after the review; the honest and burned 1 m DEMs (9 Dec)

**Direction (Matt, 9 Dec).** Agreed to pursue, in this order:
1. the conditioned DEMs, inspected, then tested hydraulically;
2. each channel represented once (a matching step instead of the 6 m additive rule) plus a fragment rule;
3. classes;
4. widths;
5. centrelines.

Proposals discussed:
- **Widths:** a model on REC1 predictors (MAF, area, the REC classes for regional variation) alongside a power law,
  as a prior and check on a measured width; trained on measured widths (Chang et al. trained on HYDRoSWOT
  gauging measurements), not REC widths if those are modelled. Imagery for open water and gravel beds.
- **Centrelines:** imagery water masks for open-water rivers; the 1 m LiDAR (middle or lowest line of the channel
  mask) for the rest.
- **Classes:** default `flow path` (undefined), with positive evidence above a threshold for drain, stream and river.

Correction to the chain doc (§8.6): the stream default covers under 1 km per site. The stage B vote (C11's
hand-set prior) decides almost every stream/drain class, and favours stream.

**Hydraulic test** (Matt: FloodA5 with constant rainfall first; LISFLOOD-FP later through the researcher who runs it):
- a comparison of DEM variants under the same forcing: raw, honest, burned;
- FloodA5 `standard` takes the cell mean of the DEM, so a 1 m burn is diluted about 5x at 5 m; `sgs` builds face
  conveyance from the fine DEM, and a 1 m `standard` run over the lower catchment (GPU, Float32) is the reference;
- no culvert capacity either way: a burn is an open channel;
- Julia is not yet installed on the workstation.

**`dem_conditioning`** (new; `scripts/dem_conditioning.py --catchment <c>`). Integration plan §8.2-8.4. It writes
`<catchment>/dem/`:
- `dem_raw` (the mosaic of the tile cores, clipped to the catchment + 200 m), `dem_honest`, `dem_burned` (the §8.3
  defaults) and `dem_burned_narrow` (narrow culverts burned at 1 m: §8.3's open question);
- `modification_<variant>` (uint8 codes);
- `conditioning.gpkg`: structures with their burn outcome per variant, a D8 routing check per DEM (`yes` /
  `reversed` / `no`) and `end_offset_m`; repairs;
- `conditioning.json`.

Codes:
- 1: bridge deck, where the cutline's profile stands 0.5 m above the line between its ends, over that span;
- 2: culvert, a bed linear between the inverts over the burn width;
- 4: stage A's joins, at most 1 m deep (`repair_max_cut_m`, a new safeguard);
- 3 (channel obstructions): not available yet.

Never raises the DEM (checked: 0 cells raised).

Stage A fixes found on the way (structures layer):
- **Cutline along the network.** The network's line through the crossing, through the detected culvert, gap/2 +
  10 m either side. It was rebuilt perpendicular to the road from the candidate point: at 45 of SH12's 67
  structures the ends lay 10-25 m off any channel on oblique crossings, and flow could not pass even when burned.
  The 5 m carve is unchanged.
- **Direction from the routed network**, the inverts only otherwise. The SH12 culvert's cutline was reversed: on
  flat ground near the sea the inverts differ by 7 cm.
- **Channel width from the channel lines at the cutline's ends** (the smaller, §8.3). The piece over a road is a
  flow path of width 0, which made the SH12 culvert `structure_only`.
- The model set is now recorded in `source_version`.

**SH12** (`sh12_v2cp`, stage A rerun: network unchanged at 196.5 km, 67 structures; conditioning 2 min, 3 GB; each
DEM 154 MB):

| | raw | honest | burned | burned_narrow |
|---|---|---|---|---|
| flow passes (`yes`) of 64 | 23 | 22 | 43 | 50 |
| blocked (`no`) | 39 | 40 | 18 | 11 |
| reversed | 2 | 2 | 3 | 3 |

- Burn outcomes: open channel 33 (burn depth median 2.1 m, max 10 m), structure only 9 (narrow: 9), bridge or
  unknown 23, below tier 1, no change 1.
- The known SH12 culvert passes §8.4 test 2: burned 7.1 m wide as an open channel; blocked on the raw and honest
  DEMs, passes on both burned DEMs.
- Decks removed at 10 of 19 bridges, by up to 3 m: to check in QGIS (real decks, or parallel lines ending in pools).
- Repairs: 173 made (3,963 cells), 158 too deep (> 1 m), 19 crossing a structure.
- Two crossings on near-flat ground (barrier 0.3 m) pass on the raw DEM but not after the burn. The check routes
  D8 on filled flats almost arbitrarily there, so a result near its distance limit is marginal.
- Tests: 7 new (synthetic scene: blocked until burned, never raised, corridor only, reversed cutline, deck present
  or not, end to end); the structures test extended; full suite on the workstation 271 passed, 20 skipped.

**Matt's review (9 Dec).** Bridges: decks removed as expected, including those the LINZ processing missed (the
original reason for this work). Burn width: the 4 m open-channel threshold is a reasonable guess, though many
culverts under roads are probably no wider than about 3 m. He asked why channel 2282 (a detected drain) is burned and
2250 (also a detected drain) is not, doubting either should be, or that 2282's width is right:

- 2282 crosses a metalled road (LINZ); a culvert is detected there (`road_end_pair`, tier high) with the cutline
  along 2282. 2282's own width is 0 (its cross-sections are mostly across the road), so the end-width rule takes the
  stream upstream (2280, stage B 4.55 m) and the river downstream (13.3 m): 4.55 m, above 4 m, so an open channel.
- 2250 crosses no mapped road, so there is no crossing or structure; only its first 2 m lie in the SH12 culvert's
  corridor. Its 0.7 m rise is an unmapped barrier: a channel obstruction (code 3, not built yet).
- Change: culverts whose channel (`channel_class`) is a drain are no longer burned (`burn_drains`, off; outcome
  `drain`), the rule "drains are not burned". The class is the stage B vote, which leans to stream, so some drains
  still burn as streams; the learned classes (step 3) and widths (step 4) address that.
- Rerun (d8d317e): burned as open channel 23 (was 33), `drain` 13; flow passes (`yes`) at 38 of 64 on the burned DEM
  (was 43), 42 on burned_narrow (was 50); raw 23, honest 22 unchanged.

### The hydraulic test of the SH12 DEMs (9 Dec)

**Why.** The routing check (§8.4 test 2) says whether D8 flow passes a structure; a hydraulic model says what that
changes for flooding: where water stands behind road embankments on the raw DEM and how much a burn lowers it. Matt
(9 Dec): run FloodA5 automatically under constant rainfall with the standard flow model (and hand LISFLOOD-FP runs to
the researcher later); about 5 m for the catchment, 1 m on the GPU in Float32 for a smaller area at the lower end.

**Set-up** (`scripts/flood_test.py`; FloodA5 0.10.1, Julia 1.12.6 as pinned by its Manifest, in WSL
`~/floodmodel/FloodA5`, headless with `FLOODA5_NO_VIS=1`; PyCall rebuilt on Julia's own Conda Python, as on Linux
it otherwise takes the system Python, without pya5):

- DEMs: exact 5 x 5 block means of `dem_raw`, `dem_honest`, `dem_burned` (NaN where a block has any NODATA); a
  raster-aligned Cartesian mesh per DEM; NODATA cells dropped (`cases/scripts/drop_nodata_cells.jl`), so the edge of
  the data (catchment + 200 m) is an open boundary (normal depth) and the outlet drains; NaN cells would be walls.
- 20 mm/h for 6 h on every cell, Manning's n 0.04 everywhere, no infiltration; standard flow, GPU, Float32.
- 1 m: the box x 1640500-1643300, y 6072900-6077000 (the SH12 corridor, most of the structures, the outlet;
  10.1 M cells), with the flow entering across its edges taken from the 5 m run of the same DEM (`inflows`: depth x
  inward velocity x 5 m per edge cell, every 600 s; groups over 0.05 m3/s, spread over their main cells; the main
  river enters from the south at 157 m3/s at 6 h), `--source-order post`.
- Analysis environment: a separate micromamba env `flood` (h5py, geopandas, rasterio): adding h5py to `terrain-s2`
  would have rebuilt its GDAL HDF5/netCDF plugins.

**5 m results** (2.1 M cells; 8 min a run on the GPU, 56x real time; mass error 1e-10 %):

| | raw | honest | burned |
|---|---|---|---|
| volume out of the domain by 6 h (of 6.29 Mm3) | 3.62 Mm3 | 3.62 Mm3 | 3.71 Mm3 |
| area deeper than 0.1 / 0.3 / 1 m (km2) | 2.72 / 2.01 / 0.81 | same | 2.66 / 1.96 / 0.78 |

- Maximum water level at the upstream end of each structure (lowest wet cell within 15 m), burned minus raw: of the
  23 open-channel burns, 15 lower it by more than 0.1 m (median -0.23 m; up to -2.2 m at 38ab3af2, -1.9 m at
  28f8d5c8, -1.4 m at 62404f49, -1.2 m at 5aad19e3), 2 raise it (+0.45 m, +0.36 m: water now arriving through
  another burn). The head across the road falls, e.g. 3.6 to 0.7 m, 2.1 to 0.0 m, 1.5 to 0.0 m; downstream levels
  rise by up to 0.9 m where the water now passes.
- Unburned structures (drain, structure_only, below tier, bridges): 8 of 43 change by more than 0.1 m. Three
  hillside bridges (056231ae, 8659cb91, 0ef33af0: -0.9, -0.6, -0.8 m) change the same on the honest DEM: their
  decks are removed, so the water runs lower under them. Four on the lower flat fall by 0.16-0.21 m with the flat's
  general level, lowered by the burns; one (f80faec0, a drain beside the burned 30ee0be6) rises 0.36 m.
- Honest against raw: 71 cells differ by more than 0.1 m, all lower (deck removal; the repairs hardly show at 5 m).
- On the whole catchment, the burns release about 90,000 m3 (2.5 % of the outflow by 6 h) that the raw DEM holds
  behind road embankments. A 4-7 m burn is about one 5 m cell, blurred by the block mean: the 1 m runs are the
  check of what the burns do locally.

**1 m results** (the box; 10.1 M cells, 208,674 steps at about 0.1 s, 56-60 min of simulation a run on the GPU,
about 1 h 10 min with loading; mass error 10 m3 in 4.87 Mm3). Each 1 m run takes its inflows from the 5 m run of the
same DEM; the water added (rain + inflows) agrees between the three runs to 0.02 %.

| | raw | honest | burned |
|---|---|---|---|
| volume out of the box by 6 h (of 4.87 Mm3 added) | 3.55 Mm3 | 3.55 Mm3 | 3.83 Mm3 |
| volume in the box at 6 h | 1.317 Mm3 | 1.318 Mm3 | 1.042 Mm3 |
| area deeper than 0.1 / 0.3 / 1 m (km2) | 1.57 / 1.10 / 0.42 | same | 1.43 / 0.97 / 0.28 |

- At 1 m the burns act much more strongly than at 5 m: about 275,000 m3 that stands behind road embankments on the
  raw DEM drains out (5.7 % of the water added; 90,000 m3 over the whole catchment at 5 m). The peak water level
  falls by more than 0.1 m over 0.49 km2 and rises by more than 0.1 m over 0.035 km2 (downstream of burns, mostly
  below acb07891).
- Upstream level at the 23 open-channel burns (22 with levels; 556208c6 lies south of the box): 17 fall by more
  than 0.1 m (median -0.51 m; 62404f49 -3.4 m, 38ab3af2 -3.1 m, f0fc19ea -2.4 m, 28f8d5c8 -2.0 m, 746e33b9 -1.5 m,
  5aad19e3 -1.4 m), 1 rises (30ee0be6 +0.76 m, downstream of the burn at 7274a7da). The head across the road falls,
  e.g. 3.8 to 0.4 m, 4.3 to 0.6 m, 3.4 to 0.8 m, 2.9 to 0.1 m; at 28f8d5c8 (4.5 to 2.4 m) and ad851836 (5.1 to 4.9 m)
  much of it remains. f0fc19ea changes little at 5 m (-0.08 m) and by -2.4 m at 1 m: the 5 m block mean misses it.
- Unburned structures: 9 change by more than 0.1 m, all with the burns (honest: none). f80faec0 (drain, +0.75 m) is
  3 m from 30ee0be6: the same crossing recorded twice, once on an open channel (burned) and once on a drain (not);
  a case for step 2 (each channel once). The rest fall by 0.14-0.40 m with the level of the flat.
- Honest against raw: 1,819 cells (0.002 km2) differ by more than 0.1 m; no structure's level changes. The hillside
  bridges whose decks matter at 5 m lie south of the box.

**Matt's review (10 Dec).** The results are good and the burned DEM makes exactly the changes expected; no rerun with
a 3 m burn width. To keep in mind: the structures and channels vector layers will matter when the elevation data are
post-processed into a model grid, so that a burn is handled appropriately at the model's resolution (a burn narrower
than a cell is diluted by a cell mean, as f0fc19ea shows at 5 m). The products must therefore carry the burn's
geometry and attributes (structure, cutline, width, inverts), not only the burned raster.

`stage2/dem-conditioning` (with `stage2/channel-product`) merged into `main` (010e2ef, 10 Dec, Matt's go-ahead; 269
passed, 22 skipped on Windows); the workstation mirror updated.

### Step 2: each channel represented once (10 Dec)

**Decisions (Matt, 10 Dec).**
- **One line per channel.** Where two lines are the same channel (mapped + mapped, mapped + detected, detected +
  routed), only one is kept: a change to the additive rule (29 Oct). The rule stays additive in what is represented
  (no mapped channel is lost; the other sources become attributes of the line kept), not in the number of lines.
- **OSM primacy:** where OSM maps the channel, the OSM line (redrawn on the LiDAR) is the one kept; council and
  detected lines that match it add attributes only.
- **Centrelines from imagery:** moving the kept line onto the centre of open water or the active braid in imagery
  (discussed before as step 5) should be included.
- **Fragments:** about 20 m is right for the length below which a loose detected piece is dropped, though any hard
  value will have its failures; no better rule yet.

**Why the copies.** Stage A checked each mapped line and each detected reach against the routed network only, never
against the lines already added. After the redrawing on the LiDAR, mapped lines of one channel lie on one bed: within
1 m of each other over 20 m or more, SH12 OSM + OSM 5.5 km; Ashley OSM + council 26.6 km, OSM + OSM 6.5 km, council
+ council 8.2 km (exact copies: a line taken once per tile it crosses); 4383 OSM + OSM 28.2 km (1.3 km exact).

**`channel_matching`** (new; stage A's ``match``, on). See the module docstring. Two lines are the same channel where
they lie within 6 m and run the same way (within 30 degrees, directions over 10 m); mapped lines are added only where
they match neither the network nor a mapped line before them (OSM first, rivers, streams, drains, longer first);
detected reaches likewise (higher evidence first), only their unmatched parts; loose chains of detected reaches and
joins under 20 m dropped (layer ``fragments``); ``osm_share``, ``council_share``, ``detected_share``, ``mapped_by`` and
the OSM name on every line. First run with directions over +-1 m: detected + routed copies rose (SH12 12 to 44
pairs, 4383 100 to 606): stage B's reaches follow the 1 m raster in steps, and over 2 m their direction differed from
the routed line beside them by 30 degrees at the median. Hence ``match_dir_m`` (10 m) and distance alone for lines
shorter than that. Tests: 8.

**Results** (stage A with ``network_v2`` on `runs_v2`, into `sh12_v2m`, `ashley_655_v2m`, `c4383_m`; against
`sh12_v2cp`, `ashley_655_v2cp`, `c4383_cp`; near-duplicates as `diag_net.py`: within 4 m over 20 m and half the
shorter line):

| | SH12 before / after | Ashley before / after | 4383 before / after |
|---|---|---|---|
| near-duplicate pairs (overlap km) | 35 (2.74) / 21 (0.56) | 74 (5.69) / 43 (1.35) | 214 (11.18) / 213 (5.87) |
| of which mapped + mapped | 12 (1.98) / 0 | 14 (2.96) / 0 | 23 (4.21) / 0 |
| detected + routed | 12 (0.44) / 11 (0.27) | 35 (1.73) / 25 (0.69) | 100 (3.69) / 142 (3.70) |
| routed + routed (not yet treated) | 10 (0.29) / 10 (0.29) | 10 (0.44) / 10 (0.44) | 46 (1.44) / 46 (1.44) |
| fragments dropped | - / 84 (0.9 km) | - / 56 (0.6 km) | - / 452 (4.6 km) |
| network km | 196.5 / 202.7 | 463.2 / 488.6 | 1567.7 / 1667.4 |
| detected km added | 24.2 / 34.5 | 50.6 / 80.4 | 189.7 / 299.9 |
| crossings / structures | 84, 67 / 86, 69 | 436, 392 / 489, 437 | 374, 361 / 398, 384 |
| stage A time | 2 min / 2 min | 4 / 4 min | 23 / 36 min |

- Network more than 6 m from the old one: SH12 9.5 km, Ashley 29.6 km, 4383 103.0 km, almost all detected reaches
  (above the presence threshold, 0.0072) that the old rule dropped whole because half of them lay within 6 m of the
  network: the branch leaving the network went with the part beside it. Old network more than 6 m from the new:
  3.0, 3.9, 23.7 km (detected: fragments and matched parts). Layers `new_only` and `lost` in `<site>/compare_*.gpkg`.
- The detected + routed pairs left at 4383 are mostly short routed pieces beside detected reaches that leave the
  network, and detected reaches that weave across a routed line (median 5.5 m from it); 0.2 % of the network.
- `mapped_by`: SH12 OSM 54.1 km; Ashley OSM 50.9, council 33.5, both 21.2 km; 4383 OSM 284.3 km.
- Short pieces with a loose end left (SH12): the tips of detected chains of 20-40 m (kept by the rule) and 9 short
  routed heads (median 7 m; not removable).

**Matt's review (10 Dec).**
- **Option B:** over-detection is the greater risk, so detected reaches are *added* (where the network has no
  channel) only when well supported.
- **Still too many lines in wide channels:** at the Saltwater / Stony Creek confluence (Ashley 655) about 11 lines
  in a jumble where OSM (checked) and the imagery show two channels joining into one.

**The confluence.** The beds there are 15-25 m wide between stopbanks. Detected and council lines lay 8-12 m from
the routed line in the same bed, beyond the 6 m match: two detected reaches and a join in the southern arm, two
council pieces about 10 m off OSM in the confluence pool. (OSM itself leaves a 9.5 m gap between the two creeks
there; the routed lines join them.) The detected line beside the north-eastern arm is a toe drain behind the
stopbank (a 2 m bank between): a channel of its own, rightly kept apart.

**The same bed** (`channel_matching.same_bed`). A sample with no match within 6 m may match one of its 3 nearest
lines within 25 m, in any direction, when both lie in one bed on the 1 m DEM, on the profile through them:
- their heights within 0.5 m (a drain's bed and a flow path over the paddock beside it are not one bed);
- no ground between them more than 0.25 m above the higher;
- a bank (ground 0.3 m above the higher) within 20 m outside each (two lines on an open slope or plain are not one
  bed: the first version, without it, matched a detected drain to a routed path down a plain slope in the
  synthetic test).

Also `runs`: the shortest short run first, into its longer neighbour (a 29 m council piece 73 % matched came out
whole). Tests: 6 more.

**Option B** (`added_threshold`, `f1`, in `network_v2`): a detected reach is added only at the presence model's
`threshold_f1_recorded` (0.258, the out-of-fold threshold that best separates recorded reaches); evidence along
routed segments keeps the lenient 0.0072.

**Results** (`sh12_v2b`, `ashley_655_v2b`, `c4383_b`, against step 2's `*_v2m`; the confluence fix of the 3 nearest
lines came after this run):

| | SH12 v2m / v2b | Ashley v2m / v2b | 4383 v2m / v2b |
|---|---|---|---|
| near-duplicate pairs (overlap km) | 21 (0.56) / 10 (0.29) | 43 (1.35) / 11 (0.47) | 213 (5.87) / 59 (1.78) |
| detected + routed pairs | 11 / 0 | 25 / 0 | 142 / 5 |
| routed + routed (not treated) | 10 / 10 | 10 / 10 | 46 / 46 |
| detected km at or above the threshold / added | 182.4, 34.5 / 21.4, 1.5 | 418.9, 80.4 / 59.9, 3.3 | 1608.6, 299.9 / 198.1, 14.6 |
| detected pieces tried / joined | 876 / 649 / 25 / 21 | 1586 / 1218 / 81 / 67 | 7268 / 5715 / 336 / 279 |
| network km | 202.7 / 169.0 | 488.6 / 409.2 | 1667.4 / 1373.6 |
| crossings / structures | 86, 69 / 52, 43 | 489, 437 / 398, 356 | 398, 384 / 276, 265 |
| stage A time | 2 / 1 min | 4 / 2 min | 36 / 9 min |

- Option B removes more than the 9.5 / 29.6 / 103 km the matching had added: almost every detected drain joined
  under the old rule (at 0.0072) is gone, so the networks are also smaller than before step 2 (`*_v2cp`: 196.5,
  463.2, 1567.7 km), and crossings and structures fall with them (the detected drains crossed roads). The SH12 main
  culvert is still crossed (0.9 m, p 0.67).
- Confluence (Ashley): 14 lines to 8 in the window; one council piece in the pool left, matched by the 3 nearest
  lines fix (above): in `ashley_655_v2c` the window holds the routed lines only (7 pieces: Saltwater Creek from the
  west and Stony Creek from the north-east joining, one line on to the south).

### Step 3: classes, learned (10 Dec)

**Why.** Stage C's stream/drain class is a hand-set logistic prior (C11), smoothed along the network, and stage A took
it as a vote with `stream` the default; it favours stream (Ashley: 267 km stream, 53 km drain in `ashley_655_v2b`).
Agreed 9 Dec: a class only on positive evidence, `flow path` (undefined) otherwise.

**`ml.channel_class`** (new; `scripts/train_channel_class.py`). Natural (OSM stream or river, council stream) against
artificial (OSM drain, ditch, canal, council drain) on the stage B reaches of the 569 training tiles (`runs_c3`) that a
mapped line runs along (within 5 m over half the reach): 194,624 labelled reaches of 1,785,812 (58 % stream).
Features: the presence model's, plus the setting the prior never saw: channel density and length-weighted
straightness within 200 m, relief 25 m and 75 m either side (1 m DEM). Gradient boosting, held out by council; the
thresholds from the out-of-fold probabilities: stream where precision reaches the target among reaches at or above,
drain likewise below, undecided between. Training 4.3 min (12 workers), 1.3 GB. Tests: 4 (and 2 in stage A).

Held out by council: AUC 0.856 against the hand-set prior's 0.706 (the prior at 0.5: stream precision 0.70, drain
0.60); better on every council (Auckland 0.69 / 0.54, ECan 0.86 / 0.74, Waimakariri 0.83 / 0.74, Hauraki 0.96 /
0.80). The thresholds by precision target (labelled reaches; Canterbury = ECan + Waimakariri):

| target | t stream / t drain | stream / drain / undecided | Canterbury stream / drain / undecided | Canterbury precision s / d |
|---|---|---|---|---|
| 0.80 | 0.472 / 0.467 | 63 / 36 / 0 % | 55 / 45 / 0 % | 0.83 / 0.68 |
| 0.85 | 0.736 / 0.341 | 47 / 31 / 22 % | 35 / 37 / 28 % | 0.90 / 0.73 |
| 0.90 | 0.925 / 0.214 | 19 / 25 / 57 % | 13 / 28 / 59 % | 0.97 / 0.78 |
| 0.95 | 0.990 / 0.091 | 5 / 15 / 80 % | 3 / 15 / 82 % | 1.00 / 0.86 |

At 0.80 the two thresholds meet and nothing is undecided, which defeats the flow-path default: 0.85 is the default
(Matt to choose). The council labels differ in kind: Southland's are 99 % stream, Hauraki's 12 %, Waikato's 17 %.

**Stage A** (`class_model`, else `<data>/models/channel_class/model.pkl` when it exists, as the presence model): the
stage B reaches take the model's class (undecided ones do not vote); a channel with no class vote is `flow path`
(`class_default`; class source `no class evidence`); detected reaches added take the model's class; an undecided
channel below a stream or drain takes that class (`classes_v3`). OSM tags and areas, and council classes, still win;
river still only from OSM.

**Results** (`sh12_v2c`, `ashley_655_v2c`, `c4383_c`: step 2b plus the class model; km):

| | SH12 v2b / v2c | Ashley v2b / v2c | 4383 v2b / v2c |
|---|---|---|---|
| river | 21.8 / 21.8 | 31.1 / 31.1 | 83.6 / 83.5 |
| stream | 129.0 / 123.7 | 266.8 / 202.2 | 1134.6 / 1069.1 |
| drain | 2.2 / 2.9 | 53.4 / 94.7 | 35.8 / 51.1 |
| flow path (no evidence) | 15.9 / 15.9 | 57.9 / 57.7 | 119.6 / 119.0 |
| flow path (channel, no class evidence) | - / 4.6 | - / 23.0 | - / 49.7 |
| stage B reaches: stream / drain / undecided | 333 / 12 / 36 | 307 / 192 / 243 | 2028 / 112 / 224 |

- Ashley (a drained plain) moves most: drain 53 to 95 km, stream 267 to 202 km. SH12 and 4383 stay stream-heavy:
  their stage B reaches are 87 % and 86 % stream by the model.
- Stream still comes mostly from the class vote (`stage B class`: SH12 84, Ashley 134, 4383 829 km), then OSM, then
  the downstream rule (`below a stream`: 8, 24, 48 km): nothing below a stream is a drain, which turns a drain fed by a
  stream into a stream. That rule is to look at again with the processing chain.
- Network, crossings and structures as v2b (the class does not change the geometry). Stage A 1.2, 2.0, 8.4 min.

**Matt's review of v2c (10 Dec).** Pleased: the network looks good and plausible, with far fewer over-predictions;
the remaining issues are minor and not a priority (SH12 and Ashley reviewed). Decisions: precision 0.85 for the
classes is reasonable; option B's smaller network is accepted. The one change asked for: the line on the centre of
open channels, and on the centre of the braidplain for braided rivers (the braids move too much to be worth
mapping). Next, after that: apply the chain to several completely new sites for his review, then national.

### Step 5: centrelines from the LiDAR (10 Dec)

`centrelines.py`, stage A step 10 (after the attributes, before crossings; `centreline: false` turns it off). The
imagery part of step 5 (open water, the active braid) is still to come.

- **Open channels** (river, stream, drain; flow paths keep their line): 1 m sections every 2 m; the extent from the
  lower bank top to where the other side reaches the same height (`channel_product`'s bank rule, 0.1 m rise); valid
  where both banks are found and the extent is 3 m wide or more; a line moves where half its sections are valid,
  through the section centres smoothed over 20 m. A gorge (valley sides still rising) has no bank, so its line stays
  on the thalweg (the Whirinaki at SH12).
- **Braided rivers** (class river): the thalweg crosses the bed, so sections square to it ran along the Ashley and the
  first centrelines were 1.6-2x the thalweg's length. Now: the river's lines joined into strokes (the straightest
  continuation at confluences), longest first; sections every 10 m, 600 m either side, square to an axis smoothed
  over 300 m and iterated once on the centreline found; height above the thalweg's bed (20th percentile over 150 m);
  the extent is the outermost active bed (at most 1 m above the bed) across bars and islands up to 50 m wide, stopped
  by a barrier (more than 2.5 m: stopbank or terrace); a section running to its end is left out. Braided where, within
  500 m, half the sections are 50 m wide or more with 2 threads or more (low points 0.3 m below the ground either
  side); the line then runs through the extent's centres, smoothed over 100 m.
- **Braids absorbed:** any other line 90 % inside a braidplain is dropped (layer `braids`) and the lines that met it
  joined to the braidplain centreline; a braidplain centreline's loose end inside the braidplain is joined to the
  nearest other within 150 m (the Ashley's OSM pieces 12 and 18 m apart, 75 m once the braid between them went).
- **Connections:** ends at a node move together; a node on another line part-way goes to that line's nearest point;
  an unmoved line is extended by a straight piece. A centreline more than 1.15x the thalweg's length (a zigzag: 1 % of
  lines were 1.4-1.5x at 10 m smoothing) is left on the thalweg.
- Bed, bank and hydro-flattening attributes stay the thalweg's. New per line: `centreline` (`braidplain centre`,
  `channel centre`, `unchanged`), `braided`, `centre_shift_m`, `extent_width_m`, `braid_threads`. Layers
  `channels_thalweg` (the moved lines before), `centreline_extent`, `braids`.

**Results** (`sh12_v2d`, `ashley_655_v2d`, `c4383_d`, against v2c):

| | SH12 | Ashley | 4383 |
|---|---|---|---|
| channel centre km (median shift) | 74.7 (1.2 m) | 258.9 (1.0 m) | 782.1 (1.6 m) |
| braidplain centre km (median shift; width) | 0 | 18.0 (63 m; Ashley 197 m, Kowai S. Br. 115 m) | 0 |
| unchanged km | 94.3 | 132.1 | 590.9 |
| left on the thalweg as zigzags (lines) | 36 | 54 | 369 |
| network km | 169.0 -> 169.8 | 408.9 -> 405.0 | 1373.0 -> 1381.3 |
| crossings / structures | 52 / 43 -> 52 / 43 | 397 / 356 -> 399 / 357 | 276 / 265 -> 275 / 263 |
| free line ends | 481 -> 479 | 827 -> 814 | 4497 -> 4453 |

- Moved lines are 1 % shorter than their thalwegs (median ratio 0.99); the network grows only by the straight
  pieces joining unmoved lines to moved nodes (SH12 1.8, Ashley 2.2, 4383 17.8 km).
- No braiding found at SH12 or 4383 (the Whirinaki is single-thread); the Ashley braided over 15.7 km, the Kowai
  South Branch 1.7 km.
- Known: 4 / 19 / 81 lines cross themselves after the reconnection (an end moved behind its line's last vertex); the
  braidplain extents are ragged where the bed is not bounded (review layer only). Stage A 1.5, 2.4, 10.0 min.

### Six new review catchments (10-11 Dec)

Matt approved six catchments not used in training, with full LiDAR cover, for review before a national run: Ōtaki
(2380), Kaikokopu Canal (2881), Avon/Ōtākaro (1546), Waitaha (1580), Kaupokonui (2638), Waipu (3961). 107 tiles, stage
C and B with `network_v2` from `main` into `runs_v2` (1 h 18 min; one tile failed, fixed below), then stage A with the
step 5 centrelines from `stage2/centrelines` (4-15 min each). All in `catchments/<name>_<id>/network_a.gpkg`.

| | Ōtaki | Kaikokopu | Avon | Waitaha | Kaupokonui | Waipu |
|---|---|---|---|---|---|---|
| network km in catchment | 1632 | 804 | 601 | 1266 | 680 | 1192 |
| river / stream / drain / flow path km | 161/1535/37/142 | 18/681/135/133 | 83/101/244/326 | 94/658/177/358 | 36/586/63/138 | 82/841/134/186 |
| channel centre km (median shift m) | 606 (2.0) | 680 (1.2) | 390 (0.8) | 632 (1.6) | 687 (1.4) | 729 (1.3) |
| braidplain centre km | 11.1 | 0 | 22.5 | 13.3 | 0 | 1.5 |
| structures / crossings | 262/290 | 308/354 | 1555/1867 | 133/186 | 201/243 | 543/632 |
| catchment | MfE (LiDAR failed) | MfE (LiDAR failed) | MfE (LiDAR failed) | LiDAR, IoU 0.98 | LiDAR, IoU 0.93 | LiDAR, IoU 0.95 |

Found in the checks (for Matt's review):

- **Catchment from the LiDAR failed at three sites** (MfE's polygon kept, as designed): Ōtaki, the OSM exit snapped to
  Sheridan Creek 20 m from the river's mouth (337 km²), giving 0.005 km²; Kaikokopu, two LiDAR mouths (117 and
  49 km²; 166 km² together, MfE 177) and the 49 km² Pokopoko Stream mouth chosen (IoU 0.28); Avon, no DEM at the
  exit (the estuary). The routed network still drains the whole MfE area to the one outlet (largest upstream area
  343, 177 and 166 km²).
- **Kaikokopu:** nothing in the network reaches the 117 km² LiDAR mouth; all 177 km² go to the Pokopoko outlet.
  Either the canal is controlled that way or routing joins the two systems.
- **Avon:** urban: flow paths 326 of 601 km; 53 km of evidence-free flow paths carry more than 5 km² (up to
  154 km²) across western Christchurch, where the drainage is piped. The braidplain centre (22.5 km) is the
  Waimakariri in the overlap band, correctly braided.
- **False braiding at Waipu:** 1.4 km of the Waihoihoi River (22 km²; 4-5 "threads", probably floodplain drains).
  Ōtaki (lower river) and Waitaha braiding is real.

### Catchment exit snapped to the routed flow (11 Dec)

At Ōtaki the catchment from the LiDAR traced 0.005 km²: the exit was the lowest cell within 10 m of the OSM
waterway's exit, and the routed river passed 20 m away. `catchment_refine.snap_exit` now takes the cell with the
largest upstream area within `exit_snap_m` = 50 m (inside MfE's polygon where any cell is), a pour point snapped to
the flow. Branch `stage2/outlets`; test `test_snap_exit`. Stage A rerun (`<site>_o`):

| | before | after |
|---|---|---|
| Ōtaki | MfE kept (0.005 km², IoU 0) | LiDAR 356.8 km² (MfE 349.7), IoU 0.955, exit snapped 45.5 m; network in catchment 1632 -> 1677 km |
| Kaikokopu, Avon | MfE kept | unchanged (other causes, below) |
| SH12, Waipu, Waitaha | LiDAR | identical |
| Kaupokonui | LiDAR 144.25 km², IoU 0.934 | 144.25 km², IoU 0.934 |
| Ashley 655 | LiDAR 102.6 km², IoU 0.871 | 103.7 km², IoU 0.864; network in catchment 360 -> 367 km |

Ōtaki's catchment meets the window's edge over 1.0 km (`window_m` 1500 m may be small there). Still open, for Matt:
Kaikokopu's two LiDAR mouths (117 and 49 km², 2.3 km apart, both on MfE's boundary on unnamed OSM streams, neither at
the mapped sea; the main OSM system goes to the smaller); Avon's exit into the estuary, where the boundary has no DEM
for the reference level.

### Fix: a tile with no crossing in its AOI (11 Dec)

Stage C failed on `BX24_10000_0104` (in the 500 m band of the Avon/Ōtākaro review catchment, mostly sea: 17 reaches,
all removed by cleaning, 0 km of channels) with `KeyError: 'crossings'`. An empty layer is not written to
`network.gpkg`, and the crossing scorer expected one. `run.network` now scores the empty in-memory crossings (so the
recorded structures are still added) and writes an empty `crossings` layer. Test: `test_no_crossings_in_the_tile`
(the test scene with the AOI cut around its two crossings). Stage B then failed on the same tile (no `channels`
layer to read the CRS from): `scripts/stage_b.py` now records such a tile with no reaches, as `clean_tile` already did
for an empty layer, and stage A uses stage C's network for it. Test: `test_stage_b_tile_without_channels`. Tiles at sea
will be common in the national run.

### Matt's review of Kaupokonui, Avon, Kaikokopu and Ōtaki: four fixes (12 Dec)

Branch `stage2/review-fixes` (from `stage2/outlets`). Matt's review (12 Dec) and what was found:

- **Kaupokonui: the thalweg layer misses the flow paths across roads.** By design: `channels` is the merged network
  (moved centrelines and every line not moved, flow paths included, all connected); `channels_thalweg` holds only
  the moved lines' old positions, for comparison (Kaupokonui: 533 km moved, 147 km unchanged, all 138 km of flow
  paths among them). No change.
- **Avon: much of the Avon classed flow path, and the centreline moved it off its course into town.** Two causes.
  (1) 6.2 km of the lower Avon was taken as braided (the red zone's flat floodplain with ponds passed the width and
  thread tests) and moved to a "braidplain centre" up to 170 m away. Braided reaches elsewhere fall 0.002-0.009
  (Waimakariri, Ashley, Ōtaki, Waitaha: length-weighted median 0.0025-0.0066); the lower Avon 0.0000, 83 %
  hydro-flattened. **Fix:** a braided section also needs the bed (the lowest point of each section's extent) to fall
  at least `braid_min_slope` 0.001 over `braid_window_m` (least-squares slope; the thalweg's own bed is flat where it
  crosses the bed, so was not used). (2) The routed line strayed more than `evid_dist_m` (6 m) from the OSM Avon in
  town, so its pieces had no evidence and became flow paths, while matching then found the river along them
  (osm_share 0.83). **Fix** (`mapped_class_along`): a flow path along which a mapped channel runs for half its
  length or more takes that channel's class (OSM before council; `class_source` "osm along").
- **Ōtaki: the catchment edge runs along the river's south bank near the mouth; a culvert at (1777891, 5485611)
  should join the drained land behind it.** The culvert is through a LINZ embankment with a farm track on it (crest
  3.7 m; land behind 0.3-0.8 m; the river 0.15 m). Stage C had three probable candidates there (p_structure 0.66-0.89)
  but they are 390 m from a road, and stage A rebuilt a point candidate's cut only across a road. **Fix**
  (`cut_ways`): the cut is square to the nearest road, rail line, track, OSM way or LINZ embankment (the tile's
  `context.gpkg`). These lines only orient the cuts; crossings and `needs_structure` still use roads.
- **Avon: the estuary exit.** The boundary there lies over water with no returns, so the reference level failed
  ("no DEM on the boundary near the exit"). **Fix** (Matt's choice of three): the median of the LiDAR within
  `ref_radius_m` of the exit (`ref_source` "around the exit").

Results (stage A with these fixes, then with the mouths below; `<site>_m`):

| | before (`_o`) | after (`_m`) |
|---|---|---|
| Avon: OSM Avon > 15 m from the network | 6.9 km | 0.8 km |
| Avon: along the OSM Avon, flow path / braidplain | 3.8 / 1.6 km | 0.3 / 0 km (Waimakariri braidplain 15.3 km kept) |
| Ōtaki: catchment; Matt's culvert | 356.8 km², the point 3.8 m outside | 362.9 km² (IoU 0.943), the point 546 m inside |
| flow paths given their mapped class | - | Ōtaki 10.9 km, Waipu 0.9, Kaupokonui 0.5, Ashley 0.1, SH12 0.04 |
| braided km | Ashley 18.0, Ōtaki 9.4, Waipu 1.5 | Ashley 16.0, Ōtaki 9.3, Waipu 1.2 |

Waitaha (`_m`): catchment unchanged (313.4 km², IoU 0.978); 2.9 km of flow path took its mapped class (river
94.3 -> 98.8 km). The Ashley lost 1.7 km of braidplain at its tidal end (bed -0.6 to 2 m, into the estuary) and 0.5 km at x 1568000
(bed ~28 m, to check). The Waihoihoi's false braiding at Waipu (1.1 km) is not this cause and stays. At Ōtaki the
cut through Matt's culvert works (crest 3.8 -> 0.4 m on the routed DEM) and the ground beside it drains through it,
but the OSM drain south of it (burned 5 m) leads east and crosses the embankment 342 m east (1778233, 5485601), 82 m
from the nearest probable candidate: no mapped line crosses there; for Matt to check which way the drain runs.

The Avon's LiDAR catchment is still refused (117 km² against MfE's 166, IoU 0.48): 74 km² of MfE's polygon drains
elsewhere on the LiDAR (21 km² west of the city to a pit 40 m up on the window's edge, the rest in pieces below the
mouth size), in a city whose stormwater is piped; MfE's polygon is kept. For Matt.

### Catchments with several mouths (12 Dec)

Matt (12 Dec): "rivers in New Zealand often end with discontinuities so there will be several situations with
multiple mouths"; the one-outlet design was an oversight. His rule: two mouths are one catchment when the network
upstream is joined somewhere, else different catchments. Kaikokopu: the LiDAR gives a 117 km² and a 49 km² system;
no OSM or council line crosses between them, but 29 detected reaches (5.5 km) do, the lowest point of the divide
0.23 m.

`catchment_refine.other_mouths` (step 3b): on the window's routing, the cells of MfE's polygon that leave it not
through the main outlet's basin are grouped by the cell where they leave (an exit). An exit draining at least
`mouth_min_km2` 0.5 and `mouth_min_share` 5 % of the polygon is taken when it reaches the sea (at the main mouth, or
its own pit no more than `mouth_max_rise_m` 2 m above the main exit's reference level: the Avon's first try took
21 km² draining inland off the window, 40 m up) and is joined: at the same mouth, or by a channel (a connected
system of mapped lines and detected reaches at the evidence threshold running at least `link_min_m` 200 m in both
basins). Joined by a channel, it is another outlet with its own path to below high water; at the same mouth, it has
no outlet of its own and the main outlet moves down to where its flow joins, then on from there as from an exit
(to below high water, open water or `extend_max_m`). The catchment is every cell draining to
the outlets. Stage A routes to every outlet (`route` with a list: `pyflwdir.dem.fill_depressions` with the outlets
as the only pits, as `from_dem` cannot take them; raising the other edge cells instead failed, one corner taking the
whole catchment); `outlet` and `outlet_path` hold every outlet, the main first; `rec["mouths"]` lists the largest
other exits and why each was or was not taken. The reconciliation (`reconcile_catchments.py`) takes every outlet: a
catchment merges where any of its outlets lies inside another, and a merged group keeps the outlets that drain
through no other member. Tests: two valleys with their own mouths, joined by a detected channel or not; a side
channel meeting the river past the end of the main path; a two-mouth catchment in the reconciliation.

Kaikokopu with these rules: the 118 km² system's exit (1906462, 5812392) reaches the same pit as the main path, so
it joined at the same mouth; the catchment came to 194.4 km² (IoU 0.869), one outlet. But the outlet was still
1325 m from the coastline: see the next section.

### A path the routing leaves short of the sea: on along the mapped waterways (12 Dec)

Kaikokopu's lowland is drained by canals (Wharere, Kaikokopu, Pongakawa) whose beds the LiDAR puts at -2.8 m and
stage A burns to -4.8 to -6 m, in ground at 0-1 m. On the window's routing such a network is one flat trench below
sea level, and the flow takes whichever trench reaches an edge first: here the Wharere Canal ran south (inland) from
the coast to the confluence, then east along a deeper drain (-5.8 m) to the window's edge beside the estuary,
1.6 km east (9 km of path). The extension, both legs, ran its whole `extend_max_m` (1000 m) without meeting a stop:
the ground never fell to the target (z_ref -0.11 m, the boundary through burned drains; target -2.11 m), and the
estuary's water (0.06-0.1 m) is above the reference level, so not "open water". The OSM Wharere Canal ends at the
coastline (7 m), where stage A's own routing (within the polygon) had 132 km² reaching the sea.

**Fix** (step 3c, `sea_route` and `reroute`): when the path stops on distance and never comes within
`sea_route_min_m` 250 m of the sea (OSM coastline and tidal areas), it goes on along the mapped waterways
(OSM river, canal or stream, buffered by `sea_route_corridor_m` 10 m) from the first path cell on them to the
nearest cell within `coast_m` of the sea (OSM coastline and tidal areas), by least cost (each step's length x (1 +
the height above the target level), so the route keeps to the bed), up to `sea_route_max_m` 5000 m. The window is
then routed again with the route's end as an outlet as well as the edges (lowered below the DEM, so the trench
network around it drains there first), and the catchment, the other mouths and the rest follow that routing.
`extend_stop` records "...; then along the mapped waterways to the sea (m)", `sea_route_m` its length (else
`sea_route` says why not). Paths that stop on the target level, open water, a joining river or the DEM's edge are
unchanged. Four of the review sites stop on distance: Ashley, Avon and Waipu come within 250 m of the sea (their
paths wander in the estuary) and are unchanged; only Kaikokopu takes the route. A first version (57df095) took the
route whenever the path did not come within `coast_m` (20 m): Waipu's path, which ends 56 m from the coastline in its
estuary, was pulled 390 m back upstream to the 20 m line, and paths already at the sea gave a one-cell route (Ashley
and the Avon failed); hence `sea_route_min_m` (0dab1f6). Tests: the route up a burned canal to the sea when the
routing's way is a deeper drain east (and none beyond `sea_route_max_m` or with no mapped waterway); the rerouting
sends the canal to the sea.

Kaikokopu (`kaikokopu_2881_m`, 0dab1f6): the outlet is at (1906578, 5813498), 3 m from the coastline, where the
Wharere Canal meets the estuary; path 2805 m along the canal from the Pokopoko exit. Catchment 197.8 km² against
MfE's 176.7 (IoU 0.856; gained 25.1, lost 4.0), one outlet: both systems (Kaikokopu Canal 118 km², Wharere 58)
now drain to it on the rerouted window, so no other mouth is considered. The gains: 11.7 km² of coastal plain to the
west (1898400-1905952, before too), 6.3 km² inland at (1906064, 5800374) (before too), and 5.0 km² between the
Wharere and Pongakawa canals (1906464-1908980), the drains that ran east before. In a pumped, gated lowland the
LiDAR cannot settle which way these drains run: for Matt.

### Braids kept as routes: no straight jumps to the braidplain centreline (13 Dec)

Matt (13 Dec, `waitaha_1580_r` fids 15530, 15539, 15546, 15512, 15515): channels jump in a straight line to the
river, "like the network is being forced to link up"; "a channel should never jump in a straight line to another
feature - there needs to be evidence along that track". The five run 540-690 m to one point of the Waitaha's
braidplain centreline, the last 288-496 m a single straight segment over ground with no channel (U-Net probability
0-0.1, the line not the low point of its cross-sections). Before step 5 (`channels_raw`, `channels_thalweg`) each
ended on a braid at the edge of the braidplain (the system with reach 16065: 17 lines, 1.3 km); step 5 absorbed the
braids (Matt, 10 Dec) and `_reconnect` moved the lines' ends to the nearest point of the centreline. Matt: those
braids are the route. End steps over 200 m in the `_m` runs: Waitaha 84, Ōtaki 40, Avon 7, Waipu 3 (max 582 m).

**Fix** (`centrelines._braid_routes`): over the absorbed braids (split where they meet each other or a kept line's
end), the cheapest way from each kept line's end on them to a braidplain centreline: the braids' length plus
`braid_route_jump_x` 3 x the straight step from where the route leaves them to the nearest centreline point (so the
old straight step when no braid leads nearer). The braids on a route are kept, cut to the part it uses
(`braid_route`); `_reconnect` no longer moves a node on a route to the centreline. Test: a tributary on a braid at
the plain's edge reaches the river along it; a dead-end braid stays absorbed; no braid nearer, no route.

Results (`<site>_b` against `_m`, 26a0bab): Matt's five end where they met the braids (longest step 20-26 m, was
288-496), the route through reach 16065 carrying them on. End steps over 200 m: Waitaha 84 -> 39, Ōtaki 40 -> 36,
Avon 7 -> 4, Waipu 3 -> 0, Ashley 0 (unchanged); braids kept as routes: Waitaha 211 lines (22.3 km of the 44.1 km
absorbed before), Ōtaki 70 (5.8 of 18.2), Avon 13 (2.7), Waipu 13 (1.0). Of Waitaha's remaining end steps over 100 m
mostly outside the braidplain (85, 12.9 km): 58 (7.7 km) are already in the routed lines before step 5 (mostly flow
paths, straight across flats: the open-water problem), 22 (4.3 km) still go to the centreline where no braid leads
nearer, 5 other.

Matt's further decisions (13 Dec): a stretch of a line with no evidence along it becomes class `flow path` (option A:
removing it would lose small channels); aerial imagery for open water, the survey closest to the LiDAR unless it is
coarse and a newer one is better (`fine_gsd` 0.3 m); both lines of work in parallel. Imagery for the eight review
sites' 122 tiles is being read at 0.5 m with NIR where a survey has it (`imagery.tif` in each tile bundle).

### The braidplain from imagery, and braid connections (13 Dec)

Matt (13 Dec, `waitaha_1580_b`): channel 15798 should carry straight on into braid 323 and the braidplain, but turns
95 degrees into 15807; 15777 and 15743 still jump. "A channel ... is a curve, not a sharp turn", so sharp turns are to
be penalised; connecting a channel to the braidplain is enough evidence that it belongs to the network. So: a map of
the braidplain (clear in the imagery) as a product layer, and a class `braid connection` (a channel, `channel` True)
from where a line enters the plain to the estimated centreline. Lupins encroach on the plain, low in greenness and
next to the open bed: included, with guards (Matt asked whether that causes errors elsewhere; see below).

**Braidplain** (`braidplain.py`; layer `braidplain`, source imagery and LiDAR), on a 2 m grid within 1500 m of the
braided centrelines, from the tiles' `imagery.tif`, `dem.tif`, `dsm.tif`:

1. The bed: stations every 10 m on the braided centrelines, at each the 5th percentile of the DEM within 40 m,
   median-smoothed within 100 m, then a Gaussian-weighted local plane (sigma 100 m) on a 20 m grid, bilinear onto the
   cells. The nearest station alone gave wedges of 1 m steps across the plain; a weighted mean is biased at the ends of
   a reach on a slope.
2. The bed's greenness, the same way (25th percentile of excess green 2G - R - B on low ground with no canopy within
   40 m; at most 20). The surveys differ: the bare bed is 0-4 in the Waitaha's imagery (West Coast 2024-26), 4-13 in the
   Ōtaki's, 11-13 in the Ashley's (Canterbury 2022). With a fixed limit of 8 the Ashley's plain came to 4 ha of the
   LiDAR's 431.
3. Bare ground and water: less than 8 greener than the bed (NDVI under 0.2 where there is NIR), or water (blue at least
   green, within 1 m of the bed: the Waitaha's grey-blue channels are as green as the limit); no canopy (DSM - DEM under
   1 m, there and as the median over 10 m: gaps in a forest canopy are not gravel, and bluish forest is no greener than
   gravel); at most 2 m above the bed; off the roads (6 m). Opened by 10 m (a gravel track joined a rush clearing in the
   Waitaha forest to the bed), the pieces touching a braided centreline or the LiDAR's plain are the core.
4. Low vegetation (lupins): what the core closes over within 15 m (bars and gaps between its channels, not a fringe
   along a straight bank) that is scrub over 10 m (canopy under 2.5 m, less than 17 greener than the bed; Waitaha lupin
   bars 11, pasture 23), at most 2.5 m above the bed; holes up to 2 ha filled where at least half is such scrub.
5. No imagery: the LiDAR's plain stands.

The first version took in pasture on the low terraces and a forest lobe (Waitaha 677 ha with 168 connections, some
crossing a bush island); the neighbourhood canopy, the scrub greenness limit and the hole rule took those out.

**Braid connections** (`centrelines._connections`): a line whose downstream end reaches the plain (in it, or within
30 m on an absorbed braid) is cut where it last enters it and joined in a straight line to a station (every 10 m) on
the braided centreline, the one costing least: distance + 200 m x the turn from the line's last 20 m beyond 30 degrees
(of 180) + 200 m x the junction angle beyond 30 degrees (of 90; beyond 90, upstream, not taken). It must stay on the
plain (at most 10 m off it: not across a bush island), turn at most 90 degrees where any station allows, and be at most
3 x the distance to the nearest station (at least 150 m; on the Ōtaki outflows had fanned 800 m from one point). A
line leaving the plain from an absorbed braid (its start had jumped across the plain to the centreline) keeps its own
course and is joined from upstream the same way, mirrored (`connection_flow` "out of the plain"). An end that another
kept line carries on from, a source in the plain, or the river itself going on, is left. Columns
`connection_turn_deg`, `connection_join_deg`.

Absorption and connections only beside a braided centreline (`braidplain.braided_reach`: within 1500 m of the merged
braided centrelines, flat at their ends). The Waitaha's bed runs on below the bridge to the mouth and between braided
reaches, where there is no braided centreline; lines there were absorbed and jumped up to 1.4 km to a centreline's end.
The `braidplain` layer is the whole plain. And with the plain mapped, `_reconnect` moves no end more than 100 m to the
centreline (`cl_max_jump_m`): where no connection can be made, the end stays on its absorbed braid (`unjoined`).

Also no two connections may cross (an inflow and an outflow had crossed in an X).

Results (`<site>_c`; Waitaha 76853e9, Ōtaki and Avon 8a048d8, Ashley and Waipu 8d077f7):

| Site | Plain (LiDAR's) | Connections | Longest | End steps over 200 m `_m` / `_b` / `_c` |
|---|---|---|---|---|
| Waitaha | 670 ha (628) | 80, 16.8 km | 457 m | 84 / 39 / 5 |
| Ōtaki | 214 ha (296) | 45, 5.7 km | 267 m | 40 / 36 / 31 |
| Ashley | 368 ha (431) | 1 | 140 m | 0 / 0 / 0 |
| Avon | 1027 ha (702) | 9, 2.1 km | 438 m | 7 / 4 / 4 |
| Waipu | 0.4 ha (22) | 0 | - | 3 / 0 / 0 |

Waitaha: connection turns median 29 degrees (90th percentile 74), junction angles 32 (67); 68 into the plain, 12 out of
it; 61 ends left unjoined rather than jump; the end steps over 200 m left are outside braided reaches. Matt's three:
15798 (now 15699) carries on as a stream along the east margin of the plain and reaches the river through 15709 and
15733 (no 90 degree turn); 15777 (15752) follows the west channel beside the bush island; 15743 (15643) runs south
through the forest beside the rush clearing to a stream; none jumps. Ōtaki's remaining long steps are outside the
braided reach (as in `_b`). Avon's braided reaches are a large braided river west of the city (x 1526-1541 km; the
catchment's extent is an open question): the plain misses much of its very wide gravel, the bed's greenness at the
cap of 20 in two of its three reaches. Waipu's "braids" are in pasture (the bed's greenness at the cap): no plain, so
nothing absorbed, which is right.

Errors elsewhere (Matt's question on the lupins): on the Waitaha the plain follows the gravel and water, with 74 ha
of scrub and lupin bars; the first version took in pasture on the low terraces and a forest lobe (fixed above), and
what remains beyond the open bed is low scrub between the gravel and the paddocks on the east bank, within 2.5 m of
the bed. On the Ashley a few small scrub patches beyond the willow banks. No pasture, paddocks, roads or bush in the
plain at the five sites as far as checked; the risk is the other way, a plain too small where the bed is greener than
the cap (Avon).

Tests: the bare bed, lupins in, pasture, bush, terrace, bare paddock and road out; a greener survey measured from its
own bed; the bed following the river down; a tributary cut at the plain and joined downstream; round a bush island; a
line leaving the plain from a braid joined from upstream, a source left; no long jump from an absorbed braid.

### The braidplain's bed from every line on gravel, and not browner than the bed (14 Dec)

Matt checked the Waitaha's braidplain (`waitaha_1580_c`, 13 Dec): useful, with errors both ways. In the plain in
reality but left out: fids 13204, 13982, 14687, 15961, 16001, 15744, 15304, 8889; out in reality but in: 13672, 16264
(he suspected the lupins had drawn in ground beside the river). Diagnosis along each line: all eight left out were
bare gravel by colour; they failed the height. The bed came only from stations on the braided centrelines, and
between braided reaches, below them to the mouth, in the gorge and on tributaries' fans (8889: a side river's gravel
fan 35 m above the main bed) the centrelines were 400 m to 2.8 km away; past 3 sigma (300 m) the bed switched to the
nearest station, with straight steps of metres across the bed. The two taken in were paddocks at the river's level
west of it (hab -1 to 1), dry or ploughed, as grey-green as the gravel in excess green (one stream through them
bluish, as water): the bed's greenness there had run up to 10 (a local plane through it), making pasture "bare". Not
the lupins: the paddocks were in the core.

Changes (`braidplain.py`):

- **The bed** also from every line (thalweg, any class) where it runs over gravel (bare or water over at least
  `bp_bed_line_gravel` 0.5 of the cells within 40 m, the colours from a first bed off the braided centrelines), from
  within `bp_bed_line_radius_m` 5 m and not smoothed along the line (40 m on a steep fan was 2-3 m low; a median
  along a steep line is low at its end). `centrelines` passes the thalwegs of all lines (`lines`).
- **A continuous field**: the local plane (sigma 100 m, now to 4 sigma) blends where stations are few
  (`a = sw / (sw + bp_bed_blend_w)`) into a broad plane (sigma `bp_bed_far_sigma_m` 500 m on a 100 m grid; the
  nearest station only beyond 1.5 km). The bed's colours (greenness, brownness) are weighted means, not planes.
- **Not brown**: bare also needs red - blue (median over 10 m) less than `bp_bare_brown` 15 above the bed's
  (`bed_brownness`: the median over the bed's dry cells, blue under green; with the water channels it was -14 beside
  gravel at -1). Bed red - blue at the five sites: Waitaha -1 (90th percentile 15), Otaki 15 (brown), Ashley 4, Avon
  -2; the Waitaha paddocks 15-25 above the bed.
- **Along the rivers**: the grid also covers the candidate (river) lines within `bp_reach_extend_m` 5 km of the
  braided centrelines, buffered `bp_reach_m` 300 m (tributaries' gravel, the reach to the mouth; 3 km cut the
  Waitaha's mouth straight), and a river line on gravel (share 0.5) is a seed of the core. Absorption and
  connections still use only the plain beside the braided centrelines (`braided_reach`).

Results (acc5250): Matt's ten Waitaha lines all right (eight in: shares 1.0, 15304 0.85; two out: 0.0; on 13 Dec five
of the ten were wrong).

| Site | Plain 13 Dec | Plain 14 Dec | Connections | Longest |
|---|---|---|---|---|
| Waitaha | 670 ha | 1020 ha | 82, 18.5 km | 868 m (457) |
| Ōtaki | 214 ha | 265 ha | 41, 5.3 km | 379 m (267) |
| Ashley | 368 ha | 435 ha | 1 | 140 m |
| Avon | 1027 ha | 1478 ha | 12, 4.1 km | 771 m (438) |
| Waipu | 0.4 ha | 0.4 ha | 0 | - |

The Waitaha plain is now continuous from the gorge to the mouth lagoon, with the tributaries' gravel (east branch,
8889's fan, 15744/15304 near the coast); the pasture strips on the west bank are gone. New errors at the coast, for
Matt: the beach beside the mouth is taken in (Ōtaki 26 ha north of the mouth; Waitaha a strip west of it) and the
Ashley's estuary (about 70 ha of lagoon and flats); the DEM covers the sea there, so it gives no coast to stop at
(OSM coastline and tidal flats would). The mouth's deep green water (Waitaha) is still left out (not blue, not
bare). With the wider plain, connections from its far margins are longer (Waitaha 16663 868 m and 16628 845 m from
side channels on the margin to a centreline on the other side; Avon 771 m).

Tests: the bed carried on beyond the centreline without steps; a tributary's bed from its own line on gravel (and not
from a line over pasture); a paddock browner than the bed out, a brown bed in.
## Tested versions (pip, sandbox, 30 Sep 2026; scikit-image 0.26.0 added 1 Oct 2026)

Python 3.12.3; numpy 2.4.4; scipy 1.17.1; numba 0.67.0; pyflwdir 0.5.12; rasterio 1.5.1;
geopandas 1.2.0; shapely 2.1.2; pyogrio 0.13.0; matplotlib 3.10.8; pytest 9.1.1;
whitebox-workflows 2.0.6. The conda environment files were **not** solved in the sandbox
(no conda); report any solve issues.
