# Channel network v2: the processing chain as it runs

State on 9 December 2026: branch `stage2/channel-product` (`main` plus the channel product), production settings
`ml/model_sets/network_v2.yml`. This describes what the code does now, step by step, with the settings that apply.
Section 8 traces the problems found in the review of SH12, Ashley 655 and 4383 (9 Dec) to the steps that cause them.

The diagrams are Mermaid: they render on GitHub, and in VS Code with a Mermaid extension.

## Summary

- **Four steps.**
  - **Stage C**, per LiDAR tile (GPU): find channels and crossing candidates.
  - **Stage B**, per tile: join gaps and remove small pieces.
  - **Stage A**, per sea-draining catchment: build one connected network to one outlet, then add the attributes.
  - **Reconciliation**: settle the boundaries between neighbouring catchments; stage A then runs again on the result.
- **Where a line in the final network comes from.** Stage A combines three sources:
  1. **Routed**: flow paths routed on a 5 m conditioned DEM. Each is kept only where channel evidence lies along it,
     and redrawn on the 1 m data.
  2. **Mapped**: OSM waterways and council channel lines, redrawn on the 1 m data. One is added wherever the routed
     network is more than 6 m from it.
  3. **Detected**: stage B's channels, added wherever the network does not already follow them, and tied to the
     network by a least-cost path.

  Nothing is ever removed between the three ("additive network", 29 Oct). That is why a channel can appear twice
  (section 8.2).
- **The learned parts are:**
  - the channel U-Net (stage C);
  - the crossing scorer (stage C);
  - the channel presence model (stage A).

  Its threshold (0.0072) lets almost every detected reach through, so in practice it filters very little. All other
  decisions are hand-set rules, listed in section 9.
- **Not produced yet: the conditioned 1 m DEM and the culvert-burned DEM** (design §6.1).
  - Production stage C writes no rasters.
  - Stage A's `dem_routed.tif` is only the 5 m surface used for routing.

  The structures layer (cutlines, inverts, crest, confidence) exists, and is what the hydraulic DEM needs.

## 1. Inputs

| Input | Where it comes from | Used by |
|---|---|---|
| LiDAR DEM, 1 m | LINZ, per partition tile; the tile's "bundle" (`tiles/<tile>/dem.tif`) is the tile plus 200 m | C, A |
| DSM, 1 m | LINZ (`dsm.tif`) | C (bridge decks, vegetation, U-Net input) |
| Roads | LINZ road centrelines (`roads.gpkg`) | C (crossings, U-Net input), A (crossings) |
| OSM | `context.gpkg`: waterway lines, water areas (river areas, lakes, tidal flats), coastline, buildings, other ways | C (guidance, urban filter), B (outlets), A (mapped lines, outlet, sea) |
| Council and asset records | `labels.gpkg`: council channel lines, culverts and other structures | C (recorded structures), A (mapped lines) |
| Catchments | MfE sea-draining catchments (layer 99776), `catchments/<name>/catchment.gpkg` | A |
| Models | `models/unet_v2/holdout` (channel U-Net), `models/scorer_waves12_c3` (crossing scorer), `models/channel_presence/model.pkl` | C, A |

## 2. Overview

```mermaid
flowchart TD
    IN["Tile bundle<br/>DEM, DSM, roads, OSM, council records"] --> C
    subgraph C["Stage C, per tile (GPU)"]
        C1["Terrain features and hydrology<br/>(1 m)"] --> C2["Physics channel map"]
        C1 --> C3["U-Net channel probability"]
        C2 --> C4["Merged channel mask, skeleton,<br/>rivers, OSM guidance"]
        C3 --> C4
        C4 --> C5["Reaches: width, depth,<br/>stream or drain"]
        C1 --> C6["Crossing candidates<br/>(Tests A and B, road crossings)"]
        C4 --> C6
        C6 --> C7["Crossing scorer:<br/>p_structure, recorded structures"]
        C5 --> C8["Candidate links between pieces"]
    end
    C --> B
    subgraph B["Stage B, per tile"]
        B1["Accept links by probability"] --> B2["Remove minor drains"] --> B3["Remove short fragments"]
    end
    B --> A
    CAT["MfE catchment"] --> A
    subgraph A["Stage A, per catchment"]
        A1["Assemble tiles; redraw mapped lines"] --> A2["Catchment from the LiDAR"]
        A2 --> A3["5 m conditioned DEM, one outlet, routing"]
        A3 --> A4["Routed segments kept where evidence is;<br/>redrawn on 1 m"]
        A4 --> A5["Add missed mapped lines;<br/>add and join detected channels"]
        A5 --> A6["Classes; smoothing; width, bed, bank"]
        A6 --> A7["Road crossings; structures layer"]
    end
    A --> R["Reconciliation of neighbouring catchments"]
    R -->|"catchment_final, outlet_final"| A
    A --> OUT["network_a.gpkg<br/>channels, mapped, crossings, structures, ..."]
```

The run commands are:
- stage C: `scripts/run_tiles.py --manifest ... --param model_set=network_v2`, usually through `terrain_hpc.sh start`;
- stage B: `scripts/stage_b.py --model-set network_v2`;
- stage A: `scripts/stage_a.py --catchment ... --model-set network_v2`;
- reconciliation: `scripts/reconcile_catchments.py`.

## 3. Stage C: per tile (`run.network`, `run.tile`)

Each tile is processed on its bundle window: the tile plus 200 m. Results are kept for the tile's own area (its
"core"). The settings come from `network_v2`: the U-Net `unet_v2` and its filter, OSM guidance, rivers from the
physics mask, the scorer `scorer_waves12_c3`, and the stored outputs for stages B and A.

```mermaid
flowchart TD
    D["DEM 1 m (+ DSM, roads)"] --> F["Feature stack (GPU)<br/>relief, top-hats, Hessian, openness"]
    D --> H["Breaching, depressions,<br/>D8 upstream area"]
    F --> P["Physics channel map"]
    H --> FP["Floodplain: REM up to 10 m"]
    F --> U["U-Net probability<br/>(23 bands, threshold 0.8)"]
    U --> UF["Sharpness and urban filter"]
    P --> M["Merged mask = physics OR filtered U-Net<br/>(both cut to floodplain + 50 m)"]
    UF --> M
    FP --> M
    M --> S["Skeleton, joins of facing ends,<br/>culvert links from Test A"]
    S --> RV["Rivers: physics mask wider than 8 m,<br/>plus OSM river areas refined on the DEM;<br/>one centreline per river"]
    RV --> OG["Snapped OSM waterways burned in"]
    OG --> RE["Reaches: chained, smoothed, simplified;<br/>width, depth, bends, roadside"]
    RE --> CL["Cleaning: components under 50 m,<br/>dangling reaches under 15 m"]
    CL --> SD["Stream or drain: hand-set prior,<br/>smoothed along the network"]
    H --> X["Crossing candidates: Test A, Test B,<br/>gaps, bed bumps, road crossings"]
    S --> X
    X --> SC["Scorer: p_structure, p_bridge;<br/>recorded structures matched or added"]
    SD --> LK["Candidate links between pieces"]
    SC --> OUT["network.gpkg: channels, crossings, links,<br/>rivers, floodplain, repairs, residual_ponds;<br/>channel_prob.tif; network.json"]
    LK --> OUT
```

The logic, in order:

1. **Read** the DEM, DSM and roads for the window.
2. **Terrain features** (`features.feature_stack`, on the GPU), in metres, so independent of cell size:
   - relief from median high-passes at 5, 11 and 21 m;
   - white and black top-hats at 11, 21 and 41 m: raised and incised features narrower than the scale;
   - Hessian ridge and valley measures at σ = 2 and 4 m;
   - openness over 20 m.
3. **Hydrology** (CPU):
   - least-cost breaching of depressions (paths up to 100 m; each breach path is kept, since it is the raw material
     for crossings);
   - depressions by priority flood;
   - D8 upstream area on the breached DEM.
4. **Physics channel map** (`channels.channel_mask`). A cell is channel at one of two scales:
   - **narrow:** valley measure (σ 2 m) at least 0.03, and black top-hat (11 m) at least 0.15 m;
   - **wide:** valley measure (σ 4 m) at least 0.015, black top-hat (21 m) at least 0.3 m, and black top-hat (11 m)
     at least 0.1 m.

   On slopes over 10 %, a cell also needs 1,000 m² of upstream area. Fragments under 30 m², or with less than 25 m
   of centreline, are dropped. **Because of these top-hat scales, the physics map sees incised features up to about
   20 m across.** A wide, flat river bed is not "narrow and incised", so only the low-flow channels within it are
   mapped.
5. **Floodplain restriction** (`floodplain.floodplain_mask`):
   - height above drainage as a relative elevation model (REM); drainage is the wide channels plus the cells with
     large upstream area;
   - the floodplain is the land up to 10 m above drainage;
   - channels, the U-Net's channels and crossings are all kept only within the floodplain plus 50 m.

   Hill-country channels outside it are out of scope by design.
6. **U-Net** (`ml.channel_predict`, `unet_v2`, held-out model):
   - **Inputs:** 23 bands: the 17 terrain features, REM, upstream area, breach depth, depression depth,
     DSM − DEM, and the distance to any road, track or way.
   - **Training:** on council channel lines (labels v3).
   - **Output:** a channel probability per 1 m cell, thresholded at 0.8. Fragments under 30 cells are dropped.
   - **Filter (ML-3c):** a cell is kept only if it is "sharp" (its probability exceeds the mean in a ring 5–8 m
     around it by at least 0.15) and building cover within 50 m is at most 5 %. This drops smudged flow paths across braid
     plains, and urban areas.
   - **Merge:** the kept cells are joined (union) to the physics map. A reach mostly on U-Net-only cells is marked
     `channel_source = ml`.
7. **Skeleton and joins** (`drains.build_drain_network`):
   - a hysteresis mask: weaker channel cells are kept where they connect to strong ones;
   - skeleton, with spurs pruned;
   - facing channel ends joined: a "continuity" gap if the bed does not rise, otherwise a culvert gap.

   Accepted Test A paths (barrier at least 0.3 m high) are burned in as culvert links, so the network continues
   through them.
8. **Rivers.**
   - River polygons come from the physics mask (`river_mask: physics`, since 27 Oct; the U-Net's wider mask made
     hundreds of false river polygons): cells where the channel is at least 8 m wide, grown back to the channel
     edge, at least 500 m².
   - **OSM guidance** (`guidance`) adds OSM river areas, refined on the DEM. Each area takes a local water level and
     extends over the connected cells within 0.5 m of it, out to 15 m beyond.
   - OSM river, stream, canal and drain lines are snapped onto the bed: a least-cost path in a corridor of
     30 / 20 / 20 / 15 m. A line is used only if it lands on a bed, and it is then burned into the skeleton.
   - Inside the rivers, the skeleton is replaced by one centreline per river, and tributary ends are reconnected to
     it.
9. **Reaches** (`network.build_reaches`):
   - **Building:** the skeleton becomes a graph; edges are chained through junctions along the straightest path.
     Each reach is smoothed with its ends fixed, then simplified.
   - **`width_m`** = the median, along the centreline, of twice the distance to the edge of the merged channel
     mask. So a width is only ever as wide as the channel mask, which stops at about 20 m (step 4) or at the
     U-Net's channel.
   - **`incision_m`** = the median black top-hat (11 or 21 m).
   - **Other features:** bendiness, straight share, roadside share, and a river flag.
10. **Cleaning** (`network.clean_reaches`):
    - drops components under 50 m in total;
    - drops dangling reaches under 15 m with a free end;
    - keeps reaches through culvert links.
11. **Stream or drain** (`network.stream_prior`): a hand-set logistic score.
    - Towards stream: sinuous, wide, long.
    - Towards drain: straight, roadside.
    - Reaches in rivers are at least 0.95.

    The score is smoothed along the network (`smooth_on_graph`), and the reach is `stream` when it reaches 0.5. **No
    learned model sets this class.**
12. **Crossing candidates** (`products.crossings`, `crossings`). There are several sources:
    - **Test B:** breach paths that cut a raised feature and dam a depression.
    - **Test A:** a gap-bridging path from a channel end across a raised feature.
    - **On the network:** culvert gaps and bumps in the bed profile along drains.
    - **With roads:** a road crossing a drain, and drains ending on both sides of a road.

    The candidates are then processed:
    - Both the merged and the physics-only networks are searched, so a gap the U-Net closes keeps its evidence.
      Candidates within 8 m are merged.
    - Each gets a deck height from the DSM, a vegetation share and a road distance.
    - Each gets a rule-based `tier` (bridge / high / medium / low).
    - Candidates are kept only within 10 m of a channel (or from Test A or B), and on the floodplain.
13. **Crossing scorer** (`ml.apply.score_run`, `scorer_waves12_c3`, gradient boosting):
    - **`p_structure`:** a ranking score, not a calibrated probability.
    - **`p_bridge`:** bridge rather than culvert.
    - **Recorded structures:** council or asset structures are matched within a few metres. A recorded structure with
      no candidate is added (`tier = recorded`, p = 1).
14. **Conditioned hydrology pass** (`conditioning.run`):
    - the network is burned 0.25 m below the local bed, and culvert links are set to the bed interpolated between
      their ends;
    - the result is filled and routed;
    - the ponds the network still fails to drain are reported (`residual_ponds`, `pond_outlets`).

    In production (`rasters: none`), the conditioned DEM itself is not written.
15. **Stored for B and A** (`c_outputs`):
    - `channel_prob.tif`: the U-Net probability, uint8;
    - the `links` layer: candidate links from each dangling end to up to two other pieces within 30 m, plus near
      meetings between lines. Each link carries its rise above the higher end, its drop, the U-Net probability along
      it, a road crossing, the best crossing tier within 10 m, and its anchors.

## 4. Stage B: clean-up per tile (`cleanup.clean_tile`)

Stage B reads stage C's `channels`, `links`, `rivers` and `floodplain`, and OSM's lakes, tidal flats and coastline.
It writes `network_b.gpkg` beside them; stage C's files are left unchanged.

1. **Links accepted by probability** (`judge_links`), accepted at `keep_p` 0.5:
   - **A link across a barrier** (it crosses a road, or climbs more than 0.3 m) with a crossing candidate on it: the
     candidate's `p_structure` (or its tier's value: high 0.8, medium 0.5, low 0.2).
   - **Any other link:** `p_evidence × p_barrier × p_rise`, where:
     - p_evidence = 1 − (1 − U-Net mean)(1 − exp(−length / 10 m)), so short gaps are likely the same channel;
     - p_barrier = 0.05 for a road without a candidate;
     - p_rise = exp(−rise / 0.3 m).

   Links are chosen shortest first: one per dangling end, and none that would close a loop.
2. **Minor drains removed** (`minor`, `peel`):
   - A drain is minor when its width is under 1.5 m or its depth under 0.3 m. It must not be a river or an OSM
     river, stream or canal; a council class is never used for size.
   - Removal starts at the network's ends and works inwards, so a minor drain that carries a larger channel stays.
   - Reaches at the tile edge stay, so stage A can see the neighbour.
3. **Fragments removed:** pieces under 100 m that drain nowhere (no tile edge, river, lake, tidal flat, coastline
   or floodplain limit). Longer isolated pieces stay, flagged.

Every removal is kept in `rejected` with its reason.

## 5. Stage A: per catchment (`routed_network.run_catchment`, version 4)

```mermaid
flowchart TD
    T["Stage B reaches of the catchment's tiles<br/>(catchment + 1 km), clipped to tile cores"] --> EV["Evidence per reach:<br/>channel presence model, threshold 0.0072"]
    O["OSM waterways + council lines"] --> MP["Mapped lines in 400 m pieces,<br/>each redrawn on 1 m (20 m corridor)"]
    CAT["MfE catchment"] --> RF["Catchment from the LiDAR:<br/>exit, extension below MHWS, cells draining to it"]
    EV --> Z5
    MP --> Z5["5 m conditioned DEM:<br/>reaches burned by evidence, mapped lines 5 m,<br/>probable crossings cut to bed level;<br/>min of 1 m cells; breached"]
    RF --> Z5
    Z5 --> RT["One outlet; routing (pyflwdir)"]
    RT --> SG["Segments where upstream area is at least 0.5 ha"]
    SG --> PR["Kept where evidence lies within 6 m;<br/>heads trimmed to where evidence starts"]
    PR --> RD["Redrawn on 1 m: least-cost path<br/>in a 10 m corridor"]
    RD --> CF["Split into channel (evidence)<br/>or flow path (no evidence)"]
    CF --> AD["Mapped lines more than 6 m from the network: added"]
    AD --> DT["Detected reaches not followed: added,<br/>joined by least-cost path (p at least 0.5)"]
    DT --> CS["Classes consistent downstream"]
    CS --> CPd["Channel product: smoothing;<br/>width, depth; bed, bank, hydro-flattening"]
    CPd --> XR["Road crossings: nearest candidate within 25 m<br/>or needs_structure"]
    XR --> ST["Structures layer"]
```

The logic, in order (stage A's settings are in `routed_network.DEFAULTS`, `catchment_refine.DEFAULTS` and
`channel_product.DEFAULTS`; `network_v2` sets the presence model and a 1 km overlap):

1. **Assemble.** All stage B reaches of the catchment's tiles are clipped to each tile's core and kept within the
   catchment plus 1 km.
   - **Each reach's evidence:** the channel presence model's probability. This is a gradient-boosting model of "this
     reach is on a council or OSM line", from its width, depth, length, bends, slope, roadside share, U-Net
     probability and physics or U-Net source.
   - **The threshold:** the model's own, 0.0072. It was calibrated on only 19 matching reviewed reaches (2 Nov), and
     almost every reach passes it. The stricter 0.258 halved Ashley 655's network and lost its first-order channels;
     Matt chose the lenient one (23 Nov).
2. **Mapped lines** (`mapped_lines`, `refine`):
   - OSM river, stream, canal, drain and ditch lines, plus the council channel lines, are cut into pieces of at most
     400 m.
   - Each piece is redrawn as the least-cost path between its ends through a 20 m corridor, over the 1 m cost
     surface of step 7.
   - The class comes from the OSM tag or the council class (river / stream / drain).
3. **The catchment** (`catchment_refine.refine`; or the reconciled polygon, `catchment_final`, when there is one):
   - **The window:** MfE's polygon plus 1.5 km, on the 5 m conditioned DEM of step 4. Holes enclosed by data are
     filled, then the window is breached.
   - **The exit:** where the main OSM waterway leaves MfE's polygon.
   - **The extension:** from the exit, down the routed flow, until the ground within 25 m is 2 m below the reference
     level (the median of MfE's boundary within 100 m of the exit, about MHWS). It also stops at flat water, at a
     confluence with another river, or after 1 km.
   - **The catchment:** every cell of the window whose flow reaches the end of that path.
   - **Guards:** MfE's polygon is kept if it is under 0.5 km², if the area changes by more than 30 %, or if the
     overlap (intersection over union) falls below 0.7.
4. **5 m conditioned DEM** (`coarse_dem`), tile by tile from the 1 m DEM:
   - The 1 m surface is lowered along stage B reaches by 2 m × their evidence, and along mapped lines by 5 m.
   - Each probable crossing (`p_structure` at least 0.5, or a recorded structure) is cut to the lower bed at its two
     ends, along its cutline. The cutline is rebuilt across the nearest road for point candidates.
   - Each 5 m cell takes the lowest 1 m cell in it.
   - Outside the catchment is NoData (and, with MfE's polygon, the sea and tidal flats as well).
   - Depressions are breached by least cost, up to 200 m.

   This is `dem_routed.tif`.
5. **One outlet and routing** (`choose_outlet`, `route`): the outlet is the end of the extension (step 3). Otherwise
   it is the main OSM waterway's exit, else the coastal mouth with the most upstream area. Routing is done with that
   cell as the only outlet (pyflwdir).
6. **Segments and how far up** (`segments`, `prune_heads`, `trim_head`):
   - routed segments between confluences, where upstream area is at least 0.5 ha;
   - a point on a segment has evidence when a mapped line, or a detected reach at or above the threshold, lies
     within 6 m;
   - segments with evidence along less than half their length are removed from the heads downwards;
   - each remaining head is trimmed to where its evidence starts.
7. **Redrawn on the 1 m data** (`snap_nodes`, `refine`, `cost_window`):
   - **Ends:** each segment end moves to the cheapest cell within 5 m; shared ends move together.
   - **Path:** each segment is redrawn as the least-cost path through a 10 m corridor around the 5 m line, simplified
     at 0.5 m.
   - **Cost per 1 m cell:** 1 + 9 (1 − p) + 5 × min(relz / 0.5 m, 1).
     - p = the larger of the U-Net probability and a detected or mapped line's evidence;
     - relz = the height above the lowest cell within 11 m.
   - **Fallback:** where the cost cannot be built, or an end falls outside the corridor, the 5 m line is kept with
     only its ends moved.
8. **Channel or flow path** (`evidence_runs`):
   - each redrawn segment is split into runs with and without evidence (runs under 20 m are merged into their
     neighbours);
   - runs with evidence become channels;
   - runs without evidence become `flow path`, kept only to carry the network to the outlet.

   A channel's class is decided by a vote of what runs along it within 6 m:
   - an OSM tag (river / stream / canal or drain), else an OSM river area;
   - else the stage B class (stage C's stream or drain);
   - otherwise `stream`.
9. **Mapped lines added:** every stretch of a mapped line more than 6 m from the network for at least 20 m is added
   as a line of its own (`channel_source` osm or council). This is the additive rule: a mapped line is never
   removed.
10. **Detected channels added and joined:**
    - **Which reaches:** stage B reaches with evidence at or above the threshold, inside the catchment, that the
      network does not already follow (less than half their length within 6 m of it).
    - **Grouping:** touching reaches form a group; groups under 20 m in total are left out.
    - **Joining:** from the group's end nearest the network (the lowest, when equally near), a least-cost path to
      the network is tried, at most 60 m (`join_path`).
      - The path's probability is p_evidence × p_barrier × p_rise, as in stage B.
      - Where the path crosses a road, the crossing's p_structure is used.
    - **If it joins** (at least 0.5): the path is added as a `flow path` (source `join`), and every reach of the
      group is added with its stage B class (source `detected`).
11. **Classes made consistent downstream** (`classes_v3`): a channel is at least the highest class that flows into
    it, directly or through flow paths.
12. **The channel product** (8 Dec; `channel_product`):
    - **Smoothing:** each line is smoothed between fixed points (its ends, and where another line joins). A point
      may move at most 0.5 m freely, or up to 1 m where the bed is no higher.
    - **`width_m`, `depth_m`:**
      - **From stage B** (`width_source = stage B`): the length-weighted width of the stage B reaches within 3 m,
        when they cover at least half the line.
      - **Otherwise from cross-sections** of the 1 m DEM every 20 m, 15 m either side (`width_source =
        cross-sections`). The width is between the points where the profile has risen halfway to the lower bank, so
        it can never exceed 30 m.
    - **`upa_m2`:** the largest upstream area along the line.
    - **Bed, bank and hydro-flattening:** from 1 m cross-sections every 5 m, 15 m either side, widened ×3 (up to
      150 m) when the section is flat to its ends or has no bank. The fields are:
      - `bed_elevation`: the section minimum;
      - `bank_height_m`: where the profile stops rising (less than 0.05 m over 3 m);
      - `bank_elevation` = bed + the median bank height;
      - `hydroflattened`: at least half of at least 3 sections flat (within 0.02 m) over 20 m;
      - `bed_estimate_method`, `confidence`.

      A hydro-flattened reach takes the flat surface's width where the width found otherwise is narrower
      (`width_source = flat water surface`).
13. **Road crossings** (`network_crossings`): wherever the network meets a road, the nearest crossing candidate
    within 25 m (its `p_structure`, tier, distance), or `needs_structure` when there is none.
14. **Structures layer** (`structures_layer.structures`): one row per crossing.
    - **Cutline:** the candidate's cutline, or one rebuilt across the road.
    - **Class:** bridge / recorded / culvert / unknown.
    - **Confidence:** p_structure.
    - **Inverts** up and down; **crest elevation**; **barrier height and length**.
    - **Width, class and upstream area** from the network line.
    - **Evidence; id:** a hash of the location.
15. **Written** (`catchments/<name>/`):
    - `network_a.gpkg` layers: `channels`, `channels_raw`, `mapped`, `mapped_raw`, `cross_sections`, `pruned`,
      `crossings`, `joins`, `outlet`, `catchment`, `outlet_path`, `catchment_lidar`, `structures`;
    - `dem_routed.tif` (5 m);
    - `stage_a.json`;
    - a copy of each tile's channels in `<runs>/<tile>/network_a.gpkg`.

## 6. Reconciliation of neighbouring catchments (`scripts/reconcile_catchments.py`)

Pass 1 runs stage A on each catchment independently. Pass 2 reconciles them, with the same result whatever the
order:

1. **Merge:** catchments whose outlet lies inside another's pass 1 catchment merge, and the largest keeps the
   identity. For example, 8680 is an MfE "catchment" lying on 4383's estuary flats.
2. **Contested ground** goes to the group whose MfE polygon holds it, else to the larger group.
3. **Unclaimed ground** is in an MfE polygon but claimed by no LiDAR catchment. It is reported and left for the
   neighbour it drains to; with `--unclaimed mfe` it goes back to its MfE owner.

With `--write-back`, each kept catchment gets `catchment_final` and `outlet_final`, and stage A is run on it again.
Step 3 of stage A then uses that polygon unchanged.

## 7. Where each output attribute comes from (`channels` layer)

| Field | Set in | From |
|---|---|---|
| geometry | A7 / A9 / A10, then A12 | 1 m least-cost path (routed or mapped) or stage C skeleton (detected), smoothed |
| `channel_source` | A8–A10 | routed, flow path, osm, council, detected, join |
| `class_v2`, `class_source` | A8, A11 | OSM tag or area > stage B class (C11's hand-set prior) > default `stream` (rare); then downstream rule |
| `upa_m2`, `strahler` | A5, A12 | routing on the 5 m DEM |
| `evidence_share` | A6 | share of the routed segment with evidence within 6 m |
| `width_m`, `depth_m`, `width_source` | A12 | stage B reach width (C9: twice the distance to the mask edge), else 1 m cross-sections (±15 m), else the flat water surface |
| `bed_elevation`, `bed_start`, `bed_end` | A12 | 1 m cross-section minima every 5 m |
| `bank_elevation`, `bank_height_m` | A12 | first point where the profile stops rising, either side |
| `hydroflattened`, `flat_width_m` | A12 | flat sections (within 0.02 m over 20 m) |
| `bed_estimate_method`, `confidence`, `xs_n`, `xs_valid` | A12 | the cross-sections |

## 8. The 9 December review, traced to the chain

The figures are from the `*_cp` runs of 8 Dec (stage A with the channel product). They were measured with a
diagnostic script on the workstation (`~/terrain/diag_net.py`). The production-set reruns of 9 Dec
(`sh12_v2cp`, `ashley_655_v2cp`; section 10) give the same picture:

| | SH12 | Ashley 655 |
|---|---|---|
| Short two-vertex fragments with a free end | 576 | 548 |
| Near-duplicate pairs | 35 (2.74 km) | 74 (5.69 km) |
| River widths, median / max | 15.2 / 22 m | 6.8 / 15 m |

### 8.1 Short two-node fragments joined at one end only

| | SH12 | Ashley 655 | 4383 |
|---|---|---|---|
| Pieces under 30 m with only two vertices and a free end | 536 | 548 | 3,945 |
| of which `detected` (stage B reaches, A10) | 336 | 333 | 2,351 |
| Median length | 2.2 m | 2.0 m | 2.3 m |

Almost all come from step A10. Every reach of a joined detected group is added, including stage B stubs only 1–4 m
long. Two possible sources of these stubs, both still to be checked:
- stage A's clipping of reaches to tile cores (A1);
- junction stubs that stage C's cleaning (C10) keeps, because they lie between junctions rather than dangling.

No step removes short dangling pieces after stage A's additions.

### 8.2 The same channel twice

Pairs of lines within 4 m of each other over at least 20 m and half the shorter line's length (ends aside):

| Sources of the pair | SH12 | Ashley 655 | 4383 |
|---|---|---|---|
| detected + routed | 6 pairs, 0.26 km | 35, 1.73 km | 100, 3.69 km |
| osm + osm | 12, 1.98 km | 6, 1.46 km | 23, 4.21 km |
| routed + routed | 10, 0.26 km | 10, 0.44 km | 46, 1.44 km |
| council + osm | – | 6, 1.37 km | – |
| others | 2, 0.07 km | 17, 0.69 km | 45, 1.85 km |

The causes, by step:
- **A9 and A10 decide by distance.** A mapped line is added where it is more than 6 m from the network; a detected
  reach is added where less than half of it is within 6 m. So a line 4–10 m from a routed line can be added beside
  it, and the additive rule then keeps both.
- **The 5 m and 1 m versions of a channel can differ.** The routed line comes from the 5 m DEM and is redrawn within
  10 m. The detected line is stage C's 1 m skeleton. They can settle on different banks, beds or braids.
- **Mapped sources are not reconciled with each other.** At Ashley, council and OSM lines of the same drain are both
  kept. Pairs of OSM lines also overlap (osm + osm); why is still to be checked.
- **Two routed segments** can be pulled onto the same 1 m channel by the redrawing.

In every case, the step that would decide "this is the same channel" is missing.

### 8.3 Lines off the centreline

The routed lines' positions are not 5 m cells. Their topology and the 10 m corridor come from the 5 m DEM, and the
path itself is a least-cost path on the 1 m cost surface (A7). But the cost surface has no notion of a centreline:
- **The U-Net probability** is broad and smooth across a channel.
- **The bed term** treats everything within 0.5 m of the local low as nearly equally cheap.
- **On a wide or flat bed** the cost is nearly uniform, so the path takes the shortest route. It cuts across bends
  and keeps to the inside of curves.
- **Where the cost cannot be built,** the 5 m line is kept.

The smoothing (A12) then only moves lines by up to 1 m. A centreline step would use the channel's own extent: the
medial axis of the bank-to-bank or water polygon, from the 1 m cross-sections, the refined OSM river area, or a water
mask from imagery.

### 8.4 4383: the catchment's lower end cut off on the north side

The 4383 run used the reconciled polygon (`catchment.source = reconciled`). That polygon comes from the LiDAR
catchments of 4383 and 8680 (A3, section 6). A3 keeps only the cells whose 5 m flow reaches **the end of the outlet
path**. In pyflwdir, every cell beside NoData (open water, the sea beyond the LiDAR) is an outlet of its own. So
ground on the estuary flats that drains straight to the water, rather than through the main channel's outlet cell,
is left out. The reconciliation then leaves it unclaimed (section 6, rule 3).

This is the likely cause, not yet confirmed. The check is the `catchment_lidar` layer, and the reconciliation's
`unclaimed` layer, at that spot. If it is right, the fix is in the definition: below MHWS, a catchment should take
the ground that drains to its estuary, not just to one cell.

### 8.5 Widths

Widths of reaches classed river, in metres:

| | SH12 | Ashley 655 | 4383 |
|---|---|---|---|
| Cross-sections: median / max | 17 / 20 | 6.8 / 15 | 14 / 22.5 |
| Stage B: median / max | 14 / 21.1 | 5.4 / 11.1 | 10.8 / 21.8 |
| Flat water surface: median / max | – | – | 39 / 91 |

The cause is structural:
- **Stage C's width** is twice the distance to the edge of the channel mask (C9). That mask is built from top-hats
  at 11 and 21 m and from a U-Net trained on council lines (C4, C6), so it sees channels up to about 20 m. In a
  braided river it sees the individual braids: Ashley's 6 m at fid 3932.
- **Stage A's cross-sections** reach 15 m either side, so they cannot measure more than 30 m.
- **Only hydro-flattened reaches** get the water surface's width, through the fix of 8 Dec.
- **OSM's river areas** are used to place rivers (C8), but never for their width.

Nothing in the chain checks a width against the size of the catchment. Chang et al. (2024, *Water Resources
Research*, doi:10.1029/2023WR036733) predict width and depth from catchment predictors (drainage area and others)
with machine learning: R² up to 0.75 for width, against 0.45 for regional power laws. Even a power law in upstream
area (w = aA^b), with `upa_m2` already on every reach, would flag a 6 m width on Ashley's lower reach as impossible.
Such a check could limit a LiDAR width, or replace it, together with the OSM river area or an imagery water or
gravel extent for the active bed.

### 8.6 Classes and bank heights

- **River class.** A reach is a `river` only from OSM: a river tag, or lying in a river area. Classes then pass
  downstream, so every reach below a river is a river.
- **Stream or drain.** Elsewhere, an evidence-backed piece is a `stream` unless a vote says drain. The vote comes
  from an OSM drain or canal tag, or from the stage B class, and that class is stage C's hand-set sinuosity prior
  (C11). The default `stream` itself is rare (0.9 km at SH12, 0.6 km at Ashley): the stage B vote decides almost
  every class, and it is biased towards stream. At SH12 it gives 91.1 km stream against 1.8 km drain; at Ashley
  203.4 km against 38.4 km. Detected reaches added in A10 take the same class. C11's prior rises with bends and
  width and falls with straightness and road frontage, and the graph smoothing pulls a reach that drains feed
  towards stream. That is why plains drains and flow paths often come out as streams. (Corrected 9 Dec: this
  section first blamed the default.)
- **Presence model.** It ranks reaches, but with the threshold at 0.0072 it removes almost nothing (A1).
- **Bank height.** The bank is the first point either side where the profile stops rising (A12). In a braided bed,
  that point is the edge of a bar or a low-flow channel, not the bed's bank: hence the 0.2 m median bank height of
  Ashley's river reaches.

## 9. What is learned and what is hand-set

| Decision | How |
|---|---|
| Channel or not, per 1 m cell | Physics rules (C4) OR U-Net `unet_v2` at 0.8 with the sharpness and urban filter (C6) |
| River extent | Physics mask at least 8 m wide, plus OSM river areas refined on the DEM (C8) |
| Stream or drain (stage C) | Hand-set logistic prior (C11) |
| Crossing candidates | Physics tests and road rules (C12); ranked by the scorer `scorer_waves12_c3` (C13) |
| Gap joins (B and A) | Hand-set probability: evidence × barrier × rise, accepted at 0.5 |
| Minor drains, fragments | Hand-set: under 1.5 m wide or 0.3 m deep; pieces under 100 m |
| Detected reach is a channel | Channel presence model; threshold 0.0072 (almost everything passes) |
| How far up a channel goes | Evidence within 6 m over half the segment (A6) |
| Catchment and outlet | OSM main waterway + LiDAR routing on the 5 m DEM, with guards (A3) |
| Width, depth | Mask distance (C9) or cross-sections ±15 m (A12); no physical check |
| River class | OSM tags and areas only |

## 10. Runs and model sets (why SH12 and Ashley were on older stage C runs)

| Runs folder | Date | Tiles | Model set | Differs from `network_v2` by |
|---|---|---|---|---|
| `runs_c` | 23 Oct | SH12 (8) | `c_proto`, before `river_mask: physics` | rivers from the U-Net's wider mask; the older scorer `scorer_waves12_ml3c` |
| `runs_c2` | 28 and 30 Oct | SH12 (8) and the Ashley tiles (9) | `c_proto` | only the older scorer (`scorer_waves12_ml3c`), and two later bug fixes |
| `runs_c3` | 31 Oct – 2 Nov | the 569 training tiles | `c_proto` | as `runs_c2` |
| `runs_v2` | 3 Dec | 4383 and 8680 (21) | `network_v2` | – |
| `runs_v2` | 9 Dec | SH12 and Ashley 655 (15) | `network_v2` | – (rerun for this review) |

`network_v2` was defined on 23 Nov, after the review of SH12 and Ashley 655. It is `c_proto`'s stage C with the
retrained crossing scorer, plus the settings for stages B and A, so the channel detection is the same as `runs_c2`'s.
Those two sites were therefore not rerun. The SH12 runs of 8 Dec (`sh12_base`, `sh12_cp`) read `runs_c` by mistake,
where the reviewed SH12 runs since 28 Oct (`sh12_v2` to `sh12_v4`) read `runs_c2`. Since `runs_c` is from before
`river_mask: physics`, its rivers come from the U-Net's wider mask.

Both sites were rerun with `network_v2` through stages C, B and A on 9 Dec (`catchments/sh12_v2cp`,
`catchments/ashley_655_v2cp`, branch code):

| | Network | Crossings | Structures | SH12 main culvert |
|---|---|---|---|---|
| SH12, `sh12_v2cp` | 196.5 km | 84 | 67 | crossed 0.9 m from it, p 0.67 |
| against `sh12_v4` (`runs_c2`, 3 Dec) | 198.4 km | 86 | 69 | |
| against `sh12_cp` (`runs_c`, 8 Dec) | 191.6 km | 64 | 54 | |
| Ashley 655, `ashley_655_v2cp` | 463.2 km | 436 (74 needing a structure) | | |
| against `ashley_655_cp` (8 Dec) | 463.1 km | the same | | |

The production set changes little: the detection is the same as before, and the problems in section 8 are the same.
