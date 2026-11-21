# Open-source assets and videos for the synthetic drone generator (2026-11-21)

Scope: everything except code and techniques (those are in the `oss-scan` note). Already covered elsewhere, not repeated: AirSim, CARLA, Isaac, SynDroneVision, Sim2Air (`synthetic-sims-and-games.md`).
Method: Gemini via agy (gemini-4-argon-high, 3 runs, web search on) did the broad search; Claude then checked licences, sizes and routes on GitHub, Hugging Face, Zenodo and Poly Haven APIs.
Legend: **verified** = read on the primary page or API today. ✱ = Gemini was wrong, corrected here. UNVERIFIED = not checked. Nothing was downloaded.

Hardware assumption: laptop with an RTX 3050 Ti (4 GB), Windows, Blender 5.2.

## Use now: top 8

| # | What | Why | Licence | Download size |
|---|---|---|---|---|
| 1 | **PX4 `x500_base` quadcopter** (PX4-gazebo-models) | Real quadcopter with rotors; Collada + STL, imports straight into Blender | BSD-3-Clause (verified; model LICENSE: Rudis Laboratories) | about 25 MB (`NXP-HGD-CF.dae` 22.4 MB, 2 propeller STL 0.5 MB each, 2 small DAE) |
| 2 | **Crazyflie `cf2.dae`** (gym-pybullet-drones) and **Bitcraze crazyflie-simulation** meshes | Tiny, clean second drone shape for variety | MIT (verified, both repos) | 0.5 MB (cf2.dae) |
| 3 | **Poly Haven HDRIs** (998 listed by the API) | Real sky and horizon for the background and lighting | CC0 (verified on polyhaven.com/license) | 1K-2K about 2-8 MB each (size range UNVERIFIED, from Gemini) |
| 4 | **Halmstad drone dataset** | Ground view, visible + thermal, 650 videos, per-frame boxes for drone/bird/airplane/helicopter | CC0 (verified, repo LICENSE) | UNVERIFIED (README says "free to download"; raw video size not stated) |
| 5 | **DUT Anti-UAV** | Ground view RGB, 20 tracking sequences with per-frame boxes plus 10k detection images | Apache-2.0 (verified, repo) | about 10 GB UNVERIFIED (Google Drive / Baidu / OneDrive links in README) |
| 6 | **Anti-UAV300** | Biggest ground-view tracking set (RGB + IR pairs, presence flag when the drone leaves the frame, which matches our re-entry test) | MIT (verified, code repo; dataset terms not separately stated) | UNVERIFIED (Google Drive / Baidu) |
| 7 | **Sapling Tree Gen** (Blender extension) + **Poly Haven tree models** | Trees to occlude the drone; Sapling makes trees in under a second on CPU | Sapling: GPL-3.0-or-later per Gemini, UNVERIFIED; Poly Haven: CC0 (verified) | Sapling about 36 KB (UNVERIFIED); Poly Haven 5-150 MB per model (UNVERIFIED) |
| 8 | **Cranfield synthetic drone dataset: sample images only** | See how others render drones for ground-view transfer (tested on MAV-VID) | CC-BY-4.0 (verified on the Hugging Face card) | full set 53.8 GB (verified); look at 1-2 files, not all |

Not in the top 8 on purpose: Infinigen (does not run natively on Windows, see below), Pexels and Pixabay clips (terms block ML use).

## 1. Open 3D drone models

Verified by reading repo licences and listing mesh files with `gh api`. "No account" = plain git/ZIP/raw download.

| Name | Licence | Format | Poly count | No account? | Size | Notes |
|---|---|---|---|---|---|---|
| PX4 `x500_base` and `x500` (PX4/PX4-gazebo-models) | BSD-3-Clause (verified) | DAE, STL | UNVERIFIED | yes | about 25 MB | Best fit. `x500` only wraps `x500_base`. Repo has other models (omnicopter, px4vision, quadtailsitter). Repo pushed 2026-10-04. |
| ArduPilot `iris_with_standoffs` (ardupilot_gazebo) | LGPL-3.0 (verified at repo level) | DAE | UNVERIFIED | yes | UNVERIFIED | Also `iris_with_gimbal`, `zephyr` (plane). |
| PX4-SITL_gazebo-classic `iris`, `solo` | GitHub reports no licence; Gemini claimed Apache-2.0 ✱ not found at the repo root | STL, DAE (`iris.stl` 4.0 MB) | UNVERIFIED | yes | about 4.7 MB (iris) | Treat as licence UNVERIFIED before use. |
| Crazyflie `cf2.dae` (gym-pybullet-drones) | MIT (verified) | DAE ✱ (Gemini said OBJ; it is DAE, 0.53 MB) | UNVERIFIED | yes | 0.5 MB | Nano drone, very small in frame. |
| Bitcraze crazyflie-simulation | MIT (verified) | folders `blender_files`, `collada_files`, `stl_files` | about 1,970 vertices per Gemini, UNVERIFIED | yes | UNVERIFIED | Has a `.blend`. |
| OSRF gazebo_models `quadrotor`, `parrot_bebop_2` | CC-BY 3.0 (repo LICENSE verified; requires attribution) | DAE | UNVERIFIED | yes | UNVERIFIED | Repo not updated since 2024-07. Per-model licence may differ. |
| Hector quadrotor (TU Darmstadt) | GitHub: NOASSERTION; BSD claimed by Gemini, UNVERIFIED | blend, DAE, STL | UNVERIFIED | yes | small | Old (2024-04). |
| ETH ASL rotors_simulator (Hummingbird, Pelican) | GitHub: no licence detected; Apache-2.0 claimed ✱ not found | DAE, STL | UNVERIFIED | yes | UNVERIFIED | Old (2024-07). Check before use. |
| nabeelyousfi/blender-quadcopter, ajfrist/BasicDrone | MIT (verified) | blend (BasicDrone also STL) | UNVERIFIED | yes | small | Hobby quality, last push 2019 and 2026-03. |
| NASA Ingenuity, Dragonfly (science.nasa.gov) | public domain / NASA guidelines, UNVERIFIED | GLB / STL | UNVERIFIED | yes | 1.9 MB / 94.8 MB (Gemini, UNVERIFIED) | Not quadcopter-shaped for a ground drone, low value. |
| Wikimedia "Generative Drone Design" | CC-BY 4.0 per Gemini, UNVERIFIED | STL | UNVERIFIED | yes | 29.7 MB (Gemini) | 3D-print style body. |
| Printables 718022 (2.5-inch FPV frame) | CC0 per Gemini, UNVERIFIED | STL | UNVERIFIED | yes (UNVERIFIED) | UNVERIFIED | Frame only. |
| Innerscene `fpv-racing-drone.glb` | claimed CC0 | GLB | - | - | - | ✱ The URL returned 404. Drop it. |
| Poly Haven, ambientCG, Kenney, Quaternius, OpenGameArt | CC0 | - | - | - | - | **No drone model.** Poly Haven API: 522 models, none is a drone (checked by name and tags). Others: Gemini only, UNVERIFIED. |
| Sketchfab CC0/CC-BY drones | per model | GLB | varies | **no, account needed** (Gemini, UNVERIFIED) | - | Excluded by the no-account rule. |
| Project AirSim / Colosseum assets | MIT code (see sims note) | UE assets | - | - | large | Need Unreal. Not useful for Blender. |

Takeaway: the PX4 x500 is the best open, permissively licensed mesh. Variety can come from x500, Iris, Crazyflie and the procedural meshes already in `synth3d/`. For a CC0 model with proper textures we found nothing.

## 2. World modelling

| Name | Licence | Produces | Windows + Blender 5.x | Resources | Size |
|---|---|---|---|---|---|
| **Infinigen** (princeton-vl) | BSD-3-Clause (verified) | Procedural nature: terrain, trees, rocks, clouds, weather, plus ground truth (boxes, masks, depth, flow) | **No for full scenes.** Official table: Terrain (CPU) = Windows "no", WSL2 "experimental"; Minimal Install (objects/materials only) = Windows "experimental". Pins its own Blender build. | Hello-World docs: about 10 min and 16 GB RAM for one scene, `use_gpu=False`. 4 GB VRAM and 32-64 GB claims were Gemini, UNVERIFIED. | repo about 160 MB (verified `size` field); full install 10-15 GB UNVERIFIED |
| Infinigen pre-generated data | per the Infinigen data site, UNVERIFIED | rendered scenes | n/a | docs: up to about 30 GB per scene with all annotations | choose channels |
| Sapling Tree Gen (Blender extension) | GPL-3.0-or-later per Gemini, UNVERIFIED | trees with leaves and wind | Gemini says native 5.x extension, UNVERIFIED | CPU | about 36 KB (UNVERIFIED) |
| tree-gen (friggog) | GPL-3.0 (verified) | Weber-Penn trees | Blender 2.8-3.x era, 5.2 UNVERIFIED | CPU | small |
| improved-sapling (abpy) | GPL-2.0 ✱ (Gemini said GPL-3.0), last push 2023-01 | trees | old, UNVERIFIED | CPU | small |
| ez-tree (dgreenheck) | MIT (verified, pushed 2026-07) | web tree editor, exports GLB | browser, GLB imports into Blender | trivial | small |
| Modular Tree | GPL-3.0 (verified), last push 2024-09 | node-based trees | needs compiled binary, 5.2 UNVERIFIED | CPU | 15-25 MB (UNVERIFIED) |
| OpenScatter | GPL-3.0 (verified) but **repo archived** | geometry-node scattering | UNVERIFIED | UNVERIFIED | small |
| engon (polygoniq) | GPL-3.0 (verified); the paid botaniq assets are proprietary | asset browser | UNVERIFIED | - | - |
| A.N.T.Landscape | GPL-2.0-or-later per Gemini, UNVERIFIED | terrain meshes | extension, UNVERIFIED | CPU | about 96 KB |
| BlenderGIS | GPL-3.0 (verified, last push 2025-12) | real DEM terrain and OSM | 5.2 UNVERIFIED | CPU | small |
| blosm (blender-osm) | GitHub shows no licence; Gemini says GPL-3.0 ✱ not confirmed | OSM cities | 5.2 UNVERIFIED | CPU | UNVERIFIED |
| OSM2World | MIT code, default style CC0-1.0 (both verified) | OSM to OBJ/GLTF city tiles | Java, runs on Windows (UNVERIFIED) | CPU | 20-70 MB (UNVERIFIED) |
| Poly Haven HDRIs / textures / models | CC0 (verified) | sky, ground, trees | native | 2K-4K fine on 4 GB (UNVERIFIED) | 998 HDRIs, 522 models (API count) |
| Blender Nishita Sky node | GPL (Blender) | physical sky | built in | tiny | 0 |
| Copernicus GLO-30, SRTM, AWS terrain tiles | open with attribution per Gemini, UNVERIFIED | height maps | any | tiny | 15-50 MB per tile (UNVERIFIED) |

Infinigen verdict: not for this laptop and OS in the hackathon window. Windows terrain is unsupported and the docs assume 16 GB RAM and a Linux or Mac desktop. If WSL2 works, use it only to produce single trees or rocks and import them into Blender 5.2. Plan for failure.

## 3. Real drone videos and datasets

| Name | Licence (primary page) | Size | Ground view | Labels | Access |
|---|---|---|---|---|---|
| **Halmstad drone dataset** | CC0 (repo LICENSE, verified) | UNVERIFIED | yes (visible + IR, fixed sensors) | per-frame boxes in `.mat` (drone, bird, airplane, helicopter); README points to a pure-Python decoder | GitHub; "free to download" |
| **DUT Anti-UAV** | Apache-2.0 (repo, verified) | about 10 GB UNVERIFIED | yes (RGB) | boxes: 20 tracking sequences + detection images | Google Drive, Baidu, OneDrive |
| **Anti-UAV300 / 410 / 600** | MIT (repo, verified); dataset terms not separately stated | 600 set: a 4th-challenge Zenodo archive exists but is **restricted access** (verified: `access_right: restricted`); other sizes UNVERIFIED | yes, fixed ground camera; 300 = RGB + IR, 410/600 = thermal only (Gemini, UNVERIFIED) | boxes + presence flag per frame | Google Drive, Baidu; Zenodo needs a request |
| **MCL / USC drone dataset** | custom academic notice, UNVERIFIED | 5.63 GB (verified on Hugging Face, ungated) | yes (campus clips per Gemini) | boxes every 15th frame (Gemini) | Hugging Face `uscmcl/MCL_drone_dataset`, direct |
| **Pawelczyk real-world drone detection** (Maciullo) | ✱ GitHub repo has **no licence**; the Hugging Face mirror says MIT | 4.65 GB (verified on the mirror) | yes (YouTube-derived frames, 640x480) | VOC boxes | Hugging Face `pathikg/drone-detection-dataset`, direct. Licence unclear because it derives from YouTube video. |
| **Drone-vs-Bird (WOSDETC)** | repo has no licence file; Gemini cites a data usage agreement, UNVERIFIED | UNVERIFIED | yes | boxes | form / email per Gemini, UNVERIFIED |
| **MAV-VID** | GPL-2.0 per Gemini, UNVERIFIED (Kaggle page blocked our check) | UNVERIFIED | mixed | boxes | Kaggle account |
| **CST-AntiUAV** | repo MIT (verified); data "academic and non-commercial" per Gemini, UNVERIFIED | UNVERIFIED | yes (thermal) | boxes | Google Drive, Baidu |
| **TIB-Net** | no licence (GitHub: NOASSERTION) | UNVERIFIED, about 2,850 frames | yes (fixed camera) | VOC boxes, frames only | Google Drive |
| **MMAUD** | CC-BY-NC-SA per Gemini, UNVERIFIED | ✱ Gemini's Hugging Face link (`ntu-aris/MMAUD-v1`) returns 401. The repo README now points to `Yuan-Shenghai/MMAUD` and says the background-noise set is 5.057 GB. | yes (stereo + LiDAR + radar) | 3D tracks | Hugging Face; the 372 GB figure is UNVERIFIED |
| Det-Fly | MIT (repo, verified) | UNVERIFIED | **no** (air-to-air) | boxes | OneDrive / Baidu |
| ARD-MAV | no licence on repo | UNVERIFIED | **no** (air-to-air) | boxes | Google Drive / Baidu |
| FL-drones (EPFL) | UNVERIFIED | UNVERIFIED | mixed | boxes | request; download reported retired |
| UAVDT | non-commercial per Gemini, UNVERIFIED | about 11-13 GB UNVERIFIED | **no** (drone looks down at cars) | boxes | Google Drive / Baidu |

Notes for judges and for training:
- Several datasets are non-commercial or unlicensed. For a hackathon demo that is probably fine; say so on a slide.
- Baidu links need a Baidu account; prefer sets that have Google Drive or Hugging Face copies.
- For "drone leaves and re-enters the frame", Anti-UAV (presence flag) and Halmstad are the closest real matches.

### CC-licensed clips

| Source | Licence terms | ML use | Access |
|---|---|---|---|
| Wikimedia Commons (drone and UAV categories) | per file: CC0, CC-BY, CC-BY-SA or public domain | allowed under those terms; keep attribution (reading of the licences, not legal advice) | direct, no account |
| Pexels | Pexels licence (not CC) | Gemini quotes terms that forbid AI training use without written permission; I did not re-read the terms page, UNVERIFIED but treat as **do not use** | direct |
| Pixabay | Pixabay Content License | restricted per Gemini, UNVERIFIED; treat as **do not use** | direct |

## 4. Released synthetic-drone projects (visual lessons)

| Name | Licence | Size | What to look at |
|---|---|---|---|
| **Cranfield synthetic drone detection** (repo + Hugging Face) | dataset CC-BY-4.0 (verified); repo has no licence | 53.8 GB, 85,502 images per Gemini | Rendered drones on real backgrounds, tested on real footage. Best visual reference. Ungated, 12 files. |
| **Synthetic-Vision** (SerhanEnsar) | MIT (verified) | about 4 MB repo | Blender bpy script that projects 3D boxes to YOLO labels. Technique, overlaps with `oss-scan`. |
| **numediart generate-synthetic-data** | GitHub: NOASSERTION | about 11 KB | 2D cut-out compositing, same idea as our `synth/`. Paper: ESANN 2021. |
| **DrIFT** (uOttawa) | dataset by agreement form (Gemini, UNVERIFIED); repo has no licence | UNVERIFIED | Real + synthetic domains with sky/tree/ground masks. Needs the form. |
| **SAID (Synthetic Airborne Intruder Dataset)** | ✱ Gemini cited Zenodo 8189165 (CC-BY-4.0, 7.9 GB). That record was **deleted by Zenodo as spam** (HTTP 410). Do not use. | - | - |

## Open questions for the team

1. Which datasets may we show on slides? Non-commercial sets are fine for research, but confirm with the organisers.
2. The Halmstad and DUT Anti-UAV sizes need a real check before anyone downloads. Ask before downloading; nothing was fetched.
3. Check the Sapling extension page and licence before relying on it (GPL is fine for use, but UNVERIFIED here).
