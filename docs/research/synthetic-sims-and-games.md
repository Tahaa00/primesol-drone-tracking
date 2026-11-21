# Simulators and games for synthetic drone footage (2026-11-21)

Goal: video of small quadcopters seen from the ground, with exact boxes and stable IDs, including partial hiding behind trees. Hardware: laptop with an RTX 3050 Ti (4 GB).

Sources: Gemini via agy (broad search) and a Claude web check on the official pages. Each fact was checked against its repo, LICENSE file or store page. ✱ marks a point where Gemini was corrected; UNVERIFIED marks a claim that was not checked.

## Simulators and tools

| Name | Licence | 4 GB OK? | Drone seen from the ground? | Auto labels | Notes |
|---|---|---|---|---|---|
| Blender (bpy, EEVEE/Cycles) | GPL (the tool); our scripts and outputs are ours | yes | yes, scripted | object index / mask pass → boxes and IDs | Already installed (5.2). Prototype in `synth3d/`. |
| BlenderProc | GPL-3.0 | likely (Cycles has a CPU fallback) | yes | segmentation, COCO | Windows support unclear. |
| Kubric | Apache-2.0 | unclear | yes, but only generic objects | yes | Documented route is Docker. |
| Project AirSim (IAMAI) | MIT | unclear | yes | segmentation | Maintained; prebuilt environments in its Releases. |
| Colosseum (AirSim fork) | MIT | unclear | yes | yes | Repo archived Jul 2026; you must build it with UE yourself. |
| CARLA | MIT code, CC-BY assets | no (16 GB recommended) | no drones | cars and people only | Skip. |
| Isaac Sim + Replicator | NVIDIA terms | no (16 GB in the 6.x docs) | yes, if you build the scene | yes | Skip. |
| Unity Perception | Apache-2.0 | unclear | yes, if you build the scene | yes | Discontinued (README). |
| Flightmare | MIT | unclear | unclear | unclear | Inactive since 2020. |

## Games

None of them export labels on their own. Only modding hooks could produce boxes.

- **Drone racing sims:** Liftoff, DRL Simulator, Uncrashed and VelociDrone have spectator or replay cameras, but give video only. Prices quoted by Gemini are UNVERIFIED.
- **GTA V with Script Hook V mods:** Rockstar tolerates single-player, non-commercial mods. No clause on dataset use was found, so treat it as a legal risk.
- **Arma 3, Garry's Mod and Teardown:** Gemini says a scripting API can project 3D boxes onto the screen. UNVERIFIED.
- **Microsoft Flight Simulator, DCS and Squad:** small quadcopters need add-ons, and there is no label export. Squad's anti-cheat blocks hooks.

## Datasets with ground views

- **SynDroneVision:** WACV 2025 synthetic drone dataset made with UE5 + Colosseum. It has 140,038 images at 2560x1489 under CC BY 4.0 (zenodo.org/records/13360116). The images total about 900 GB on DLR servers; Zenodo hosts only the 39 MB of labels. ✱ Gemini presented it as a quick 1-hour download; at ~900 GB it is not, and the page does not say "ground-level".
- **Sim2Air** (github.com/larics/synthetic-UAV, RA-L 2022): synthetic UAV images with YOLO labels. ✱ No LICENSE file, and Blender is not mentioned (Gemini claimed GPLv3 and Blender).
- **Real sets** (non-commercial research use): Anti-UAV (github.com/ZhaoJ9014/Anti-UAV), DUT Anti-UAV, Drone-vs-Bird. UNVERIFIED in this pass.

## Cheap fix for our 2D generator

Monocular depth (Depth Anything) blurs thin twigs, so drones vanish completely where they should be only partly hidden. A better approach:
1. Build a soft foreground matte of trees and buildings against the sky for each photo (sky colour key plus guided filter; BiRefNet or ViTMatte would also do it but need a download).
2. Composite the drone between the sky and that foreground layer.
3. Take the box from the visible part: drone alpha × (1 − foreground alpha).

## Blender assets (checked on official pages, nothing downloaded)

| Source | Licence | Useful for us | Route |
|---|---|---|---|
| Poly Haven | CC0 | About 20 tree models (pine_tree_01, fir_tree_01, island_tree_01–03…). Dusk, sunset and overcast HDRIs (kiara_9_dusk, aarfontein_dusk, evening_road_01; "puresky" variants have no ground) | Free API without a key (api.polyhaven.com), but it needs a unique User-Agent. The terms ban scraping, so fetch a few files by hand or ask Poly Haven first |
| ambientCG | CC0 | Textures and materials (grass, bark) | API v2 (`/full_json`) |
| Sketchfab | CC BY 4.0 for the models below; none CC0 | Quadcopter: Annelida (65.7k tris) and GTKima (low-poly, 5.5k tris) | Download needs a free account (OAuth); credit in the dataset README |
| BlenderKit | "Royalty Free" or CC0 per asset | Mixed | Account + add-on; terms for public datasets unclear |
| Quaternius, Kenney | CC0 | Stylised nature packs, no drones | Manual |
| Sapling Tree Gen | GPL-3.0+ (renders are ours) | Procedural trees | An extension since Blender 4.1; 5.2 support is unclear |

Decision: no CC0 drone model exists, so we build our own drone meshes in code (`synth3d/drone_model.py`; mavic, fpv and hex variants), which makes them CC0 by construction. Trees and skies would come from Poly Haven (CC0) once the download is approved.

### Poly Haven download details (API checked live)
- Endpoints: `/assets?t=hdris|models`, `/info/{id}`, `/files/{id}`. No key is needed. Send a unique User-Agent such as `primesol-synth/0.1`; blocking clients without one has been announced.
- HDRI file URL: `hdri.2k.exr.url`. Measured example: a 2k EXR is 6.5 MB.
- Model files are under `gltf|blend|fbx.{res}`, with an `include` map of textures that must sit next to the main file. One tree can be 50 to several hundred MB, because its 8k bark texture alone is 313 MB. Take the **1k glTF** and check `size` before downloading.

## Phone-camera realism (parameters for the render/compose pass)

Ranges come from general camera knowledge unless a source is named.

| Effect | Typical range | How to simulate |
|---|---|---|
| Motion blur | Daylight phone shutter 1/500–1/2000 s, so under 1 px for most drones; props show as a faint disc. 1/60 s gives 5–30 px streaks | Average 8–16 sub-frames over the shutter time |
| Rolling shutter | 5–30 ms readout from top to bottom | Shift row y by v·(y/H)·T_readout |
| Compression | Phone 1080p at 10–50 Mbps | Re-encode after compositing with x264, CRF 23–30. Objects under 20 px smear into the macroblock grid |
| Sensor noise | Poisson-Gaussian, var = λ_shot·x + λ_read. Measured on a Xiaomi sensor at ISO 800–3200: λ_shot 2.4e-3, λ_read 1.8e-5 (arXiv 2504.12204); scale down for daylight ISO 50–200 | Apply in linear space before tone-mapping |
| Lens/ISP blur | Effective sigma 0.8–1.5 px on tiny objects | Gaussian PSF |
| Sharpening halo | Unsharp mask, radius 1–3 px, amount 0.3–1.0 | Gives a bright or dark ring against the sky |
| Auto-exposure | Sky near clipping (0.85–1.0); a dark drone becomes a silhouette | −1 to −2 EV, highlight roll-off, gamma 2.2 |

Kubric simulates neither codec artefacts nor motion blur (arXiv 2203.03570). No camera-ISP noise library with a verified licence was found.

## Recommendation (one day)

1. Fix the 2D generator with the sky matte. This is in progress.
2. Use Blender 3D clips (`synth3d/`) for physically correct partial hiding.
3. Try Project AirSim's prebuilt binaries only if they run on 4 GB. Skip games for labelled data, but they are fine for demo b-roll.
