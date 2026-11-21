# 40 · Birds as hard negatives in the 3D forest world

Source: Gemini via agy (brief `briefs/40-gemini-3d-birds.md`, web search: yes), checked by Claude on 2026-11-21.
✱ = corrected after checking. UNVERIFIED = not checked at the primary source.

## Goal
Put birds in the same frames as drones, so we can measure false alarms on birds while real drones are visible ("bird-as-drone FP/min" next to drone recall).

## Assets (CC0/CC-BY, no login)
| Asset | Licence | Checked | Use |
|---|---|---|---|
| Mesh2Motion `mesh2motion-assets` (github.com/Mesh2Motion/mesh2motion-assets): `3d-models/model-bird.blend`, `rigs/rig-bird.blend`, animations `animation-bird-flap/glide/take-off/land.blend`, variants `rig-variations/bird-eagle.blend`, `bird-seagull.blend` | CC0-1.0 | ✔ GitHub licence API + file tree | **First choice**: flap + glide cycles, raptor and gull shapes |
| Poly by Google "Cliffswallow" (poly.pizza/m/5dl4UWhvuTW) | CC-BY 3.0 | ✔ page | static swallow mesh; needs a rig |
| ✱ Quaternius "Pigeon"/"Birb" on poly.pizza | — | ✘ URLs 404, no bird pack on quaternius.com | dropped |
| ✱ poly.pizza gull `ee7ad6b3-…` | — | ✘ 404 | dropped |
| Sketchfab Nestaeric birds (raven, swallow, gull) | CC-BY 4.0 (UNVERIFIED) | needs login | skipped (login rule) |
| Three.js Parrot/Flamingo/Stork | CC BY-NC-SA | — | **not allowed** (non-commercial) |

Fallback without assets: a procedural bird of 24–80 triangles (body + 2-segment wing with a wrist hinge, flap by shape keys). At 3–30 px only the silhouette and its flapping (line ↔ V/M shape) are visible.

## Flight parameters (for the bird module; sources per Gemini, UNVERIFIED in detail)
| Type | Span m | Speed m/s | Wingbeat Hz | Style | Height above ground m |
|---|---|---|---|---|---|
| Crow/rook | 0.84–1.0 | 12–16 | 3.5–4.3 | steady flapping, short glides | 10–120 |
| Pigeon | 0.63–0.80 | 14–20 | 4.8–6.5 | fast, straight | 5–100 |
| Gull | 0.95–1.2 | 11–15 | 3.1–4.2 | flapping + long glides | 20–200 |
| Buzzard | 1.13–1.28 | 9.5–13.5 circling | 0 soaring (3 in bursts) | thermal circles r 15–40 m | 30–300 |
| Swallow/swift | 0.32–0.44 | 9–19 | 7–10.5 | erratic, banking | 5–150 |
| Starling flock | 0.37–0.42 | 10–16 | 9.5–11.5 | flock of 10–200 | 15–150 |
| Small songbird | 0.23–0.28 | 9.5–13.5 | 14–18 bursts | bounding (flap, fold, arc) | 2–50 |
Main source cited: Bruderer et al. 2010, Ibis 152:272–291 (flight speeds of 138 species, radar).

## Flocks
Boids still exist in Blender: the Blender 5.3 manual still documents "Boids" particle physics (✔ docs.blender.org). For training data we prefer a **pre-baked NumPy boids loop** in Python: we get exact 3D positions per bird per frame, so boxes and occlusion come from the same projection as the drones. Starting values (StarDisplay, Hildenbrandt et al. 2010, UNVERIFIED): speed 11 m/s (7–17), 7 nearest neighbours, separation 4 m, alignment 6–10 m, cohesion 15–25 m, weak pull towards a waypoint so the flock stays in view.

## What the drone-vs-bird literature says (UNVERIFIED in detail)
- Birds are the main source of false alarms for small-drone detectors, especially below ~25 px (Drone-vs-Bird / WOSDETC challenge reports, Coluccia et al. 2021, 2024).
- Halmstad dataset (Svanström et al. 2021, CC0 per our earlier check) puts birds next to drones on purpose, so false alarms can be measured.
- Motion separates them: wingbeats make the silhouette change at 3–15 Hz, while drones stay rigid. Multi-frame cues and tracker filters cut bird false alarms.
- Synthetic birds must go through the same camera pipeline (blur, noise, compression) as the drones, or the detector learns a shortcut.
- Labelling practice: either only `drone` labelled (birds = background, WOSDETC), or `drone` + `bird` labelled (Halmstad).

## Our decision (proposal)
- Always **write bird boxes** in the labels (class `bird`, own pass_index → exact ID pass); it costs nothing.
- Train either 1-class (birds as unlabelled background) or 2-class (`drone`, `bird` thrown away at runtime), and compare them on the same test clips. Metric: false alarms on birds per minute, plus drone recall in frames that contain birds.
- Cap labelled birds at ~10 per frame; bigger flocks only as background.

## Sources
- github.com/Mesh2Motion/mesh2motion-assets (CC0-1.0, checked 2026-11-21)
- poly.pizza/m/5dl4UWhvuTW (CC-BY 3.0, checked)
- docs.blender.org/manual/en/latest/physics/particles/emitter/physics/boids.html (5.3 manual, checked)
- Bruderer et al. 2010, Ibis 152(2):272–291; Hildenbrandt et al. 2010, Behav. Ecol. 21(6):1349–1359; Coluccia et al. 2021 Sensors 21(8):2824; Svanström et al. 2021 arXiv:2012.01166 (not re-checked)
