# Synthetic 3D drone shots

Render directed drone paths against a fixed village. Labels follow visible
pixels through drone crossings, house occlusion, foliage, and frame exits.

## Build and render

Use Blender 5.2, Python with PyYAML, and FFmpeg with libx264 and the
`drawtext` filter. The asset root is set with `--assets-root` or
`SYNTH3D_ASSETS`. Blender is found on PATH, or via `--blender` or `BLENDER`.

```sh
blender -b --python-exit-code 1 --python synth3d/build_base_scene.py -- --assets-root /path/to/assets --out synth3d/scenes/base_village.blend
python -m synth3d.shot synth3d/shots/crossing.yaml --out runs/synth3d/shots/crossing
python -m synth3d.shot synth3d/shots/crossing.yaml --preview --frames 11 --res 640x360 --out runs/synth3d/smoke3
```

The builder packs the scene assets, writes `base_village.objects.json`, and
leaves both generated files ignored. It imports the Quaternius FBX houses and
Poly Haven vegetation available in the asset root, uses the noon grass HDRI
and grass-path textures, and generates procedural geometry where assets are
missing. Without an asset root it can build the village procedurally and
substitute meshes for the x500 and Crazyflie. The rendered model is recorded in
the clip metadata. The village has two cameras at 1.6 m with 60° horizontal
field of view. The scene and mesh cache are shared across shots in one run.
The launcher builds the default village on first use. Rebuild explicitly when
changing its asset pack.

The village packs use CC0.
[Quaternius Ultimate Buildings Pack](https://quaternius.com/packs/ultimatetexturedbuildings.html) ·
[Poly Haven asset license](https://polyhaven.com/license).
The PX4 x500 assets are BSD-3-Clause and the Crazyflie 2 mesh uses the
gym-pybullet-drones MIT license. Those meshes are loaded from the supplied asset
root and retain their upstream license requirements.

## Direct a shot

An empty YAML uses the shot defaults below. Set `drones: 4` to generate
four tracks, or list drones to direct them individually. Waypoints use `at` in seconds and one move.

| Move | Meaning |
| --- | --- |
| `pos: left_edge`, `left`, `center`, `right`, `right_edge` | Horizontal screen position at the prior screen height |
| `pos: [0.3, 0.2]` | Normalized screen position measured from the top left. `{x: 0.3, y: 0.2}` also works |
| `behind: house_2` / `through_tree: tree_1` | Aim through the named object and place the drone beyond it |
| `exit: right` / `enter: right` | Move beyond or inside the selected edge. Also accepts `left` and `top` |
| `cross_in_front_of: 1` / `cross_behind: 1` | Match drone 1's screen position at `at`, with nearer or farther depth |

`dist_m` is distance along the camera's forward axis. `alt_m` gives world
height for ordinary positions and side moves. A waypoint can use `speed` in
m/s to infer arrival time when `at` is omitted, or to cap the spline tangent
when `at` is present. Cross references require an explicit time and cannot
form cycles. Named occluder aim points and sizes come from the scene JSON.

The default render is 1920×1080 EEVEE at 16 samples. `--res WxH` and
`--samples N` override that. `--frames N` samples across the whole timeline
and writes the result at the shot's FPS. `--preview` uses 640×360 Workbench by
default and draws boxes in the preview images and strip. Multiple YAML files
using the same scene can share a single Blender invocation and contact sheet.
On the Windows smoke machine, run one Blender process at a time.

Repeat `--set a.b=c` to override YAML in argument order. Values use YAML
syntax, including lists and mappings. List indices start at zero. For example,
`--set drones=4 --set drones.0.path=orbit --set rain.intensity=0.5` affects
the first of four drones. A list-index override requires that item to exist.
The legacy `camera: cam_street`, top-level `fps` and `seconds`, and a plain list
of distractor names are still accepted.

### Shot factors

`done` means implemented. `stub` fields are accepted, validated, and listed in
`conditions.json` under `factor_status` with the value `"stub"`.
`env` and `env_applied` record lighting requests and effective settings.
When installed, the world environment handler applies its own presets.
The stand-in uses its existing lighting by default and falls back to a
procedural sky when the requested HDRI is unavailable. Workbench uses studio
lighting and skips motion blur, so evaluate lighting and blur in a full render.

| YAML field | Default | Status / behavior |
| --- | --- | --- |
| `scene` | `base_village` | done · scene basename |
| `seed` | `1` | done · repeatable factor sampling |
| `engine` | `EEVEE` | done · EEVEE or CYCLES |
| `scenario` | inferred from paths | done · metadata label |
| `drones` | `1` | done · positive count or list |
| `look` | `different` | done · seeded model order, or `same` to clone the first specified model with shared base appearance |
| `drones[].id` | one-based list position | done · positive, unique |
| `drones[].model` / `airframe` | first `x500`, then seeded model order | done · x500, cf2, mavic, fpv, hex |
| `drones[].colour` / `color` | model materials | done · optional RGB channels in 0–1 |
| `drones[].colour_variation` / `color_variation` | `0` | done · seeded RGB channel jitter in 0–1 |
| `drones[].wingspan_m` / `size` | nominal model size | done · in metres |
| `drones[].size_variation` | `0` | done · seeded fractional wingspan jitter |
| `drones[].speed` | path timing | done · m/s for named moves, or the default speed for explicit waypoints. A slow named move can continue past the end of the shot |
| `drones[].path` | `crossing` | done · waypoint list or crossing, behind_hut, through_crown, exit_reenter, hover, orbit |
| `drones[].start_time` | `0` | done · seconds until the drone appears. Waypoint times are relative to this start |
| `path[].at` | first waypoint at `0`, later points infer from speed | done · seconds |
| `path[].pos` | choose one move per waypoint | done · screen coordinates or position name |
| `path[].behind`, `through_tree` | unset | done · manifest IDs |
| `path[].exit`, `enter` | unset | done · left, right or top |
| `path[].cross_in_front_of`, `cross_behind` | unset | done · peer drone ID |
| `path[].dist_m` | 20 m initially, then prior depth or move-derived depth | done · camera forward distance |
| `path[].alt_m` | from the move's screen aim | done · world altitude |
| `path[].speed` | drone speed if set | done · m/s, infers timing or caps spline tangents |
| `distractors.birds.count` | `0` | done · flapping low-poly birds |
| `distractors.birds.species` | `pigeon` | done · sparrow, pigeon, gull |
| `distractors.birds.size` | species wingspan | done · metres |
| `distractors.birds.flock` | `false` | done · common flight path with offsets when true |
| `distractors.birds.path` | `random` | done · seeded random, crossing, hover, orbit, or waypoints |
| `distractors.flying` | `[]` | done · list of flying object groups |
| `distractors.flying[].kind` | `leaf` | done · leaf or plastic_bag |
| `distractors.flying[].count` | `1` | done |
| `distractors.flying[].size` | 0.085 m leaf, 0.34 m bag | done |
| `distractors.flying[].path` | `random` | done · same options as birds |
| `distractors.legacy` | `[]` | done · list of bird, aircraft, insect |
| `env.preset` | inherit scene, noon when overriding lighting | done · world presets from `world/env_presets.yaml` |
| `env.time_of_day` | from preset | done · alias for the preset name, with explicit `env.preset` taking precedence |
| `env.sky` | `auto` | done · auto uses the preset sky or HDRI when HDRI settings are supplied. `procedural` is an alias for `nishita`. |
| `env.hdri_name` | from preset | done |
| `env.hdri_strength` | from preset | done |
| `env.hdri_rotation_deg` | `0` | done · degrees |
| `env.sun_elevation_deg` / `sun_elev` | from preset | done · degrees |
| `env.sun_azimuth_deg` | from preset | done · degrees |
| `env.sun_strength` | from preset | done |
| `env.sun_color` | from preset | done · RGB |
| `env.sun_angle_deg` | from preset | done |
| `env.sun_from_hdri` | from preset | done · world backend derives the sun direction from the HDRI when enabled |
| `env.clouds` | from preset | World backend, 0–1. Village render verification pending. |
| `env.fog` / `env.haze` | from preset | done · 0–1 scaled to a fog density of 0–0.05. Fog visible in the village EEVEE smoke. |
| `env.fog_density` | from preset | done · 0–0.05, overrides the normalized fog fields. Rendered at 0.02 via `env.fog`. |
| `env.rain` / `env.rain_intensity` | from preset | done · 0–1 streak intensity. Streaks visible in the village EEVEE smoke. |
| `env.wind` / `env.tree_sway` / `env.wind_sway_deg` | from preset | World backend, sway amplitude in degrees. Village render verification pending. |
| `env.wind_freq_hz` | `0.4` | World backend, sway frequency in Hz. |
| `env.exposure` | `0` | done · exposure stops, added to camera hazard exposure |
| `rain.intensity` | `0` | stub · 0–1. Scalar shorthand such as `rain: 0.5` is accepted |
| `rain.streak_length` | `12` | stub · pixels |
| `obstacles.toggle` | `{}` | done · map of manifest IDs to true/false |
| `obstacles.add` | `[]` | done · enable existing manifest geometry by ID. An explicit toggle wins. IDs without a scene mesh are logged as stubs |
| `obstacles.extra` | `[]` | done · list of new procedural occluders |
| `obstacles.extra[].id` | `extra_1`, etc. | done |
| `obstacles.extra[].kind` | `pole` | done · pole, power_line, tree |
| `obstacles.extra[].x`, `.y` | `0`, `15` | done · world metres |
| `obstacles.extra[].height` | 5 m pole or tree, 7 m line | done |
| `hazards.shake` | `0` | done · seeded angular shake amplitude in degrees |
| `hazards.motion_blur` | `true` | done in full renders, stub in Workbench when enabled |
| `hazards.shutter` | `0.45` | done in full renders ? fraction of a frame |
| `camera.lens_dirt` (`hazards.lens_dirt`) | `0` | done · Seeded smudges in 0–1, visible in the village EEVEE smoke. `lens_occlusion` measures box coverage by dirt at 80% opacity or more. |
| `camera.lens_drops` (`hazards.lens_rain_drops`) | `0` | done · Seeded refractive droplets in 0–1 with slight screen-space drift, visible in the village EEVEE smoke. |
| `hazards.exposure` | `0` | done · exposure stops |
| `hazards.noise` | `0` | done · seeded RGB noise strength in 0–1 |
| `camera.rolling_shutter` (`hazards.rolling_shutter`) | `false` | done · Row-by-row RGB and visible-mask warp. Label shifts verified in tests. The six-frame village smoke produced subpixel drone motion during readout. |
| `camera.readout_ms` | `20` | done · Top-to-bottom rolling-shutter readout in milliseconds. |
| `camera.spot` | `cam_street` | done · manifest ID |
| `camera.fov` | manifest horizontal FoV | done · degrees |
| `camera.height` | manifest camera Z | done · world metres |
| `camera.pan`, `camera.tilt` | `0`, `0` | done · total angular travel in degrees. Paths use the base camera pose |
| `camera.resolution` | `1920x1080`, or `640x360` for preview | done · `WxH` or `[W, H]`, superseded by `--res` |
| `camera.fps` / top-level `fps` | `24` | done |
| `camera.duration` / top-level `seconds` | `4` | done · seconds |

Distractors can occlude drones in the ID pass. Only drones receive MOT and
YOLO annotations. `conditions.json` includes the distractor roster and
resolved drone appearance and waypoints.

Use the sweep wrapper for all nine count/rain combinations, or run one variant:

```sh
sh synth3d/shots/sweep_example.sh --preview --frames 3
python -m synth3d.shot synth3d/shots/sweep_example.yaml --set drones=2 --set rain=0.5 --preview --frames 3 --out runs/synth3d/sweep-smoke
```

For a prebuilt world, point `--scene-dir` at the folder containing the named
`.blend` and `world_manifest.json`. The shot planner reads camera poses and
object bounds from the manifest, including `_crown` and `_trunk` tree names.

The flat preset runner uses the same village and renderer. Numeric pairs are
ranges and enum lists are choices. A mapping can weight `path_mode` or
`model`. The `distractors` key takes a list or a mapping of independent
per-clip probabilities. Repeat `--set` to override keys in the YAML.

```sh
blender -b --python-exit-code 1 --python synth3d/make_scene.py -- --preset synth3d/presets/demo3d.yaml --out runs/synth3d/preset --set 'path_mode=cross' --set 'size_px=[18,28]'
```

## Dataset output

- `clips/<name>/frames/NNNNNN.jpg`, `clip.mp4`, and one-based MOT rows in
  `gt.txt`. The nine MOT columns end in `1,1,1`. Frames keep their raw RGB.
- `clips/<name>/visibility.csv` contains `frame,id,visible_frac,in_frame_frac`
  for each track at each frame. `conditions.json` includes the scenario,
  per-track visible fraction statistics, and fully hidden frame intervals with
  the measured frontmost occluder. `setup_s` covers scene loading and clip
  setup. `s_per_frame` covers RGB and mask rendering. First-frame warm-up,
  steady frame time, optional base build, and postprocessing are reported
  separately.
- `clips/<name>/preview/`, `clips/<name>/strip.jpg`, and
  `contact_sheet.jpg` show the track ID and visible fraction.
- `yolo/images/` and `yolo/labels/` hold class-0 samples at frames 1, 6, 11,
  and so on, with a matching `yolo/data.yaml`.

The instantaneous EEVEE ID render uses depth-tested mask materials that share
the beauty materials' foliage cutout. The solo silhouette render includes
only the current drone at the same pixel scale, even when it projects outside
the image. Visible pixels divided by the full solo silhouette determine
whether to emit a box at the 0.30 threshold. The in-frame fraction measures
how much of the solo silhouette fits inside the image.

RGB motion blur uses Blender's centered shutter, so a fast drone's blur trail
can extend beyond its instantaneous label. Workbench previews simplify
lighting and foliage materials, while their labels still come from the EEVEE
ID render. The two rasterizers can disagree on coverage at subpixel edges.
Propellers use fixed blade geometry. Through-tree visibility depends on the
camera and exact path through the foliage.
