# Scene model for the synthetic generator (spec, 2026-11-21)

**Goal.** Every obstacle in a background photo gets a distance and real measurements. Drones fly random, smooth 3D paths in metres inside the same space. Everything is then composed with one consistent camera.

## Coordinates and camera
- **Photo pixel coordinates.** Values are stored for the photo after the 16:9 cover crop and resize to 1920x1080, which is the same crop `PhotoBG` uses. Store `crop` (x0, y0, w, h in original pixels) so the step can be repeated.
- **Camera.**
  - Horizontal field of view 60°, so `f_px = 960 / tan(30°) ≈ 1663`, and the principal point is (960, 540).
  - Height `h_cam = 1.6` m.
  - Horizon row `y_h = horizon_frac * 1080`, from `synth/photo_horizons.yaml`.
  - Pitch is derived from the horizon: `pitch = atan((540 - y_h) / f_px)`, positive when the camera looks down (horizon above image centre).
- **World frame.** Origin at the camera. X right, Y up, Z forward (horizontal, along the horizon direction), all in metres.
- **Projection** of a world point (X, Y, Z): rotate by the pitch into camera coordinates, then `u = 960 + f*Xc/Zc` and `v = 540 - f*Yc/Zc`.
- **Ground-plane distance** of an image row `y` below the horizon: `Z ≈ h_cam * f_px / (y - y_h)` (small-pitch form; use the exact form via the pitch).

## Scene file: `synth/scene.py`, cached at `<assets>/bg_photo_scene/<stem>_scene.json`
Inputs:
- the photo
- the precomputed depth `<assets>/bg_photo_depth/<stem>.png` (16-bit; 65535 = near, 0 = far)
- `photo_horizons.yaml`
- optionally `synth.matte.foreground_matte` (soft obstacle-vs-sky alpha), if that module exists

```json
{
  "photo": "forest_01.jpg",
  "crop": [x0, y0, w, h],
  "size": [1920, 1080],
  "camera": {"f_px": 1663.0, "cx": 960, "cy": 540, "h_cam": 1.6, "horizon_y": 410.0, "pitch_deg": 4.4},
  "sky_mask": "forest_01_sky.png",
  "dist_map": "forest_01_dist.npy",
  "obstacles": [
    {"id": 1, "type": "tree", "mask": "forest_01_obs01.png", "bbox": [x, y, w, h],
     "dist_m": 42.0, "dist_range_m": [38.0, 47.0], "width_m": 9.5, "height_m": 14.0,
     "base_y": 612, "estimated": false}
  ]
}
```
Field rules:
- **`sky_mask`**: soft 8-bit mask at full frame size; 255 = free sky.
- **`dist_map`**: float16 metric distance per pixel at 960x540 (half resolution); `inf` = sky.
- **Obstacle masks**: 8-bit soft alpha at full frame size, PNG-compressed.
- **Obstacle types**: `tree | building | hill | ground | other`.
- **Splitting**: connected regions of non-sky are split at depth jumps (relative jump over 25 %), not into height bands. Tiny regions under 0.2 % of the frame merge into their neighbour.
- **Metric distance**:
  - Anchor the obstacle's base row with the ground-plane formula.
  - With no visible base (cut by the frame edge or hidden), scale the relative depth from neighbours that have anchored bases, and set `estimated: true`.
  - The relative→metric mapping is fitted per photo from anchored pixels (inverse-depth affine fit). It is also used for `dist_map`.
- **`width_m` / `height_m`** = bbox width / height × dist_m / f_px.
- **Ground**: the region below the horizon that is not a raised obstacle becomes `type: ground`, with distance from the ground-plane formula per row.

Also: `python -m synth.scene --photos DIR [--force] [--sheet]` writes `<stem>_scene_sheet.jpg`, which shows the photo with each obstacle outlined and labelled ("tree 3 · 42 m · 14 m tall") and a horizon line.

## Drone paths: `synth/path3d.py`
- **`Camera`** dataclass loaded from scene["camera"], with `project(P) -> (u, v, Zc)` and `pixel_size(width_m, Zc) = f*width_m/Zc`.
- **`plan_path(scene, rng, n_frames, fps, wingspan_m, speed_mps, mode, target_obstacle=None) -> np.ndarray (n_frames, 3)`**:
  - smooth 3D waypoints joined by a Catmull-Rom or cubic spline, resampled to a constant speed, with acceleration and turn-rate limits
  - Y (height) > 3 m above ground, Z between 15 and 250 m
  - modes:
    - `free`: stays in view at least 85 % of frames, mostly over sky pixels
    - `exit_return`: leaves the frame, then comes back
    - `pass_behind`: crosses behind `target_obstacle` at `Z > dist_m + 3 m`, through a pixel inside the obstacle's mask core, at a height inside its silhouette, and comes back out. Fully hidden for at most 1.5 s; enters and leaves through the obstacle edge, so there are partial-occlusion frames.
- **`choose_pass_behind_target(scene, rng)`**: picks an obstacle with dist 15–200 m and a projected silhouette wide enough to hide a drone (bbox w ≥ 1.5 × drone px at that distance).
- **`topdown_map(scene, paths, out_png)`**: X–Z plot with obstacles as segments at dist_m and width_m, the drone paths coloured by ID, and the camera's view-angle wedge.
- Wingspan is 0.3–0.6 m. Size, on-screen speed, haze and blur all follow from Zc. There is no separate `depth_change` trick.

## Compositor (in `synth/generate.py`, a later step)
- Per pixel: the drone is visible where `drone_alpha * (1 - occluder)`, with `occluder = max over obstacles with dist < drone Z of that obstacle's soft mask` (pixel-level refinement from `dist_map` at edges). Branches over the drone then hide only part of it.
- Parallax, shake, blending, grain and labels as now. The gt rule is unchanged: box from the visible alpha; no box below 0.3 visible (0.15 once labelled).
- `conditions.json` lists, per drone, the hidden intervals and the id of the obstacle that hid it.
