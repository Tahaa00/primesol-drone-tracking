# synth3d - true-3D synthetic drone clip (proof of concept)
Headless Blender 5.2 scene: procedural trees (trunk, thin branches, leaf cards), dusk sky, 2 quadcopters.
Occlusion is real geometry, so drones are hidden by branches/leaves exactly where the 3D depth says.
Run: `blender -b -P make_scene.py -- --out DIR --seed N [--frames 150 --start 1 --samples 16]`
Output in DIR: images/%06d.jpg (RGB, EEVEE), gt.txt (MOT), gt_visibility.csv, clip.mp4 (ffmpeg), timing.txt.
GT: Workbench flat-colour mask pass (trees hide drones) -> visible bbox; boxes with visible/in-frame area < 15 % are skipped.
The "full" mask (trees hidden) gives the denominator for visible_frac.
Strip with boxes: `python make_strip.py DIR [f1 f2 f3 f4]` -> DIR/strip.jpg (needs cv2).
Camera: 24 mm, ground-level, ~14-24 deg up, drift + jitter. Drone 1 passes behind tree 2; drone 2 leaves right and returns.
Drone meshes: `drone_model.py` (procedural, own work, CC0; kinds mavic / fpv / hex). Check sheet: `blender -b -P render_drone_turntable.py -- --out DIR`.
`blender` must be on PATH (or call it by its full path); no path is stored in the scripts.
Limits: flat-shaded leaf cards, static propellers in the clip, no motion blur, runtime ~3 s/frame (see timing.txt).
