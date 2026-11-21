"""True-3D synthetic drone clip (proof of concept).

Run:  blender -b -P make_scene.py -- --out DIR --seed N [--frames 150] [--start 1] [--samples 16]
Occlusion is physical: trees are real geometry in front of the drones, the
ground-truth mask is a flat-colour Workbench render of the same scene.
"""
import bpy, bmesh, sys, os, math, random, time, subprocess, shutil, argparse
import numpy as np
from mathutils import Vector, Matrix, Euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drone_model import build_drone

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--frames", type=int, default=150)
ap.add_argument("--start", type=int, default=1)
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--keep-masks", action="store_true")
A = ap.parse_args(argv)

W, H, FPS = 1920, 1080, 30
NFR_TOTAL = 150
rng = random.Random(A.seed)
scene = bpy.context.scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


# ---------------------------------------------------------------- helpers
def make_mat(name, color, rough=0.7, alpha=1.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
        m.surface_render_method = 'BLENDED'
    return m


def obj_from_bm(name, bm, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    scene.collection.objects.link(o)
    return o


def mark(bm, start, idx):
    bm.faces.ensure_lookup_table()
    for f in bm.faces[start:]:
        f.material_index = idx


def add_seg(bm, p0, p1, r0, r1, sides=5):
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return
    M = Matrix.Translation((p0 + p1) / 2) @ Vector((0, 0, 1)).rotation_difference(d).to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=False, segments=sides, radius1=r0, radius2=r1, depth=L, matrix=M)


def rand_unit():
    while True:
        v = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
        if 0.01 < v.length <= 1:
            return v.normalized()


def add_leaf_cluster(bm, c, radius, n, cw=0.10, ch=0.17):
    for _ in range(n):
        p = c + rand_unit() * radius * rng.random() ** 0.5
        u = rand_unit()
        v = u.cross(rand_unit())
        if v.length < 1e-3:
            continue
        v.normalize()
        vs = [bm.verts.new(p + u * cw * s1 + v * ch * s2) for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        try:
            bm.faces.new(vs)
        except ValueError:
            pass


def build_tree(name, base, height, leaf_scale, bark_mat, leaf_mat):
    bb, bl = bmesh.new(), bmesh.new()
    up = Vector((0, 0, 1))

    def branch(p, d, L, r0, level):
        segs = 4 if level < 3 else 2
        pos, dirn = p.copy(), d.copy()
        node_ids = sorted(rng.sample(range(1, segs), min(2, segs - 1))) if level < 3 else []
        for i in range(segs):
            dirn = (dirn + Vector((rng.gauss(0, .2), rng.gauss(0, .2), rng.gauss(0, .12)))).normalized()
            seg = L / segs
            ra, rb = r0 * (1 - i / segs * .75), r0 * (1 - (i + 1) / segs * .75)
            end = pos + dirn * seg
            add_seg(bb, pos, end, max(ra, .004), max(rb, .003), 4 if level >= 2 else 5)
            pos = end
            if level < 3 and i in node_ids:
                for _ in range(2 if level < 2 else 3):
                    cd = (dirn * .5 + rand_unit() * .9 + up * .15).normalized()
                    if cd.z < -.15:
                        cd.z = -cd.z * .5
                    branch(pos, cd.normalized(), L * rng.uniform(.5, .65), rb * .7, level + 1)
            if level == 3:
                add_leaf_cluster(bl, pos, .22 * leaf_scale, int(14 * leaf_scale))
        if level >= 2:
            add_leaf_cluster(bl, pos, .30 * leaf_scale, int(18 * leaf_scale))

    # trunk
    pos = Vector(base)
    top = Vector((base[0], base[1], base[2] + height))
    n = 6
    for i in range(n):
        nxt = pos + Vector((rng.gauss(0, .07), rng.gauss(0, .07), height / n))
        add_seg(bb, pos, nxt, .16 * (1 - i / n * .6), .16 * (1 - (i + 1) / n * .6), 6)
        pos = nxt
    # main branches
    nb = 9
    for k in range(nb):
        z = base[2] + height * rng.uniform(.4, .95)
        ang = rng.uniform(0, 2 * math.pi)
        tilt = math.radians(rng.uniform(40, 75))
        d = Vector((math.sin(tilt) * math.cos(ang), math.sin(tilt) * math.sin(ang), math.cos(tilt)))
        branch(Vector((base[0], base[1], z)), d, rng.uniform(2.2, 3.6), .045, 1)
    add_leaf_cluster(bl, pos, .8, 60)
    ob = obj_from_bm(name + "_wood", bb, [bark_mat])
    ol = obj_from_bm(name + "_leaves", bl, [leaf_mat])
    return [ob, ol]


# ---------------------------------------------------------------- scene
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.resolution_percentage = 100
scene.render.fps = FPS
scene.view_settings.view_transform = 'Standard'
scene.view_settings.exposure = 0.0

# world: Nishita dusk sky
sky = bpy.data.worlds.new("sky")
sky.use_nodes = True
nt = sky.node_tree
nt.nodes.clear()
sn = nt.nodes.new("ShaderNodeTexSky")
sn.sky_type = 'MULTIPLE_SCATTERING'
SUN_EL, SUN_AZ = math.radians(4.0), math.radians(-60)
sn.sun_elevation = SUN_EL
sn.sun_rotation = SUN_AZ
sn.altitude = 20
sn.air_density = 1.4
bg = nt.nodes.new("ShaderNodeBackground")
bg.inputs["Strength"].default_value = 0.18
wo = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(sn.outputs[0], bg.inputs["Color"])
nt.links.new(bg.outputs[0], wo.inputs[0])
scene.world = sky

mask_world = bpy.data.worlds.new("maskworld")
mask_world.color = (0, 0, 0)

# warm sun lamp
sd = Vector((math.cos(SUN_EL) * math.sin(SUN_AZ), math.cos(SUN_EL) * math.cos(SUN_AZ), math.sin(SUN_EL)))
ld = bpy.data.lights.new("sun", 'SUN')
ld.energy = 1.6
ld.color = (1.0, .62, .38)
ld.angle = math.radians(1.5)
lo = bpy.data.objects.new("sun", ld)
scene.collection.objects.link(lo)
lo.rotation_euler = (-sd).to_track_quat('-Z', 'Y').to_euler()

# ground
gm = make_mat("ground", (.035, .04, .02), .95)
bm = bmesh.new()
bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=300)
ground = obj_from_bm("ground", bm, [gm])
ground.location = (0, 80, 0)

# trees
bark = make_mat("bark", (.05, .035, .025), .9)
leafmats = [make_mat("leaf%d" % i, c, .8) for i, c in enumerate(
    [(.02, .04, .012), (.03, .05, .012), (.025, .04, .015)])]
TREES = [  # x, y, height, leaf scale
    (-5.5, 8.0, 7.0, 1.3),    # foreground left
    (3.5, 13.0, 8.5, 1.5),    # mid-ground, drone 1 passes behind its crown
    (11.0, 10.0, 6.5, .9),    # foreground right
    (-13.0, 21.0, 9.0, 1.1),  # mid-ground far left
    (-1.0, 26.0, 8.0, 1.0),
]
tree_objs = []
for i, (x, y, h, ls) in enumerate(TREES):
    x += rng.uniform(-.7, .7)
    y += rng.uniform(-.7, .7)
    tree_objs += build_tree("tree%d" % i, (x, y, 0), h * rng.uniform(.95, 1.05), ls, bark, leafmats[i % 3])

# drones
drones = [build_drone("mavic", A.seed + k) for k in range(2)]
for k, (o, c) in enumerate(zip(drones, [(1, 0, 0, 1), (0, 1, 0, 1)]), start=1):
    o.name = "drone%d" % k
    for part in o.children:
        part.color = c
for o in tree_objs + [ground]:
    o.color = (0, 0, 0, 1)

# camera
cam_d = bpy.data.cameras.new("cam")
cam_d.lens = 24
cam_d.clip_end = 600
cam = bpy.data.objects.new("cam", cam_d)
scene.collection.objects.link(cam)
scene.camera = cam
CAM0 = Vector((0, 0, 1.6))
ph = [rng.uniform(0, 6.28) for _ in range(8)]
PITCH0 = rng.uniform(14, 24)
N = NFR_TOTAL + 2
jit = np.zeros((N, 3))
state = np.zeros(3)
nrng = np.random.RandomState(A.seed)
for i in range(N):  # AR(1) jitter, degrees
    state = .55 * state + nrng.normal(0, .07, 3)
    jit[i] = state + nrng.normal(0, .03, 3)


def drone_path(k, t):
    u = t / 5.0
    if k == 0:   # passes behind tree 1 crown
        x = -17 + 38 * u + 1.5 * math.sin(2 * math.pi * u * 2)
        y = 28 + 4 * math.sin(2 * math.pi * u * .8 + 1)
        z = 11.5 + 2 * math.sin(2 * math.pi * u * 1.1 + .5)
    else:        # leaves right edge and returns
        x = -20 + 60 * math.sin(math.pi * u)
        y = 42 + 6 * math.sin(2 * math.pi * u * .7)
        z = 10 + 3 * math.sin(2 * math.pi * u * 1.3 + 2)
    return Vector((x, y, z))


def set_state(fi):
    """fi = 1-based frame index."""
    t = (fi - 1) / FPS
    pitch = PITCH0 + 2.2 * math.sin(.45 * t + ph[0]) + 1.0 * math.sin(1.3 * t + ph[1])
    yaw = 3.5 * math.sin(.33 * t + ph[2]) + 1.2 * math.sin(.9 * t + ph[3])
    roll = .6 * math.sin(.7 * t + ph[4])
    j = jit[fi]
    cam.rotation_euler = Euler((math.radians(90 + pitch + j[0]), math.radians(roll + j[2]),
                                math.radians(yaw + j[1])), 'XYZ')
    cam.location = CAM0 + Vector((.05 * math.sin(.5 * t + ph[5]), .05 * math.sin(.4 * t + ph[6]),
                                  .03 * math.sin(.8 * t)))
    for k, o in enumerate(drones):
        p = drone_path(k, t)
        v = drone_path(k, t + .02) - p
        o.location = p
        o.rotation_euler = Euler((math.radians(8), 0, math.atan2(v.y, v.x) - math.pi / 2), 'XYZ')
    scene.frame_set(fi)


# ---------------------------------------------------------------- render
out = os.path.abspath(A.out)
imgdir = os.path.join(out, "images")
mdir = os.path.join(out, "_masks")
os.makedirs(imgdir, exist_ok=True)
os.makedirs(mdir, exist_ok=True)
frames = list(range(max(A.start, 1), min(A.start + A.frames, NFR_TOTAL + 1)))
if not frames:
    sys.exit("no frames to render: --start must be 1..%d and --frames >= 1" % NFR_TOTAL)

scene.render.engine = 'BLENDER_EEVEE'
try:
    scene.eevee.taa_render_samples = A.samples
    scene.eevee.use_raytracing = False
except Exception as e:
    print("eevee opts", e)
scene.render.image_settings.file_format = 'JPEG'
scene.render.image_settings.quality = 92
t0 = time.time()
for fi in frames:
    set_state(fi)
    scene.render.filepath = os.path.join(imgdir, "%06d.jpg" % fi)
    bpy.ops.render.render(write_still=True)
t_rgb = time.time() - t0

scene.render.engine = 'BLENDER_WORKBENCH'
scene.world = mask_world
sh = scene.display.shading
sh.light, sh.color_type, sh.show_object_outline = 'FLAT', 'OBJECT', False
scene.display.render_aa = 'OFF'
scene.render.filter_size = 0.0
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'


def load_mask(path):
    im = bpy.data.images.load(path)
    a = np.empty(W * H * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    a = a.reshape(H, W, 4)[::-1]  # top-down
    return a[..., 0] > .5, a[..., 1] > .5


gt, vis_rows = [], []
t0 = time.time()
for fi in frames:
    set_state(fi)
    res = {}
    for tag, hide in (("vis", False), ("full", True)):
        for o in tree_objs + [ground]:
            o.hide_render = hide
        p = os.path.join(mdir, "%06d_%s.png" % (fi, tag))
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        r, g = load_mask(p)
        res[tag] = (r & ~g, g & ~r)
        if not A.keep_masks:
            os.remove(p)
    for k in (0, 1):
        vm, fm = res["vis"][k], res["full"][k]
        af, av = int(fm.sum()), int(vm.sum())
        if af < 4 or av == 0:
            continue
        frac = av / af
        ys, xs = np.where(vm)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        vis_rows.append("%d,%d,%.3f,%d,%d" % (fi, k + 1, frac, av, af))
        if frac >= .15:
            gt.append("%d,%d,%d,%d,%d,%d,1,-1,-1,-1" % (fi, k + 1, x0, y0, x1 - x0, y1 - y0))
t_mask = time.time() - t0
for o in tree_objs + [ground]:
    o.hide_render = False

with open(os.path.join(out, "gt.txt"), "w") as f:
    f.write("\n".join(gt) + "\n")
with open(os.path.join(out, "gt_visibility.csv"), "w") as f:
    f.write("frame,id,visible_frac,visible_px,full_px\n" + "\n".join(vis_rows) + "\n")
if not A.keep_masks:
    try:
        os.rmdir(mdir)
    except OSError:
        pass

ff = shutil.which("ffmpeg")
if ff and len(frames) == NFR_TOTAL:
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    os.path.join(imgdir, "%06d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(out, "clip.mp4")])
n = len(frames)
msg = "TIMING rgb %.0f ms/frame, masks %.0f ms/frame, total %.0f ms/frame (%d frames), gt rows %d" % (
    t_rgb / n * 1000, t_mask / n * 1000, (t_rgb + t_mask) / n * 1000, n, len(gt))
print(msg)
with open(os.path.join(out, "timing.txt"), "w") as f:
    f.write(msg + "\n")
