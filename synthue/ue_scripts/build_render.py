"""DroneSynth, Unreal side: plan.json -> level + sequence -> Movie Render Queue (RGB PNG + Object-ID EXR).

Run inside UnrealEditor via -ExecutePythonScript (see synthue/run.py). Environment:
  DS_PLAN    path to plan.json (schema: synthue/plan.py)
  DS_RENDER  output folder for the raw render (rgb/ + objectid/ are sorted by synthue/post.py)
  DS_DONE    path of a JSON marker written when rendering ends (success flag)

Coordinates: plan.json uses synth3d/Blender meters, Z up, right-handed, headings CCW from +X.
Unreal uses centimetres, Z up, left-handed: (x, y, z) -> (100x, -100y, 100z), heading h -> yaw -h.
Each drone / distractor is a group of primitive meshes in its own outliner folder (`drone_<id>`,
`distractor_<id>`); the Object-ID pass runs with id_type FOLDER, so one folder = one id.
"""
import json
import math
import os
import random
import time

import unreal

PLAN = json.load(open(os.environ["DS_PLAN"], encoding="utf-8"))
RENDER_DIR = os.environ["DS_RENDER"]
DONE = os.environ.get("DS_DONE", os.path.join(RENDER_DIR, "done.json"))
ROOT = "/Game/DS"
TAG = f"s{PLAN.get('seed', 0)}"

actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
assets = unreal.EditorAssetLibrary
mel = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()

CUBE = "/Engine/BasicShapes/Cube"
CYL = "/Engine/BasicShapes/Cylinder"
SPHERE = "/Engine/BasicShapes/Sphere"
PLANE = "/Engine/BasicShapes/Plane"
TREES = [f"/PCG/SampleContent/SimpleForest/Meshes/PCG_Tree_0{i}" for i in (1, 2, 3)]
TREE_HEIGHT_M = 9.6  # PCG_Tree_01 bounds: z extent 481.8 cm * 2
GROUND = {"grass": (0.06, 0.12, 0.03), "snow": (0.8, 0.8, 0.85), "dirt": (0.18, 0.13, 0.08)}


def log(msg):
    unreal.log(f"[DroneSynth] {msg}")


def ue_loc(p):
    return unreal.Vector(p[0] * 100.0, -p[1] * 100.0, p[2] * 100.0)


# --- assets -------------------------------------------------------------------

def fresh_asset_path(name):
    path = f"{ROOT}/{name}"
    if assets.does_asset_exist(path):
        assets.delete_asset(path)
    return path


def colour_material(name, rgb):
    fresh_asset_path(name)
    mi = tools.create_asset(name, ROOT, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mi.set_editor_property("parent", unreal.load_asset("/Engine/BasicShapes/BasicShapeMaterial"))
    mel.set_material_instance_vector_parameter_value(mi, "Color", unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0))
    mel.update_material_instance(mi)
    return mi


def cloud_material(coverage):
    name = f"MI_Cloud_{TAG}"
    fresh_asset_path(name)
    mi = tools.create_asset(name, ROOT, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mi.set_editor_property("parent", unreal.load_asset("/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud"))
    mel.set_material_instance_scalar_parameter_value(mi, "Cloud_GlobalCoverage", float(coverage))
    mel.update_material_instance(mi)
    return mi


# --- actors -------------------------------------------------------------------

def mesh_actor(mesh, loc, rot=(0, 0, 0), scale=(1, 1, 1), material=None, folder="world", movable=False, label=None):
    a = actors.spawn_actor_from_class(unreal.StaticMeshActor, loc, unreal.Rotator(roll=rot[0], pitch=rot[1], yaw=rot[2]))
    comp = a.static_mesh_component
    if movable:
        comp.set_mobility(unreal.ComponentMobility.MOVABLE)
    comp.set_static_mesh(unreal.load_asset(mesh))
    a.set_actor_scale3d(unreal.Vector(*scale))
    if material:
        comp.set_material(0, material)
    a.set_folder_path(folder)
    if label:
        a.set_actor_label(label)
    return a


def attach(child, parent):
    rule = unreal.AttachmentRule.KEEP_WORLD
    child.attach_to_actor(parent, "", rule, rule, rule, False)


def build_drone(d, idx):
    """Primitive multirotor: body + arms + 4 (or 6 for 'hex') rotors, all in folder drone_<id>."""
    w = float(d.get("wingspan_m", 0.5))
    folder = f"drone_{d['id']}"
    body_mat = colour_material(f"MI_Drone_{d['id']}_{TAG}", d.get("colour", (0.1, 0.1, 0.1)))
    dark = colour_material(f"MI_Rotor_{d['id']}_{TAG}", (0.03, 0.03, 0.03))
    start = ue_loc(d["track"][0])
    body = mesh_actor(CUBE, start, scale=(0.28 * w, 0.28 * w, 0.09 * w), material=body_mat, folder=folder, movable=True, label=folder)
    n_rot = 6 if d.get("model") == "hex" else 4
    arm_len = 0.5 * w
    for k in range(n_rot):
        ang = (360.0 / n_rot) * k + (45.0 if n_rot == 4 else 0.0)
        rad = math.radians(ang)
        mid = unreal.Vector(start.x + math.cos(rad) * arm_len * 50, start.y + math.sin(rad) * arm_len * 50, start.z)
        arm = mesh_actor(CUBE, mid, rot=(0, 0, ang), scale=(arm_len, 0.035 * w, 0.025 * w), material=body_mat, folder=folder, movable=True)
        attach(arm, body)
        tip = unreal.Vector(start.x + math.cos(rad) * arm_len * 100, start.y + math.sin(rad) * arm_len * 100, start.z + 0.04 * w * 100)
        rotor = mesh_actor(CYL, tip, scale=(0.26 * w, 0.26 * w, 0.006 * w), material=dark, folder=folder, movable=True)
        attach(rotor, body)
    return body


def build_distractor(o):
    size = float(o.get("size_m", 0.3))
    folder = f"distractor_{o['id']}"
    start = ue_loc(o["track"][0])
    if o.get("kind") in ("leaf", "plastic_bag"):
        mat = colour_material(f"MI_Dis_{o['id']}_{TAG}", (0.5, 0.45, 0.3) if o["kind"] == "leaf" else (0.85, 0.85, 0.85))
        return mesh_actor(CUBE, start, scale=(size, size * 0.7, 0.005), material=mat, folder=folder, movable=True, label=folder)
    mat = colour_material(f"MI_Bird_{o['id']}_{TAG}", (0.12, 0.1, 0.08))
    body = mesh_actor(SPHERE, start, scale=(0.35 * size, 0.15 * size, 0.15 * size), material=mat, folder=folder, movable=True, label=folder)
    wing = mesh_actor(CUBE, start, scale=(0.2 * size, size, 0.01), material=mat, folder=folder, movable=True)
    attach(wing, body)
    return body


def build_world():
    world = PLAN.get("world", {})
    ground_mat = colour_material(f"MI_Ground_{TAG}", GROUND.get(world.get("ground", "grass"), GROUND["grass"]))
    mesh_actor(PLANE, unreal.Vector(0, 0, 0), scale=(4000, 4000, 1), material=ground_mat, label="ground")
    rng = random.Random(PLAN.get("seed", 0))
    for t in world.get("trees", []):
        s = float(t.get("height_m", 10.0)) / TREE_HEIGHT_M
        mesh_actor(rng.choice(TREES), ue_loc((t["x"], t["y"], 0.0)), rot=(0, 0, rng.uniform(0, 360)), scale=(s, s, s))
    pole_mat = colour_material(f"MI_Pole_{TAG}", (0.25, 0.22, 0.2))
    for ob in world.get("obstacles", []):
        h = float(ob.get("height_m", 8.0))
        if ob.get("kind") == "tree":
            s = h / TREE_HEIGHT_M
            mesh_actor(TREES[0], ue_loc((ob["x"], ob["y"], 0.0)), scale=(s, s, s))
        else:  # pole / power_line mast
            mesh_actor(CYL, ue_loc((ob["x"], ob["y"], h / 2)), scale=(0.25, 0.25, h), material=pole_mat)


def build_env():
    env = PLAN.get("env", {})
    elev = float(env.get("sun_elev_deg", 35.0))
    az = float(env.get("sun_azimuth_deg", 135.0))
    sun = actors.spawn_actor_from_class(unreal.DirectionalLight, unreal.Vector(0, 0, 50000),
                                        unreal.Rotator(roll=0.0, pitch=-elev, yaw=180.0 - az))
    lc = sun.light_component
    lc.set_mobility(unreal.ComponentMobility.MOVABLE)
    lc.set_intensity(10.0 * float(env.get("sun_strength", 1.0)))
    col = env.get("sun_color", (1.0, 0.97, 0.92))
    lc.set_light_color(unreal.LinearColor(col[0], col[1], col[2], 1.0))
    lc.set_editor_property("atmosphere_sun_light", True)
    actors.spawn_actor_from_class(unreal.SkyAtmosphere, unreal.Vector(0, 0, 0))
    sky = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 1000))
    sky.light_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    sky.light_component.set_editor_property("real_time_capture", True)
    fog = actors.spawn_actor_from_class(unreal.ExponentialHeightFog, unreal.Vector(0, 0, 0))
    fog.component.set_fog_density(min(0.5, 0.01 + 0.25 * float(env.get("fog_density", 0.0))))
    clouds = float(env.get("clouds", 0.0))
    if clouds > 0.02:
        vc = actors.spawn_actor_from_class(unreal.VolumetricCloud, unreal.Vector(0, 0, 0))
        vc.volumetric_cloud_component.set_material(cloud_material(clouds))
    ppv = actors.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0, 0, 0))
    ppv.set_editor_property("unbound", True)
    pp = ppv.settings
    pp.override_auto_exposure_bias = True
    pp.auto_exposure_bias = float(env.get("exposure_ev", 0.0))
    pp.override_motion_blur_amount = True
    pp.motion_blur_amount = 0.5 if PLAN.get("post", {}).get("motion_blur") else 0.0
    ppv.settings = pp


def build_camera():
    cam_spec = PLAN["camera"]
    w, h = PLAN["resolution"]
    cam = actors.spawn_actor_from_class(unreal.CineCameraActor, ue_loc(cam_spec["pos"]),
                                        unreal.Rotator(roll=cam_spec.get("roll_deg", 0.0), pitch=cam_spec.get("pitch_deg", 0.0), yaw=-cam_spec.get("yaw_deg", 0.0)))
    cam.set_actor_label("ds_camera")
    comp = cam.get_cine_camera_component()
    fb = comp.filmback
    fb.sensor_width = 36.0
    fb.sensor_height = 36.0 * h / w
    comp.filmback = fb
    comp.current_focal_length = 18.0 / math.tan(math.radians(float(cam_spec.get("hfov_deg", 60.0))) / 2.0)
    fs = comp.focus_settings
    fs.focus_method = unreal.CameraFocusMethod.DISABLE
    comp.focus_settings = fs
    return cam


# --- sequence -----------------------------------------------------------------

def key_transform(seq, actor, frames, spawnable=False):
    """frames: list of (loc Vector, roll, pitch, yaw) per frame, LINEAR keys at display rate."""
    # The camera is a spawnable (created by the sequence itself), so the camera cut resolves
    # even if the level and the sequence ever get out of step.
    binding = seq.add_spawnable_from_instance(actor) if spawnable else seq.add_possessable(actor)
    track = binding.add_track(unreal.MovieScene3DTransformTrack)
    section = track.add_section()
    section.set_range(0, len(frames))
    chans = {str(c.channel_name): c for c in section.get_all_channels()}
    lin = unreal.MovieSceneKeyInterpolation.LINEAR
    # Unkeyed scale channels evaluate to 0 in UE 5.8 (actor vanishes, camera loses its
    # rotation), so key the actor's own scale once.
    scale = actor.get_actor_scale3d()
    for name, val in (("Scale.X", scale.x), ("Scale.Y", scale.y), ("Scale.Z", scale.z)):
        chans[name].add_key(unreal.FrameNumber(0), float(val), 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, lin)
    for f, (loc, roll, pitch, yaw) in enumerate(frames):
        fn = unreal.FrameNumber(f)
        for name, val in (("Location.X", loc.x), ("Location.Y", loc.y), ("Location.Z", loc.z),
                          ("Rotation.X", roll), ("Rotation.Y", pitch), ("Rotation.Z", yaw)):
            chans[name].add_key(fn, float(val), 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, lin)
    if spawnable:
        folder, label = str(actor.get_folder_path()), actor.get_actor_label()
        binding.set_display_name(label)
        try:
            tpl = binding.get_object_template()
            tpl.set_folder_path(folder)  # the Object-ID pass groups by outliner folder
        except Exception as exc:  # report, keep rendering
            log(f"template folder not set for {label}: {exc}")
        actors.destroy_actor(actor)  # the sequence spawns its own copy; the original would render twice
        return binding
    if os.environ.get("DS_DEBUG"):
        log(f"keys {actor.get_actor_label()}: " + ", ".join(
            f"{k}={[round(x.get_value(), 2) for x in c.get_keys()[:2]]}" for k, c in chans.items()))
    return binding


def object_frames(track):
    return [(ue_loc(p), 0.0, 0.0, -float(p[3]) if len(p) > 3 else 0.0) for p in track]


def build_sequence(cam, moving):
    n = int(PLAN["frames"])
    name = f"LS_Shot_{TAG}"
    fresh_asset_path(name)
    seq = tools.create_asset(name, ROOT, unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
    seq.set_display_rate(unreal.FrameRate(int(PLAN["fps"]), 1))
    seq.set_playback_start(0)
    seq.set_playback_end(n)
    c = PLAN["camera"]
    if c.get("track"):
        cam_frames = [(ue_loc(t[:3]), t[5], t[4], -t[3]) for t in c["track"]]
    else:
        cam_frames = [(ue_loc(c["pos"]), c.get("roll_deg", 0.0), c.get("pitch_deg", 0.0), -c.get("yaw_deg", 0.0))] * n
    cam_binding = key_transform(seq, cam, cam_frames, spawnable=True)
    for actor, track in moving:
        key_transform(seq, actor, object_frames(track))
    cut = seq.add_track(unreal.MovieSceneCameraCutTrack).add_section()
    cut.set_range(0, n)
    # get_binding_id gives a sequence-local id that PIE does not resolve (MRQ then renders
    # the default pawn view); the portable id from the root sequence does resolve.
    try:
        bid = seq.get_portable_binding_id(seq, cam_binding)
    except AttributeError:
        bid = unreal.MovieSceneSequenceExtensions.get_portable_binding_id(seq, seq, cam_binding)
    cut.set_camera_binding_id(bid)
    if os.environ.get("DS_DEBUG"):
        log(f"camera cut binding {bid.get_editor_property('guid')} vs {cam_binding.get_id()}, "
            f"range {cut.get_start_frame()}..{cut.get_end_frame()}")
    assets.save_loaded_asset(seq)
    return seq


# --- render -------------------------------------------------------------------

def render(seq, level_path):
    sub = unreal.get_editor_subsystem(unreal.MoviePipelineQueueSubsystem)
    queue = sub.get_queue()
    queue.delete_all_jobs()
    job = queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
    job.job_name = f"DroneSynth_{TAG}"
    job.sequence = unreal.SoftObjectPath(seq.get_path_name())
    job.map = unreal.SoftObjectPath(level_path)
    conf = job.get_configuration()
    out = conf.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
    out.output_directory = unreal.DirectoryPath(RENDER_DIR)
    out.output_resolution = unreal.IntPoint(*PLAN["resolution"])
    # One multilayer EXR per frame (RGBA = final image in linear sRGB, plus the ID layers);
    # UE 5.8 ignores {render_pass} for multilayer EXR. synthue/run.py splits it.
    out.file_name_format = "{frame_number}"
    out.zero_pad_frame_numbers = 4
    aa = conf.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
    aa.engine_warm_up_count = 32
    aa.render_warm_up_count = 32
    conf.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
    oid = conf.find_or_add_setting_by_class(unreal.MoviePipelineObjectIdRenderPass)
    oid.id_type = unreal.MoviePipelineObjectIdPassIdType.FOLDER
    conf.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_EXR)

    executor = unreal.MoviePipelinePIEExecutor()
    executor.on_executor_finished_delegate.add_callable_unique(_finished)
    globals()["_EXECUTOR"] = executor  # keep a reference, or GC drops it mid-render
    sub.render_queue_with_executor_instance(executor)
    log("render started")


def _finished(executor, success):
    with open(DONE, "w", encoding="utf-8") as fh:
        json.dump({"success": bool(success), "render_dir": RENDER_DIR, "seed": PLAN.get("seed")}, fh)
    log(f"render finished success={success}")
    unreal.SystemLibrary.quit_editor()


def main():
    # Fresh level name per run: re-creating an existing (possibly loaded) level fails silently
    # in new_level, and MRQ then renders the stale level from disk.
    level_path = f"{ROOT}/L_Shot_{TAG}_{int(time.time())}"
    if not les.new_level(level_path):
        raise RuntimeError(f"new_level failed for {level_path}")
    build_world()
    build_env()
    cam = build_camera()
    moving = [(build_drone(d, i), d["track"]) for i, d in enumerate(PLAN.get("drones", []))]
    moving += [(build_distractor(o), o["track"]) for o in PLAN.get("distractors", [])]
    seq = build_sequence(cam, moving)
    if not les.save_current_level():
        raise RuntimeError("save_current_level failed")
    assets.save_directory(ROOT, only_if_is_dirty=False, recursive=True)
    log(f"level {level_path} built: {len(moving)} moving objects, {PLAN['frames']} frames")
    render(seq, level_path)


def _run():
    try:
        main()
    except Exception as exc:  # write the failure marker so the runner does not wait forever
        import traceback
        with open(DONE, "w", encoding="utf-8") as fh:
            json.dump({"success": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()}, fh)
        unreal.log_error(traceback.format_exc())
        unreal.SystemLibrary.quit_editor()


# Start from a Slate tick, not from the startup script itself: started inline, the editor
# sends QUIT_EDITOR a few frames into PIE and MRQ aborts with success=False.
_TICKS = {"n": 0}


def _tick(_dt):
    _TICKS["n"] += 1
    if _TICKS["n"] == 30:
        unreal.unregister_slate_post_tick_callback(_TICKS["handle"])
        _run()


_TICKS["handle"] = unreal.register_slate_post_tick_callback(_tick)
