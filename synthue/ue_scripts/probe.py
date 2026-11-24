"""Probe the UE 5.8 Python API names DroneSynth relies on. Writes a JSON report to $DS_PROBE and quits."""
import json
import os

import unreal

out = {}


def safe(key, fn):
    try:
        out[key] = fn()
    except Exception as exc:  # report, never crash the probe
        out[key] = f"ERROR {type(exc).__name__}: {exc}"


mel = unreal.MaterialEditingLibrary
safe("basic_mat_vec", lambda: [str(n) for n in mel.get_vector_parameter_names(unreal.load_asset("/Engine/BasicShapes/BasicShapeMaterial"))])
for p in ["/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud_Inst", "/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud"]:
    safe("cloud " + p, lambda p=p: str(unreal.load_asset(p)))
safe("cloud_search", lambda: [str(a) for a in unreal.EditorAssetLibrary.list_assets("/Engine/EngineSky/VolumetricClouds", recursive=True) if "Cloud" in str(a) and "/m_" in str(a)][:10])
safe("tree", lambda: str(unreal.load_asset("/PCG/SampleContent/SimpleForest/Meshes/PCG_Tree_01").get_bounds()))
safe("objid_enum", lambda: [m for m in dir(unreal.MoviePipelineObjectIdPassIdType) if m.isupper()])
safe("objid_props", lambda: [p for p in dir(unreal.MoviePipelineObjectIdRenderPass) if not p.startswith("_")][:80])
for c in ["LevelEditorSubsystem", "MoviePipelineDeferredPassBase", "MoviePipelineAntiAliasingSetting", "MoviePipelinePIEExecutor",
          "MoviePipelineImageSequenceOutput_PNG", "MoviePipelineImageSequenceOutput_EXR", "MoviePipelineOutputSetting",
          "MovieSceneCameraCutTrack", "MovieScene3DTransformTrack", "LevelSequenceFactoryNew", "MaterialInstanceConstantFactoryNew",
          "CameraFilmbackSettings", "CameraFocusMethod", "PostProcessVolume", "VolumetricCloud", "SkyAtmosphere", "ExponentialHeightFog"]:
    out["has " + c] = hasattr(unreal, c)
safe("les_methods", lambda: [m for m in dir(unreal.LevelEditorSubsystem) if "level" in m.lower()])
safe("aa_props", lambda: [p for p in dir(unreal.MoviePipelineAntiAliasingSetting) if not p.startswith("_") and "count" in p or "sample" in p or "override" in p][:30])
safe("out_props", lambda: [p for p in dir(unreal.MoviePipelineOutputSetting) if not p.startswith("_")][:80])
safe("seq_ext", lambda: [m for m in dir(unreal.LevelSequence) if "binding" in m.lower() or "possess" in m.lower() or "track" in m.lower()][:30])
safe("cine_props", lambda: [p for p in dir(unreal.CineCameraComponent) if "filmback" in p or "focal" in p or "focus" in p])

path = os.environ.get("DS_PROBE", "probe.json")
with open(path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
unreal.SystemLibrary.quit_editor()
