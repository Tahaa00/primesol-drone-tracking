import unreal, os
out = os.environ.get("DS_HELLO", "C:/SynthOut/hello.txt")
os.makedirs(os.path.dirname(out), exist_ok=True)
names = [c for c in ("PCGComponent","MoviePipelineObjectIdRenderPass","MoviePipelineQueueSubsystem","CineCameraActor","PCGGraphParametersHelpers","MoviePipelineCommandLineEncoder","MoviePipelineImageSequenceOutput_EXR") if hasattr(unreal, c)]
with open(out, "w") as f:
    f.write("ok " + unreal.SystemLibrary.get_engine_version() + "\n" + "\n".join(names) + "\n")
unreal.SystemLibrary.quit_editor()
