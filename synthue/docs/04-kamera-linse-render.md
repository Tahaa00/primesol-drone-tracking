# 04 Kamera, Linseneffekte, Render-Ausgabe (UE 5.8.4)

Pfade relativ zu `C:\Program Files\Epic Games\ff\Engine` (`E:`), nur gelesen. "ungeprüft" = nur aus Quelltext/Header gelesen, nie ausgeführt.
Python (`unreal`) braucht das Plugin `Plugins/Experimental/PythonScriptPlugin` (laut .uplugin `EnabledByDefault: false`, Experimental) plus `MovieRenderPipeline` (ebenfalls `EnabledByDefault: false`): beide im Projekt aktivieren.

## 1. Kamera mit exakt 60 Grad HFOV (fest, 1,6 m)
Quelle: `E:Source/Runtime/CinematicCamera/Private/CineCameraComponent.cpp` Z. 286-305 und Z. 258-272.
Formel: `HFOV = 2*atan(SensorWidth*SqueezeFactor*Overscan / (2*CurrentFocalLength))`, umgekehrt `f = W / (2*tan(HFOV/2))`.
- Sensor 36,0 x 20,25 mm (16:9, quadratische Pixel) und HFOV 60 Grad ergibt **f = 31,177 mm**.
- Default-Filmback ist 24,89 x 18,67 mm (`CineCameraSettings.h` Z. 58) = 4:3, NICHT 16:9. Immer `SensorHeight = SensorWidth*9/16` setzen, sonst entstehen schwarze Balken/Crop.
- `CurrentFocalLength` wird auf `LensSettings.Min/MaxFocalLength` geklemmt (cpp Z. 525-528); Defaults decken 31,18 mm ab (ungeprüft, Defaults im ctor nicht gelesen) - sicherheitshalber Min/Max mitsetzen.
- Einfacher: `SetFieldOfView(60.0)` rechnet intern `CurrentFocalLength` aus dem Filmback (cpp Z. 258-272), Filmback muss vorher stimmen.
- Position: 1,6 m = `Z = 160` (UE-Einheit cm), Pitch leicht nach oben (Drohnen am Himmel) frei wählbar.

```python
import unreal, math
W, H, HFOV = 36.0, 20.25, 60.0
f = W / (2*math.tan(math.radians(HFOV/2)))          # 31.177
actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
    unreal.CineCameraActor, unreal.Vector(0,0,160), unreal.Rotator(0,0,0))
cam = actor.get_cine_camera_component()
cam.set_editor_property("filmback", unreal.CameraFilmbackSettings(sensor_width=W, sensor_height=H))
cam.set_current_focal_length(f)                      # BlueprintSetter SetCurrentFocalLength
cam.set_current_aperture(8.0)                        # f/8: grosse Schaerfentiefe fuer Fernziele
fs = cam.get_editor_property("focus_settings")
fs.focus_method = unreal.CameraFocusMethod.MANUAL    # enum ECameraFocusMethod: DoNotOverride/Manual/Tracking/Disable
fs.manual_focus_distance = 5000.0                    # cm
cam.set_editor_property("focus_settings", fs)
assert abs(cam.get_horizontal_field_of_view() - 60.0) < 0.01
```
Alternative ohne DOF: `FocusMethod = DISABLE` (keine Tiefenunschaerfe, Drohnen immer scharf).
Aufloesung kommt aus MRQ (1920x1080), Sensor-Seitenverhaeltnis muss gleich sein.

## 2. Linseneffekte (PostProcessSettings, `E:Source/Runtime/Engine/Classes/Engine/Scene.h`)
Jedes Feld hat `bOverride_<Name>`; über Python `pp = cam.get_editor_property("post_process_settings")`, Feld und Override setzen, zurückschreiben, `post_process_blend_weight = 1.0`.
| Effekt | Felder (Scene.h Zeile) | Hinweis |
|---|---|---|
| Linsenschmutz | `BloomDirtMask` (Textur, Z. 1755), `BloomDirtMaskIntensity` (1759), `BloomDirtMaskTint` (1763) | Schmutz wird nur sichtbar, wenn Bloom helle Quellen (Sonne, Himmel) streut. Per Clip Intensität/Tint zufällig. |
| Dirt-Textur im Engine-Content | `E:Content/MapTemplates/T_ScreenDirt02_w.uasset` (Pfad `/Engine/MapTemplates/T_ScreenDirt02_w`) | einzige gefundene Engine-Dirt-Textur; eigene Masken (PNG importieren) für Vielfalt empfohlen. |
| Bloom | `BloomIntensity` (1629), `BloomMethod`, `BloomThreshold` | |
| Linsenreflexe | `LensFlareIntensity` (2119), `LensFlareTint`, `LensFlareBokehSize`, `LensFlareThreshold` | |
| Chrom. Aberration | `SceneFringeIntensity` (1621, Prozent, UIMax 5), `ChromaticAberrationStartOffset` | 0,2-1,0 realistisch (Schätzung). |
| Vignette | `VignetteIntensity` (2143), `VignetteSoftness` (2161) | |
| Filmkorn | `FilmGrainIntensity` (2181, 0..1), `FilmGrainIntensityShadows/Midtones/Highlights`, `FilmGrainShadowsMax`, `FilmGrainHighlightsMin/Max`, `FilmGrainScale` (FVector2f, 5.8), `FilmGrainTexture` (UTexture2D) | `FilmGrainTexelSize` ist in 5.8 deprecated -> `FilmGrainScale`. Texturen: `E:Content/EngineResources/FilmGrains/Marcie_Grain_v3_128_M2_000.uasset`, `Marcie_Grain_v1_1024_M5_555_A0.uasset`. Alte `GrainIntensity/GrainJitter` sind deprecated. |
| Motion Blur (PP) | `MotionBlurAmount` (2402, 0..1), `MotionBlurMax`, `MotionBlurTargetFPS` (0 = framerateabhängig), `MotionBlurPerObjectSize` | In MRQ greift zusätzlich temporale Akkumulation (Abschn. 5). |
| Belichtung | `AutoExposureMethod/Bias/MinBrightness/MaxBrightness` | für Helligkeits-Randomisierung. |

```python
pp = cam.get_editor_property("post_process_settings")
dirt = unreal.load_asset("/Engine/MapTemplates/T_ScreenDirt02_w")
pp.set_editor_property("bloom_dirt_mask", dirt);           pp.set_editor_property("override_bloom_dirt_mask", True)
pp.set_editor_property("bloom_dirt_mask_intensity", 8.0);  pp.set_editor_property("override_bloom_dirt_mask_intensity", True)
pp.set_editor_property("film_grain_intensity", 0.3);       pp.set_editor_property("override_film_grain_intensity", True)
pp.set_editor_property("scene_fringe_intensity", 0.5);     pp.set_editor_property("override_scene_fringe_intensity", True)
cam.set_editor_property("post_process_settings", pp); cam.set_editor_property("post_process_blend_weight", 1.0)
```
(Python-Namen = snake_case des C++-Feldes, `bOverride_X` -> `override_x`; Schreibweise ungeprüft, bei Fehler `dir(pp)` prüfen.)

## 3. Regentropfen auf der Linse
Nichts Natives gefunden: Suche nach `*raindrop*`, `*RainOnLens*`, `*lensdrop*`, `*waterdrop*` in `E:Content` und `E:Plugins` ergab keine Linsen-Tropfen-Assets (nur Landmass `WaterDrop`, unrelated). Optionen:
1. **PostProcess-Material** (`post_process_settings.weighted_blendables`, Material-Domain Post Process): Tropfen als animierte Normal/Refraktions-Textur, UV-Verzerrung der SceneTexture, Eingang "PostProcessInput0". Eigene Assets nötig (Material per Python nur über `MaterialEditingLibrary` bauen, ungeprüft). Alternative: Marketplace/Fab-Material.
2. **Compositing nach dem Render** (empfohlen für Aufwandsarmut): Tropfen-Overlay (Video/Textur) per ffmpeg `overlay` + `displace`/Refraktion auf das fertige Video; so auch zufällig steuerbar ohne UE-Neurender.
Bounding-Boxes bleiben bei Tropfen unverändert; Annotationen nicht davon abhängig.

## 4. Rolling Shutter
Native Unterstützung: keine. Suche `rollingshutter` in `E:Source` und `E:Plugins` (.h/.cpp/.usf/.ush) = 0 Treffer. MRQ-Kameraknoten (`MovieGraphCameraNode.h`) hat nur `ShutterTiming` (FrameOpen/Center/Close), `OverscanPercentage`, `bRenderAllCameras`. Empfehlung: **Nachbearbeitung außerhalb UE** (Python/numpy/OpenCV oder ffmpeg-Filter): Zeile y wird um `dx = v_x * (y/H) * readout_time` bzw. Kamerarotation versetzt (Skew); bei fest montierter Kamera sind nur Shake/Pan-Wackeln relevant, Skew proportional zur horizontalen Bildgeschwindigkeit. Bounding-Boxen mit derselben Zeilen-Warp-Funktion mittransformieren (Schwerpunkt-Zeile genügt).

## 5. Kamerawackeln, Roll, Pan
- Klassen: `UPerlinNoiseCameraShakePattern` (`E:Plugins/Cameras/EngineCameras/Source/EngineCameras/Public/Shakes/PerlinNoiseCameraShakePattern.h`): `FPerlinNoiseShaker` je Achse (`Amplitude`, `Frequency`), Felder `X,Y,Z,Pitch,Yaw,Roll,FOV`, `LocationAmplitudeMultiplier`, `RotationAmplitudeMultiplier`, `RotationFrequencyMultiplier`. Weitere: `WaveOscillatorCameraShakePattern`, `CompositeCameraShakePattern`, `SimpleCameraShakePattern` (Duration/Blend in/out), Basis `UDefaultCameraShakeBase` (`DefaultCameraShakeBase.h`) mit `RootShakePattern`.
- Sequencer: `UMovieSceneCameraShakeTrack` (`E:Source/Runtime/MovieSceneTracks/Public/Tracks/MovieSceneCameraShakeTrack.h`), Section mit `ShakeClass` (`Sections/MovieSceneCameraShakeSection.h`), plus `CameraShakeSourceShake/Trigger`-Sections. Funktioniert auch im MRQ-Render (Previewer: `MovieSceneCameraShakePreviewer.h`) - Wirkung im MRQ ungeprüft.
- Wichtig: Shake-Pattern liefert lokale Offsets/Rotation, braucht aber ein *Shake-Blueprint* (`TSubclassOf<UCameraShakeBase>`), reine C++-Klassen lassen sich nicht direkt als Instanz zuweisen. Python-Weg (ungeprüft): Blueprint-Asset mit Parent `unreal.DefaultCameraShakeBase` per `BlueprintFactory` anlegen, `root_shake_pattern` auf `PerlinNoiseCameraShakePattern` setzen.
- **Robusteste Alternative:** Wackeln/Roll/Pan direkt als Transform-Keys auf dem CineCameraActor schreiben (Python: pro Frame deterministisch aus `numpy.random.default_rng(seed)` mit tiefpassgefiltertem Rauschen; Seed pro Clip). Vorteil: bekannte Pose pro Frame (für Ground-Truth-Projektion) und volle Reproduzierbarkeit. Pan: `Yaw` langsame Rampe; Roll: `Roll` kleine Amplitude (<1 Grad).
- Shake-Rauschen allein ist nicht seed-steuerbar dokumentiert (ungeprüft); für Reproduzierbarkeit Transform-Keys bevorzugen.

## 6. MRQ: Render und H.264-Output (Movie Render Graph vs. Legacy)
- 5.8 hat beides: **Movie Render Graph** (`MovieRenderPipelineCore/Public/Graph/*`, Nodes in `.../Graph/Nodes`, Deferred/PathTracer in `MovieRenderPipelineRenderPasses/Public/Graph/Nodes`) und die alte Config (`MoviePipelinePrimaryConfig`, `MoviePipelineAntiAliasingSetting` usw.). Job-API: `job.set_graph_preset(graph)` (`MoviePipelineQueue.h` Z. 614) oder `SetConfiguration` (Z. 535). Beispiele: `E:Plugins/MovieScene/MovieRenderPipeline/Content/Python/MovieGraphCreateConfigExample.py`, `MovieGraphEditorExample.py`, `MovieGraphQuickRenderExample.py`. Empfehlung: Graph nutzen (aktuell, in Python voll angelegt).
- Graph-Bausteine (Python-Klassen): `MovieGraphGlobalOutputSettingNode` (`output_resolution`, `output_frame_rate`, `output_directory`, `zero_pad_frame_numbers`, `custom_playback_range_*`), `MovieGraphDeferredRenderPassNode` (`spatial_sample_count`, `anti_aliasing_method`, `disable_tone_curve`), `MovieGraphSamplingMethodNode` (`temporal_sample_count`), `MovieGraphWarmUpSettingNode` (`num_warm_up_frames`, `layer_warm_up_frames`, `emulate_motion_blur`), `MovieGraphCameraNode` (`shutter_timing`), `MovieGraphRenderLayerNode`, Output: `MovieGraphImageSequenceOutputNode_PNG`/`_EXR`, `MovieGraphMP4EncoderNode`, `MovieGraphCommandLineEncoderNode`. Verdrahtung nach dem Muster der Beispieldatei (`add_labeled_edge(..., "Globals"/"main_branch")`).
- Legacy-Äquivalente: `MoviePipelineAntiAliasingSetting.h`: `SpatialSampleCount` (AA), `TemporalSampleCount` (Mittelung über Zeit = Motion Blur), `RenderWarmUpCount`, `EngineWarmUpCount`, `bRenderWarmUpFrames`, `bUseCameraCutForWarmUp`, `AntiAliasingMethod`. Temporale AA/Lumen brauchen Warm-up-Frames (Kommentar im Header: RenderWarmUpCount sichert Temporal-History); Engine-Warm-up ist billiger und für Partikel/Levelstreaming.
- **H.264 nativ:** Plugin-Modul `MovieRenderPipelineMP4Encoder` (Win64/Mac/Linux): Windows-Implementierung nutzt Media Foundation, `MFVideoFormat_H264`, Profile Baseline/Main/High (`Private/Windows/MoviePipelineMP4Encoder.cpp` Z. 365-411). Graph-Node `MovieGraphMP4EncoderNode` (`MovieRenderPipelineMP4Encoder/Public/Graph/MovieGraphMP4EncoderNode.h`): `encoding_rate_control` (Quality/VariableBitRate), `constant_rate_factor` (16-51, Default 20), `average_bitrate_in_mbps`, `max_bitrate_in_mbps`, `encoding_profile` (High), `encoding_level` (Auto), `include_audio` (False setzen). Legacy: `MoviePipelineMP4EncoderOutput`. Kein ffmpeg nötig. Vorsicht: Bei Fehlern/Qualitätsmangel Fallback unten. Hardware-/Codec-Verhalten ungeprüft.
- **Fallback ffmpeg:** `MoviePipelineCommandLineEncoder` (Legacy) bzw. `MovieGraphCommandLineEncoderNode`: Felder `ExecutablePath`, `VideoCodec`, `CommandLineFormat`, `EncodeSettings_Low/Med/High/Epic`, `bDeleteSourceFiles`, `AdditionalCommandLineArgs`. In der Engine liegt **kein ffmpeg.exe** (Suche `ffmpeg*.exe` ohne Treffer); ffmpeg muss extern installiert werden.
- **Empfohlener Pfad für Pipeline-Qualität:** MRQ -> PNG-Sequenz (8-bit, deterministisch) -> eigener ffmpeg-Aufruf: `ffmpeg -framerate 30 -i %04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 out.mp4`. So lassen sich Rolling-Shutter/Regen/Rauschen/Kompression danach einfügen (Abschn. 3, 4).
- Deterministik: Frame-Zeitschritt ist im MRQ fest (Linear-Zeitschritt, `MovieGraphLinearTimeStep.h`; Frames werden nicht in Echtzeit gerendert); feste Seeds für Zufall (Anker, Wolken, Menschen) selbst setzen; GPU-Nichtdeterminismus (Lumen/TSR) bleibt möglich - bitgenaue Wiederholbarkeit ungeprüft.
- Motion Blur: kommt bei MRQ aus `TemporalSampleCount` (z. B. 4-8) und Shutter (Cine: 180 Grad); Quelle für den Winkel in 5.8 nicht gefunden (Header zeigt nur `ShutterAnglePercentage` in `MovieRenderPipelineDataTypes.h` Z. 317), PP `MotionBlurAmount` ggf. zusätzlich. Rohwerte ungeprüft.
- Headless-Start: `UnrealEditor-Cmd.exe <proj>.uproject <map> -game -MoviePipelineLocalExecutorClass=... -LevelSequence=<pfad> -MoviePipelineConfig=<pfad> -windowed -ResX=1920 -ResY=1080 -nosplash` (Parameter aus `MovieRenderPipelineCommandLine.cpp` Z. 148-174; `-ExecutorPythonClass=` Z. 310 für Python-Executor). Für den Graph-Job eher Python (`MoviePipelinePIEExecutor` + `subsystem.render_queue_with_executor_instance(executor)`, siehe `MovieGraphEditorExample.py` Z. 70-83).

## 7. Zufalls-Parameter pro Clip (Vorschlag)
Je Clip ein Seed -> Parameter: Schmutz-Textur+Intensität, Filmkorn 0-0,5, CA 0-1, Vignette, Belichtungs-Bias, Shake-Amplitude/-Frequenz, Pan-/Roll-Rampe, Tropfen an/aus + Dichte (Post), Rolling-Shutter-Readout (Post), H.264-CRF 18-28 (Kompressionsartefakte). Parameter als JSON neben dem mp4 speichern.

## Offen / ungeprüft
Python-Feldnamen (snake_case) nicht gegen laufenden Editor getestet; Shake-Blueprint-Erzeugung per Python; MRQ-Shutterwinkel-Quelle; MP4-Encoder-Qualität; Regen-Material (muss gebaut werden).
