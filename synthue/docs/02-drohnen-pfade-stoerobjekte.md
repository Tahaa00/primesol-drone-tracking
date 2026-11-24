# 02 - Drohnen-Actors, Pfade, Stoerobjekte (UE 5.8.4)

Engine-Root `E:=C:\Program Files\Epic Games\ff` (nur lesen). Alle Pfade unten relativ zu `Engine\`.
Kennzeichnung: **belegt** = im Quelltext/Install gesehen; **ungeprueft** = nicht ausgefuehrt, nur aus API-Signaturen abgeleitet. Es wurde kein Editor gestartet.

## 1. Mesh-Import (glTF/FBX) per Python

- Plugins (belegt): `Plugins/Interchange/Runtime` (glTF-Translator: `Source/Import/Private/Gltf/InterchangeGltfTranslator.cpp`, Parser `Source/Parsers/GLTFCore`), Pipelines `Source/Pipelines/Public/InterchangeglTFPipeline.h`, `InterchangeGenericAssetsPipeline.h`; Material-Bibliothek `Plugins/Interchange/Assets/Content/gltf` (`M_Default`, `MaterialInstances/MI_Default_Opaque|Mask|Blend`, ...). Python: `Plugins/Experimental/PythonScriptPlugin` (muss im Projekt aktiv sein, ungeprueft ob Default-an).
- Es gibt **keinen** separaten "glTFRuntime"-Importer im Install; glTF laeuft ueber Interchange. FBX ebenfalls (`Source/Import/Private/Fbx`).
- Python-Weg: `unreal.AssetImportTask` + `unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([...])`. Ob die glTF-Datei Interchange statt Legacy nutzt, haengt von `Interchange.FeatureFlags.Import.*` CVars ab (ungeprueft in 5.8; in 5.5+ Standard fuer glTF).
- Pipeline-Optionen (z.B. Skelett/StaticMesh erzwingen, Kombinieren zu einem Mesh) liegen in `UInterchangeGenericAssetsPipeline` (BlueprintReadWrite-Properties, Category "Common Meshes"); per Python an `task.options` uebergeben (ungeprueft).

```python
import unreal
def import_gltf(src, dest="/Game/Drones/cf2"):
    t = unreal.AssetImportTask()
    t.set_editor_property("filename", src)
    t.set_editor_property("destination_path", dest)
    t.set_editor_property("automated", True)    # kein Dialog
    t.set_editor_property("replace_existing", True)
    t.set_editor_property("save", True)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    return t.get_editor_property("imported_object_paths")   # Liste Pfade
```
Einheiten: UE = cm, glTF = m. Blender-Modelle ggf. ueber `UInterchangeGenericAssetsPipeline` "Offset Uniform Scale" (Header Zeile ~84, belegt) oder Actor-Scale 100 skalieren. Drohnen-Pivot im Schwerpunkt, Achse X vorne.

## 2. Farb-Randomisierung (Material)

glTF-Import erzeugt MaterialInstances vom Parent `M_Default` etc. Parameternamen (belegt, `Plugins/Interchange/Runtime/Source/Import/Public/Gltf/InterchangeGLTFMaterial.h` Z.55-60): Vektor `BaseColorFactor`, Skalar `MetallicFactor`, `RoughnessFactor`.
- Pro Drohne `MaterialInstanceDynamic` (MID) auf dem Mesh-Component; Parameter setzen:
```python
mid = mesh_comp.create_dynamic_material_instance(0, None)   # UPrimitiveComponent/MeshComponent-Funktion (ungeprueft in Python-Name)
mid.set_vector_parameter_value("BaseColorFactor", unreal.LinearColor(r,g,b,1))
mid.set_scalar_parameter_value("RoughnessFactor", 0.4)
```
- Editor-Szene (kein Play): MID ist transient und wird beim Rendern ueber Sequencer/MRQ nicht zuverlaessig uebernommen -> robuster: pro Drohne **MaterialInstanceConstant** per `unreal.MaterialEditingLibrary`/`AssetTools.create_asset(... MaterialInstanceConstantFactoryNew)` anlegen, `set_editor_property("parent", ...)`, `MaterialEditingLibrary.set_material_instance_vector_parameter_value(mic, "BaseColorFactor", color)`, dann `mesh_comp.set_material(0, mic)` (ungeprueft). Alternativ `CustomPrimitiveData` (`PrimitiveComponent.h:868`, belegt) - erfordert eigenes Master-Material mit `PrimitiveData`-Knoten.
- Ground-Truth-Segmentierung: eigenes Parameter `ObjectId` (Skalar) im Master-Material per CustomPrimitiveData; siehe Render-Dokument.

## 3. Rotoren

- `URotatingMovementComponent` (belegt: `Source/Runtime/Engine/Classes/GameFramework/RotatingMovementComponent.h`; `RotationRate` FRotator in Grad/s, `bRotationInLocalSpace`, `PivotTranslation`). Wirkt aber auf den **Owner-Root/UpdatedComponent**, nicht auf Kind-Komponenten -> pro Rotor ein eigenes Actor/Component noetig; im Editor-Sequencer-Render tickt es nur bei Play/PIE-aehnlichem Tick (ungeprueft fuer MRQ).
- **Empfehlung deterministisch:** Rotoren als eigene Sub-Meshes (aus Blender als separate Nodes exportieren) und ihren Yaw im **Sequencer** keyen (Rotation-Z-Channel, linearer Anstieg, `unreal.MovieSceneScriptingDoubleChannel.add_key`, Extrapolation `set_post_infinity_extrapolation(CYCLE_WITH_OFFSET)`, belegt in `MovieSceneScriptingDouble.h:366`). Gleiche Quelle wie Pfad = frame-exakt, kein Tick-Drift.
- Realistisch: bei 24-60 fps und ~10000 U/min Aliasing (Wagenrad-Effekt). Entweder Rotor-Mesh als halbtransparente Scheibe/Blur-Textur ab einer Drehzahlschwelle, oder pro Frame zufaelliger Yaw-Offset (Zufallsphase, Seed pro Frame).
- Motion Blur: Post-Process `bOverride_MotionBlurAmount/Max/TargetFPS` (belegt `Source/Runtime/Engine/Classes/Engine/Scene.h:1272-1278`). MRQ hat eigene Motion-Blur-/Temporal-Sample-Einstellung; fuer Detektor-Training meist: Blur aus fuer Basis-Set, ein zweites Set mit Blur (ungeprueft).

## 4. Pfade: Spline vs. Sequencer

**Empfehlung: Pfad in Python berechnen (Numpy, eigene Seeds/Crossings/Occlusion/Exit), als Transform-Keys in ein `LevelSequence` schreiben; GT-3D-Positionen exportiert Python direkt aus derselben Numpy-Tabelle.** Grund: Ein Quell-Datensatz, keine Spline-Neuparametrisierung, frame-genau, MRQ rendert das Sequence deterministisch.

- Spline-Variante (belegt, `Source/Runtime/Engine/Classes/Components/SplineComponent.h`): `AddSplinePoint(Position, ESplineCoordinateSpace, bUpdate)` Z.536, `GetLocationAtTime(Time, Space, bUseConstantVelocity)` Z.782, `GetLocationAtDistanceAlongSpline` Z.727, `GetSplineLength` Z.696. Nachteile: Zeit->Position haengt von Duration/Tangenten ab (Catmull-Rom, Overshoot), Spline-Ticks im Editor-Render ungeprueft; ein Actor mit Follow-Logik braucht Tick/Timeline. Nur sinnvoll fuer Vogel-Schleifen im Kreis.
- Sequencer-Variante (belegt `Plugins/MovieScene/SequencerScripting`; Extension-Libraries `MovieSceneSequenceExtensions.h` (`AddPossessable` Z.411, `SetDisplayRate` Z.107, `SetPlaybackStart/End` Z.210/228), `MovieSceneBindingExtensions.h` (`AddTrack` Z.154), `MovieSceneTrackExtensions.h` (`AddSection` Z.72), `MovieSceneSectionExtensions.h` (`GetChannelsByType`/`get_all_channels`)). Key-API `AddKey(FrameNumber, double, SubFrame, TimeUnit, Interpolation)` (`Private/KeysAndChannels/MovieSceneScriptingDouble.h:245`). Ein 3D-Transform-Section hat 9 Double-Channels: Reihenfolge Loc X,Y,Z, Rot X(Roll),Y(Pitch),Z(Yaw), Scale X,Y,Z (Reihenfolge laut Editor-UI, ungeprueft - beim ersten Lauf Kanalnamen via `ch.get_name()`/`channel_name` pruefen).
- Interpolation: dichte Keys pro Frame + `unreal.MovieSceneKeyInterpolation.LINEAR` (Enum-Name `EMovieSceneKeyInterpolation`, belegt) => Sequencer liefert exakt die Python-Werte, keine Spline-Ueberschwinger.

```python
import unreal
fps = 30
ls = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
    "SEQ_scene001", "/Game/Seq", unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
ls.set_display_rate(unreal.FrameRate(fps, 1)); ls.set_playback_start(0); ls.set_playback_end(n_frames)
actor = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector())
b = ls.add_possessable(actor)
tr = b.add_track(unreal.MovieScene3DTransformTrack)
sec = tr.add_section(); sec.set_range(0, n_frames)
ch = sec.get_all_channels()          # 9 Double-Channels
for f in range(n_frames):
    x,y,z,roll,pitch,yaw = path[f]   # numpy, cm / Grad
    for c, v in zip(ch[:6], (x,y,z,roll,pitch,yaw)):
        c.add_key(unreal.FrameNumber(f), v, 0.0, unreal.SequenceTimeUnit.DISPLAY_RATE,
                  unreal.MovieSceneKeyInterpolation.LINEAR)
```
(Python-Namen der Enums/Methoden `add_key`, `SequenceTimeUnit.DISPLAY_RATE`, `get_all_channels` abgeleitet - ungeprueft.)
- Alternativ ohne Level-Actor-Zustand: im Sequence direkt `unreal.LevelSequenceEditorBlueprintLibrary` / `MovieSceneSequenceExtensions.add_spawnable_from_class` (in 5.5+ als deprecated in Basisklasse, neue Variante liegt im `LevelSequenceEditorSubsystem`, belegt Z.421-433 Deprecation-Text).
- Gegenprobe der Kamera-3D-Positionen: `unreal.SequencerTools.get_bound_objects(world, seq, bindings, range)` (belegt `Plugins/MovieScene/SequencerScripting/Source/SequencerScriptingEditor/Public/SequencerTools.h:158`) + `export_level_sequence_fbx` (Z.174) liefert Welt-Transforms pro Frame; fuer GT reicht aber die Numpy-Tabelle.
- Verdeckung/Austritt: reine Pfadgeometrie (Occluder = StaticMeshActor an bekannter Position). Sichtbarkeit pro Frame in Numpy per Kamera-Projektion + Strahltest gegen Occluder-AABB berechnen und zusaetzlich per Instance-Segmentation (siehe Render-Doku) verifizieren.
- Rendern: Sequence mit Movie Render Queue (Python `unreal.MoviePipelinePIEExecutor` / `MoviePipelineQueueSubsystem`, ungeprueft hier) oder `SequencerTools.render_movie` (Z.130, `UMovieSceneCapture`).

## 5. Voegel / Stoerobjekte - was der Install mitbringt

Gesucht per `find` nach `*bird*|*boid*|*flock*|*swarm*` in `Engine/Plugins`, `Engine/Content`, `Templates`, `FeaturePacks`: **kein Treffer** (belegt, Namensscan; Inhalt der `.upack`-Archive nicht entpackt/geprueft).
- Niagara (`Plugins/FX/Niagara/Content`: Blueprints, DefaultAssets, DynamicInputs, Modules, ...) ohne Boids-Modul im Namen (ungeprueft inhaltlich; Niagara-Boids waeren sonst ein Fab-/Learning-Sample).
- Vorhanden, aber nur Primitive: `Content/BasicShapes` (Cube, Cone, Cylinder, Plane, Sphere), `Content/EngineMeshes` (`SM_Projectile`, `ParticleCube`, `Sphere`, `SkeletalCube` + Skeleton), `Content/Maps/Entry.umap`. Mass-System als Crowd-/Schwarm-Basis: `Plugins/Runtime/MassGameplay` (belegt vorhanden, kein Vogel-Content, Aufwand hoch).
- **Empfehlung:** Voegel/Distraktoren aus dem bestehenden Blender-Bestand (glTF) importieren (Abschnitt 1) und selbst animieren:
  - Vogel: Mesh mit 2 Fluegel-Bones oder 2 separate Fluegel-Meshes; Flap per Sequencer-Rotation (Sinus als dichte Keys, 5-12 Hz) + Pfad mit Wellenlinie (Numpy: Sinus-Offset in Z) + Gleitphasen; Schwarm = N Instanzen mit Phasen-/Pfadversatz (Numpy-Boids, offline, Keys wie Drohnen).
  - Sonstige (Ballon, Plastiktuete, Flugzeug klein, Insekt/Schmetterling, Blatt): statische Meshes, Pfad mit Rotation/Tumble; Unterscheidung per Klassen-ID in `ObjectId`/Annotation (Drohne=1, Vogel=2, sonstiges=3).
  - Quick-Fallback ohne Blender: `Sphere`/`Cone` skaliert als "Ballon"/"Segler" (nur Platzhalter, schwach realistisch).
- Optional: Skeletal-Vogel mit `AnimSequence` (Interchange importiert Animation aus glTF, `InterchangeGltfAnimation.cpp` belegt); Abspielen im Sequencer per `MovieSceneSkeletalAnimationTrack` (ungeprueft).

## 6. Offene Punkte / Risiken
1. Python-Plugin und Sequencer-Scripting aktivieren (`PythonScriptPlugin`, `SequencerScripting`, `EditorScriptingUtilities` existieren im Install, Projekt-`.uproject` muss sie listen).
2. Python-Namen (snake_case) der oben als "ungeprueft" markierten Funktionen beim ersten Lauf mit `dir(unreal.X)` bestaetigen.
3. glTF-Import-Material: Parent-Material (Opaque/Mask/Blend) pro Modell pruefen; falls `BaseColorFactor` nicht vorhanden (Textur statt Faktor), eigenes Master-Material nutzen.
4. Einheiten/Achsen (Blender Z-up m, UE Z-up cm, links-/rechtshaendig, glTF Y-up) einmalig mit Testwuerfel kalibrieren.
