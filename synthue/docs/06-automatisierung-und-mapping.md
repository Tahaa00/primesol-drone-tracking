# 06 – Headless-Automatisierung und Config-Mapping (Unreal 5.8.4)

Kürzel: `UE` = `C:\Program Files\Epic Games\ff\Engine` (schreibgeschützt), `S3D` =
`...\hackathon-drone-tracking\.claude\worktrees\synth-generator-884349\synth3d` (schreibgeschützt).
Belegt = Quelle gelesen. "ungeprüft" = nicht ausgeführt bzw. nicht im Quelltext gefunden.

## 1. Headless-Betrieb in dieser UE-Installation

### 1.1 Executables
- `UE\Binaries\Win64\UnrealEditor-Cmd.exe` und `UnrealEditor.exe` vorhanden (belegt, `ls`).
- Es gibt kein Projekt im Install; wir brauchen ein eigenes `.uproject` (z. B. `drohnen.uproject`).
- Alle Aufrufe ungeprüft ausgeführt: es wurde nichts gestartet, nur Quelltext gelesen.

### 1.2 Python-Skript beim Start (Editor, ein Prozess je Batch)
Quelle: `UE\Plugins\Experimental\PythonScriptPlugin\Source\PythonScriptPlugin\Private\EditorUtilities\EditorPythonExecuter.cpp`
- `-ExecutePythonScript="<pfad.py> arg1 \"arg mit leerzeichen\""` (Z. 147-166, Tabelle der Quoting-Regeln im Kommentar).
  Das Plugin trennt am `.py`; Pfade mit Leerzeichen sind erlaubt. Arme-Mann-Parameter: Args im String, im Skript `sys.argv`.
- Verboten in Commandlets (Z. 191: "Use -run=PythonScript instead"), erzwingt Python-Support (Z. 195).
- Alternativ Commandlet: `UnrealEditor-Cmd.exe drohnen.uproject -run=PythonScript -Script="C:/x/gen.py arg"`
  (`...\Private\PythonScriptCommandlet.cpp` Z. 15-30: parst `-Script=` manuell, `-Script argument not specified` -> Exit -1;
  ruft `ForceEnablePythonAtRuntime`). Commandlet hat keinen Renderer/RHI-Fenster -> für reine Szenen-/Daten-Aufbauten
  (Sequence erzeugen, JSON schreiben) geeignet, für Rendern ungeprüft.
- Empfohlene Kommandozeile (ungeprüft, zusammengesetzt aus belegten Teilen):
  `UnrealEditor-Cmd.exe C:\proj\drohnen.uproject /Game/Maps/Dorf -ExecutePythonScript="C:/kit/ue/run_clip.py C:/kit/clips/crossing.yaml" -unattended -nopause -nosplash -stdout -FullStdOutLogOutput`
  (`-unattended`, `-nopause`, `-nosplash`, `-stdout` sind übliche UE-Flags, hier nicht gegrept -> ungeprüft).

### 1.3 Movie Render Queue (MRQ) per Kommandozeile
Quelle: `UE\Plugins\MovieScene\MovieRenderPipeline\Source\MovieRenderPipelineCore\Private\MovieRenderPipelineCommandLine.cpp`
(belegt, `FParse::Value`-Zeilen):
| Argument | Zeile | Bedeutung |
| --- | --- | --- |
| `-LevelSequence=/Game/Seq/Clip.Clip` | 148 | Sequence-Asset |
| `-MoviePipelineConfig=/Game/Cfg/Cfg.Cfg` oder absoluter Pfad zu exportiertem JSON | 153 | Preset (Kommentar Z. 150-152) |
| `-MoviePipelineLocalExecutorClass=/Script/Modul.Klasse` | 159 | Executor überschreiben |
| `-MoviePipelineClass=/Script/Modul.Klasse` | 164 | Pipeline überschreiben |
| `-ExecutorPythonClass=/Engine/PythonTypes.<Klasse>` | 310 | nötig, wenn Executor `MoviePipelinePythonHostExecutor` (Fehlermeldung Z. ~318) |
| `-MovieSceneCaptureType`, `-MovieSceneCaptureManifest` | 174/183 | Legacy-Pfad (MovieSceneCapture) |
- Jedes der ersten vier Argumente genügt, damit `IsTryingToRenderMovieFromCommandLine` true wird (Z. 144-170).
- Die Pflicht zu `-game` ist im Quelltext auskommentiert (Z. 29-35), die Meldung sagt aber weiter "must be performed in -game mode".
  Konservativ: `-game` verwenden (ungeprüft, ob ohne `-game` im Editor-Cmd sauber läuft).
- Kein MRQ-Argument im Quelltext für Auflösung/Ausgabeordner: beides steckt im Config-Asset/JSON
  (`UMoviePipelineOutputSetting`, `...\MovieRenderPipelineCore\Public\MoviePipelineOutputSetting.h`). Pro Clip also
  entweder JSON je Clip schreiben oder die Queue per Python bauen (1.4).
- `-windowed`, `-RenderOffscreen`, `-ResX/-ResY`: `-RenderOffscreen` ist im Engine-Source (`Engine\Source\Runtime`) nicht
  gefunden -> ungeprüft (Linux/Vulkan-Flag, unter Windows evtl. wirkungslos). Unter Windows braucht MRQ eine GPU/RHI;
  "headless" heißt hier: Fenster ohne Nutzerinteraktion, kein echter GPU-loser Betrieb.

### 1.4 Eigenes Python-Rendern (empfohlen, ein Prozess für mehrere Clips)
- Skript über `-ExecutePythonScript`, baut `unreal.MoviePipelineQueue`/`MoviePipelineExecutorJob`, nutzt
  `unreal.MoviePipelinePIEExecutor` (Executor liefert Fertig-Callback). Klassen/Namen zur Laufzeit per `dir(unreal)` prüfen -> ungeprüft.
- Executor-Variante ohne Editor-UI: `UMoviePipelinePythonHostExecutor` (CDO `executor_class` oder `-ExecutorPythonClass=`), belegt in
  `MovieRenderPipelineCommandLine.cpp` Z. 295-325 (nur Editor-Builds/`-game`).
- Pass für Masken: `UMoviePipelineObjectIdRenderPass` ("Object Ids (Limited)"), Datei
  `UE\Plugins\MovieScene\MoviePipelineMaskRenderPass\Source\MoviePipelineMaskRenderPass\Public\MoviePipelineObjectIdPass.h`
  (Id-Typ `IdType`, Option für transluzente Objekte, Z. 41-43). Es ist auf wenige Ids begrenzt ("Limited"); Alternativen
  Custom-Stencil-Pass / eigene Id-Materialien: ungeprüft.
- Weitere Ausgabe-Klassen (belegt, Dateinamen): `MoviePipelineImageSequenceOutput`, `MoviePipelineEXROutput`,
  `MoviePipelineWaveOutput`, `MoviePipelineCommandLineEncoder` (externer ffmpeg-Aufruf, Einstellungen in
  `MoviePipelineCommandLineEncoderSettings.h`), unter `...\MovieRenderPipelineRenderPasses\Public` bzw. `...Core\Private`.

### 1.5 Laufenden Editor fernsteuern
Quelle: `UE\Plugins\Experimental\PythonScriptPlugin\Content\Python\remote_execution.py` (belegt).
- Klasse `RemoteExecution` (Z. 45), `start()` Z. 68, `remote_nodes` Z. 59, `open_command_connection(node_id)` Z. 93,
  `run_command(command, unattended=True, exec_mode=MODE_EXEC_FILE, raise_on_failure=False)` Z. 111, `stop()` Z. 75.
- Standard: Multicast `239.0.0.1:6766`, Bind `127.0.0.1`, TTL 0 (Z. 24-26) – muss zu den Projekteinstellungen passen.
- In UE per Projekt-Setting `PythonScriptPluginSettings.bRemoteExecution` (`...Private\PythonScriptPluginSettings.h` Z. 128,
  UI "Enable Remote Execution?"). Standardwert nicht gefunden -> ungeprüft; in `DefaultEngine.ini` unter
  `[/Script/PythonScriptPlugin.PythonScriptPluginSettings]` `bRemoteExecution=True` setzen (Sektionsname ungeprüft).
- Nutzen: Editor einmal starten (Shader-Cache warm), dann viele Clips per `run_command` schicken -> spart Startzeit.
  Nachteil: kein sauberes Exit-Code-Signal, Fehler über Rückgabe/Log lesen.

## 2. Mapping synth3d-Config -> Unreal

Quellen S3D: `README.md` (Tabelle "Shot factors", Z. ~88-180), `world/env_presets.yaml` (`defaults:`-Block Z. 3-40),
`presets/demo3d.yaml`, `shots/*.yaml`. Zielvorgabe: gleiche YAML-Keys, ein Mapper `ue/apply_clip.py` ruft UE-Python-API.
Alle UE-Klassenangaben sind Standardwissen der UE-Python-API und hier NICHT gegen die Doku geprüft -> ungeprüft.

| synth3d-Key | UE-Gegenstück |
| --- | --- |
| `scene` (base_village) | Level-Asset `/Game/Maps/<scene>`; `world_manifest.json` (Kamera-/Objekt-Bounds) wird aus Level per Skript neu exportiert |
| `seed` | Python `random.Random(seed)` im Mapper; UE-Seite deterministisch halten (kein Chaos/Niagara-Zufall ohne festen Seed) |
| `engine` EEVEE/CYCLES | entfällt; UE Lumen/Path Tracer (`MovieGraphPathTracerPassNode.cpp` existiert); `samples` -> MRQ Spatial/Temporal Samples |
| `scenario`, `look` | reine Metadaten -> Mapper, nach `conditions.json` |
| `env.preset` / `time_of_day` | Presets in `world/env_presets.yaml` -> eine UE-Tabelle (DataAsset/JSON) mit Sun-Rotation, Intensität, SkyAtmosphere, Fog, Cloud-Werten |
| `env.sky`, `hdri_name`, `hdri_strength`, `hdri_rotation_deg` | `SkyLight` (Cubemap `HDRI`) + `SkyAtmosphere`; Intensität/Rotation am SkyLight; HDRI-Import nach UE-Cubemap nötig |
| `env.sun_elevation_deg/azimuth_deg` | `DirectionalLight` Rotation (Pitch = -Elevation, Yaw = Azimut) |
| `env.sun_strength/color/angle_deg` | `DirectionalLight.intensity/light_color/source_angle` |
| `sun_rel_azimuth_deg`, `sun_disc*`, `glare`, `lens_flare` | Yaw relativ zur Kamera im Mapper; Sonnenscheibe via `SkyAtmosphere`; Glare/Bloom und Lens Flare im PostProcessVolume |
| `env.clouds` | `VolumetricCloud` (Dichte/Coverage) oder Material-Parameter; Version nicht geprüft |
| `env.fog` / `fog_density` (0-0,05) | `ExponentialHeightFog.fog_density` (Skalierung 0-0,05 vermutlich übernehmbar, Wert-Mapping ungeprüft) |
| `env.rain` / `rain.intensity` / `rain.streak_length` | Niagara-Regensystem an der Kamera (`NiagaraComponent`), alternativ Post-Process außerhalb UE (Streaks per ffmpeg); in S3D selbst teils `stub` |
| `env.wind`/`tree_sway`/`wind_freq_hz` | Foliage-Wind (`SpeedTree`/Material "Pivot-Painter"-Wind) oder Skelettale Bäume; Amplitude/Frequenz als Material-Parameter -> ungeprüft |
| `env.exposure`, `hazards.exposure` | `PostProcessVolume` `auto_exposure_bias` bzw. Kamera-Exposure-Compensation |
| `camera.spot` (cam_street) | `CineCameraActor`-Name aus Level, per Tag gesucht |
| `camera.fov`, `height`, `pan`, `tilt` | `CineCameraComponent` Filmback/Focal-Length (HFOV 60 deg -> Brennweite aus Sensorbreite), Actor-Z, Rotations-Keyframes in LevelSequence |
| `camera.resolution`, `fps`, `duration` | `MoviePipelineOutputSetting` (Output-Auflösung), Sequence-Display-Rate und Playback-Range |
| `hazards.shake` | Kamera-Rotations-Keyframes mit Seed-Rauschen (im Mapper) oder `CameraShake`; Mapper empfohlen (deterministisch) |
| `hazards.motion_blur`, `hazards.shutter` | MRQ Anti-Aliasing-Setting + `Shutter Angle` (Camera-Setting-Node `MovieGraphCameraNode.h`); Blender-shutter 0,45 Frame = 162 Grad |
| `camera.lens_dirt` / `lens_drops` | UE `PostProcessVolume` Lens-Dirt-Maske (Bloom Dirt Mask) oder Material-Overlay; Alternative: Post-Process außerhalb UE (wie `S3D\post_fx.py`, hält Label-Regeln konsistent) |
| `hazards.noise` | Post-Process außerhalb UE (ffmpeg, wie `_noise` in `S3D\make_scene.py` Z. 164-174) |
| `camera.rolling_shutter`, `readout_ms` | Post-Process außerhalb UE (Zeilenversatz auf RGB UND Maske, wie `S3D\post_fx.py`/`masks.post_process`); UE hat keinen nativen Rolling Shutter |
| `drones[].model` (x500, cf2, mavic, fpv, hex) | Static-/Skeletal-Mesh-Assets je Airframe, Actor per `EditorLevelLibrary`/`unreal.EditorActorSubsystem` gespawnt |
| `drones[].colour`, `colour_variation` | Dynamic Material Instance, Parameter "Tint" (RGB, Seed-Jitter im Mapper) |
| `drones[].wingspan_m`/`size`, `size_variation` | Actor-Scale = Wunsch-Spannweite / Mesh-Spannweite (cm-Einheit in UE beachten: 1 m = 100 UU) |
| `drones[].speed`, `start_time`, `path[]` (pos/behind/through_tree/exit/enter/cross_*) | Pfadplaner bleibt Python (kann `S3D\shotpath.py` wiederverwenden, Koordinaten Blender Z-up m -> UE Z-up cm, Y-Achse spiegeln); Ergebnis als Transform-Keyframes in der LevelSequence |
| `path[].dist_m`, `alt_m` | im Planer; Objekt-Bounds (`behind`, `through_tree`) aus aus UE exportiertem `world_manifest.json` |
| `distractors.birds/flying/legacy` | animierte Meshes (Skeletal Mesh mit Flügelschlag) oder einfache Meshes mit Transform-Keys; unmarkiert für Labels |
| `obstacles.toggle/add/extra` | Actor `set_actor_hidden_in_game` per Manifest-ID/Tag; `extra`: Pole/Tree/Power-Line-Blueprints spawnen |
| `look: same` | Mapper klont erstes Modell/Material |

## 3. Mapping Ausgabedateien (Format bleibt identisch)

Writer-Quelle: `S3D\make_scene.py` Z. 214-283, Boxen `S3D\labels.py` Z. 24-37, Schwelle `MIN_VISIBILITY = 0.30`.

| Datei | Format in synth3d | UE-Pipeline |
| --- | --- | --- |
| `clips/<n>/frames/NNNNNN.jpg` | 6-stellig, 1-basiert, JPEG | MRQ JPG-Sequenz (`MoviePipelineImageSequenceOutput`); Dateiname per `{frame_number}`-Format auf 6 Stellen/Start 1 prüfen (Platzhalter ungeprüft) oder in Nachbearbeitung umbenennen |
| `clips/<n>/clip.mp4` | H.264 yuv420p via ffmpeg `encode_video` | ffmpeg außerhalb UE aus den JPGs (identisch zu S3D), nicht MRQ-Encoder |
| `clips/<n>/gt.txt` | `frame,id,left,top,w,h,1,1,1` (MOT, 1-basiert, int-Pixel) | aus Masken-Pass: ID-Maske je Frame + Solo-Silhouette -> Sichtbarkeitsbruch >= 0,30 -> Box; reine Python-Auswertung, `Box.mot()` 1:1 kopieren |
| `yolo/images`, `yolo/labels`, `yolo/data.yaml` | Klasse 0, Frames 1, 6, 11 ..., `cx cy w h` auf 6 Stellen, `names: {0: drone}` | Python aus denselben Boxen; Format-Code aus `Box.yolo()` kopieren |
| Masken (`_masks_*` temporär, Ids je Drohne/Occluder) | ID-Pass, Solo-Silhouette | `UMoviePipelineObjectIdRenderPass` oder Custom-Stencil-Pass (Id je Drohne = Stencil-Wert); Solo-Pass = zweiter Render mit nur einer Drohne sichtbar, gleiche Pixelskala. Tiefengetestet, Foliage-Cutout muss im Id-Material gleich sein -> Risiko, ungeprüft |
| `visibility.csv` | `frame,id,visible_frac,in_frame_frac` (6 Nachkommastellen) | Python aus Maskenpixeln / Solo-Pixeln und Clip gegen Bildrand |
| `conditions.json` | Clip-Config + `drones`, `factor_status`, `visible_fraction_stats`, `hidden_intervals`, `timing`, `env_applied` | Mapper schreibt dieselben Schlüssel; UE-spezifisch `engine: "UE5.8.4"`, `factor_status` je Key (done/stub/postprocess) |
| `preview/`, `strip.jpg`, `contact_sheet.jpg` | ffmpeg-Boxen/Zeitleiste | unverändert aus S3D-Code per ffmpeg (nicht UE) |

## 4. Empfohlene Prozessstruktur

1. `build_clip.py` (UE, `-ExecutePythonScript`): YAML lesen -> Level laden -> Aktoren/Env setzen -> LevelSequence schreiben -> MRQ-Queue
   mit JPG (RGB) + ID-Pass -> rendern -> Exit-Code ungleich 0 bei Fehler.
2. `postprocess.py` (normales Python, kein UE): Boxen, `gt.txt`, YOLO, `visibility.csv`, `conditions.json`, ffmpeg-Video, Rolling Shutter,
   Rauschen. Wiederverwendbar aus S3D (nur lesen/kopieren, nicht verändern).
3. Orchestrator (Python): je Clip ein UE-Prozess, oder ein Editor mit `RemoteExecution` für viele Clips.

## 5. Offene Punkte / ungeprüft
- Kein Aufruf wurde ausgeführt; Kommandozeilen sind aus Quelltext abgeleitet.
- `-RenderOffscreen`, `-unattended`, `-nopause`: im Engine-Source nicht gefunden.
- Standardwert `bRemoteExecution`, ini-Sektionsname und tatsächliche Python-Klassennamen für MRQ/Sequencer.
- Dateinamen-Format 6-stellig/1-basiert in MRQ, Genauigkeit des ObjectId-Passes bei kleinen Drohnen (14-36 px) und Foliage-Cutouts.
- Shutter-Mapping (0,45 Frame = 162 Grad) und Fog-Skalierung nur rechnerisch hergeleitet.
