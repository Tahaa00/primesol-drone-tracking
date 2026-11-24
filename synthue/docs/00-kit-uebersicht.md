# Drohnen-Szenen-Kit für UE 5.8.4

Was aus der Installation `C:\Program Files\Epic Games\ff` (Unreal Engine 5.8.4, Launcher-Build) wirklich gebraucht wird: zufällige Szenen, Sonne, Wetter, Drohnenflug, Video plus Masken.
Alles wird nur **referenziert**: Plugins werden im Projekt aktiviert, Engine-Code wird nicht kopiert (Unreal-EULA).

## 1. Benötigte Plugins (alle in `Engine/Plugins` vorhanden)

| Zweck | Plugin | Pfad |
|---|---|---|
| Zufällige Szene (Seed) | **PCG** | `PCG/PCG.uplugin` |
| Biome (Wald, Wiese, Fels) | PCGBiomeCore (+ PCGBiomeSample zum Abschauen) | `Experimental/PCGBiomeCore` |
| PCG aus Python steuern | PCGPythonInterop | `PCGInterops/PCGPythonInterop` |
| Sonne nach Datum/Uhrzeit/Ort | **SunPosition** (`/SunPosition/SunSky`) | `Runtime/SunPosition` |
| Wolkenprofile | Volumetrics | `Experimental/Volumetrics` |
| Regen/Schnee/Staub | Niagara | `FX/Niagara` |
| Wasser (Seen, Flüsse) | Water | `Experimental/Water` |
| Gelände | Landmass | `Experimental/Landmass` |
| Drohnenkamera | CineCameraRigs | `Experimental/CineCameraRigs` |
| Flugbahn per Skript | SequencerScripting | `MovieScene/SequencerScripting` |
| Video rendern | **MovieRenderPipeline** | `MovieScene/MovieRenderPipeline` |
| Masken/Objekt-IDs (Trainingslabels) | MoviePipelineMaskRenderPass | `MovieScene/MoviePipelineMaskRenderPass` |
| Niagara im Render korrekt | NiagaraMRQ | `FX/NiagaraMRQ` |
| Automatisierung | **PythonScriptPlugin**, EditorScriptingUtilities | `Experimental/PythonScriptPlugin`, `Editor/EditorScriptingUtilities` |
| Echte Koordinaten (optional) | GeoReferencing | `Runtime/GeoReferencing` |

Nicht gebraucht: MetaHuman, Datasmith, Chaos Cloth, Audio, Online usw.

## 2. Editierbare Variablen und ihre Engine-Gegenstücke

| Variable (`config.json`) | Engine-Objekt | Property |
|---|---|---|
| `seed` | `PCGComponent` | `seed`, dann `generate_local(True)` |
| `sun.month/day/hour`, `lat/lon` | Blueprint `SunSky` | `Month`, `Day`, `SolarTime`, `Latitude`, `Longitude` |
| `weather.fog_density` | `ExponentialHeightFogComponent` | `set_fog_density` |
| `weather.cloud_bottom_km/height_km` | `VolumetricCloudComponent` | `layer_bottom_altitude`, `layer_height` |
| `weather.precipitation` | Niagara-System (eigenes Asset) | spawnen / ausblenden |
| `drone.altitude_m/speed_ms/radius_m` | `CineCameraActor` + Level Sequence | Transform-Keys |
| `render.*` | Movie Render Queue | Auflösung, Frames, Ausgabeordner |

Engine-Assets, die mitgenutzt werden: `/SunPosition/SunSky`, Wolkenmaterialien unter `/Engine/EngineSky/VolumetricClouds/` und `Experimental/Volumetrics/Content/Sky/Materials/` (Profile für Morgen, Bewölkt usw.).
Regen/Schnee liefert die Engine nicht fertig: ein eigenes Niagara-System anlegen oder eins von Fab nehmen, den Pfad in `config.json` eintragen.

## 3. Ablauf

1. Neues leeres UE-5.8-Projekt anlegen und `DrohnenSzenen.uproject` aus diesem Ordner verwenden (aktiviert nur die Plugins oben).
2. Level bauen: Landschaft oder Gelände, ein `PCGVolume` mit eigenem Graph (Bäume, Felsen, Gebäude), `SunSky`, `VolumetricCloud`, `ExponentialHeightFog`.
3. `scripts/scene_gen.py` und `config.json` nach `<Projekt>/Content/Python/` kopieren.
4. Im Editor unter Output Log → Python: `import scene_gen; scene_gen.run()` (oder mehrere Läufe: `scene_gen.run(count=20)`).
   Jeder Lauf: neuer Seed → PCG neu erzeugen → Sonne und Wetter zufällig im Bereich → Flugbahn → MRQ-Job (PNG-Sequenz + Objekt-ID-Maske).

## 4. Hinweise

- Das Skript ist **noch nicht im Editor getestet**. Die API-Namen folgen der UE-5.x-Python-API, in 5.8 kann einzelnes abweichen. Fehlermeldungen im Output Log zeigen dann die genaue Stelle.
- Bereiche statt fester Werte: In `config.json` sind Wertebereiche `[min, max]` erlaubt; pro Lauf wird daraus zufällig gezogen, reproduzierbar über `seed`.
