# 03 – Sonne, Himmel, Wetter (UE 5.8.4)

Engine-Root `E` = `C:\Program Files\Epic Games\ff\Engine` (nur lesen). "ungeprüft" = nur aus Dateinamen/Strings/Headern abgeleitet, nicht im Editor ausgeführt.

## 1. Befunde (mit Belegen)
| Thema | Befund | Beleg |
|---|---|---|
| SunPosition | Plugin vorhanden, `EnabledByDefault:false` -> im Projekt aktivieren. Assets `/SunPosition/SunSky`, `/SunPosition/BP_SunPosition` | `E\Plugins\Runtime\SunPosition\Content\SunSky.uasset`, `SunPosition.uplugin` |
| SunSky-Variablen | In der uasset gefunden: `Latitude, Longitude, TimeZone, Year, Month, Day, SolarTime, NorthOffset, DSTEnable, bIsDaylightSavingTime, DSTStart/EndMonth/Day, DSTSwitchHour, Elevation, CorrectedElevation, Azimuth, SunriseTime`. Komponenten `DirectionalLight, SkyAtmosphere, SkyLight`; Funktion `UpdateSun`. Kein Intensitaets-/Farb-Parameter am BP (nur ueber Komponente). Typen/Sichtbarkeit ungeprueft | Strings-Scan der `SunSky.uasset` |
| Rechenfunktion | `USunPositionFunctionLibrary::GetSunPosition(Lat, Lon, TimeZone, bDST, Y, M, D, H, Min, S, out FSunPositionData)`; Struct hat `Elevation, CorrectedElevation (mit Refraktion), Azimuth` (float) | `E\Plugins\Runtime\SunPosition\Source\SunPosition\Public\SunPosition.h` Z.13-54 |
| Himmel-Komponenten | `USkyAtmosphereComponent`, `UVolumetricCloudComponent`, `UExponentialHeightFogComponent`, `UDirectionalLightComponent`, `ULocalFogVolumeComponent` mit Headern | `E\Source\Runtime\Engine\Classes\Components\*.h` |
| HDRI | Plugin `HDRIBackdrop` (`E\Plugins\Runtime\HDRIBackdrop`), BP `/HDRIBackdrop/Blueprints/HDRIBackdrop`, Variablen `Cubemap, Intensity, Rotation, ProjectionCenter, LightingDistanceFactor, UseCameraProjection, RecaptureSky`. 5 mitgelieferte 4k-HDRIs: `approaching_storm_4k, autumn_hockey_4k, circus_maximus_2_4k, misty_pines_4k, ostrich_road_4k` (Content/Textures). Materialien `MI_HDRI_Sky`, `MI_HDRI_Floor` | Strings der uasset-Dateien; BP liefert eigenen SkyLight (Kommentar "used by the built-in skylight source") |
| Wolken Engine | `/Engine/EngineSky/VolumetricClouds/m_SimpleVolumetricCloud` (+`_Inst`, Standard-Material der VolumetricCloud). Parameter: `Cloud_GlobalCoverage, Cloud_GlobalDensity, Cloud_AlbedoColor, CloudWind, Storm_AlbedoColor, Storm_LightningAnim/Clouds/Color/Masks/TexScale`; Texturparameter `Layout_CloudGlobalPattern, Layout_CloudHeightProfile, Layout_GlobalCloudMask, Noise_Texture3D` | `E\Content\EngineSky\VolumetricClouds\m_SimpleVolumetricCloud*.uasset` (String-Scan) |
| Wolken Volumetrics-Plugin | Experimentelle Prototypen, kein fertiges Wetter: `M_VolumetricCloud_03_MultipleProfiles_CF_Midday / _CF_ApproachingStorm / _ED_Storm`, `MI_VolumetricCloud_02_Profiles_PaintClouds_Morning`, BP `BP_Volumetric_Cloud_Layer`, `BP_Flat_Cloud_Layer`. Parameter dort anders (`Cloud 1 Height, Cloud 2 Density, Flowmap*`); Mount `/Volumetrics/...` ungeprueft. Empfehlung: nur als Optik-Referenz, Steuerung ueber Engine-Material | `E\Plugins\Experimental\Volumetrics\Content\Content\Sky\Materials\` |
| Regen/Schnee | **Nichts Fertiges shipped.** Suche nach `*rain* *snow* *weather* *precip* *wet*` in `E\**\*.uasset`: nur Landmass-`Snow` Terrain-Layer (`Plugins\Experimental\Landmass\...\MatLayers\Snow.uasset`) und `CloudWeatherTexture`. Water-Plugin hat keinen Regen. Niagara-Templates (`BlowingParticles, ConfettiBurst, DirectionalBurst`) sind Vorlagen, kein Regen | `find`-Lauf; kein `NS_*Rain*` |
| Level-Vorlage | `/Engine/Maps/Templates/TimeOfDay_Default.umap` (nutzt `m_SimpleVolumetricCloud_Inst`) – brauchbare Startszene mit Sonne/Atmosphaere/Wolken/Fog | `E\Content\Maps\Templates\TimeOfDay_Default.umap` |

## 2. Rezept
1. Plugins `SunPosition`, `HDRIBackdrop` (und optional `Volumetrics`) in der `.uproject` aktivieren; Level aus `TimeOfDay_Default` ableiten.
2. **Sonne exakt setzen (empfohlen, deterministisch):** `SunSky` nur als Container nutzen und `DirectionalLight` direkt drehen, oder eigenen Actor spawnen. Konvention (abgeleitet, **ungeprüft**): Licht scheint *von der Sonne weg*, daher `Rotator(pitch=-elevation, yaw=azimuth+180+north_offset, roll=0)`, wenn Azimut im Uhrzeigersinn ab Nord und Nord = +X. Einmal per Sichttest (Schattenrichtung) kalibrieren.
3. Alternativ Datum/Ort: `SunSky` Variablen `Latitude/Longitude/TimeZone/Year/Month/Day/SolarTime/NorthOffset` setzen, danach `UpdateSun` aufrufen (BP-Event, Python via `call_method("UpdateSun")` ungeprüft).
4. Himmel: SkyAtmosphere liefert Farbe aus Sonnenwinkel; Dunst/Wetter ueber Wolken-Material + Fog. Fuer fixes Himmelsbild: `HDRIBackdrop` mit `Cubemap`, dabei `SkyAtmosphere` + `VolumetricCloud` ausblenden (sonst doppelt) und `Directional light` passend zur HDRI-Sonne drehen.
5. Regen/Schnee: einmalig eigenes Niagara-System `NS_Rain`/`NS_Snow` bauen (GPU-Sprites, Ribbon/Stretched fuer Regen, an Kamera gebunden, User-Parameter `SpawnRate`, `WindVelocity`) oder Post-Process-Material mit Streifen; per `NiagaraComponent.set_niagara_variable_float("User.SpawnRate", x)` steuern (Name ungeprüft). Nasse Boeden: Materialparameter/MPC `Wetness` im eigenen Boden-Material (Material Parameter Collection) – nichts Fertiges vorhanden.

## 3. Python-Snippets (Editor, `unreal`-Modul; Namen aus Headern, ungeprüft ausgeführt)
```python
import unreal
W = unreal.EditorLevelLibrary  # ggf. EditorActorSubsystem nutzen
def first(cls):
    return unreal.GameplayStatics.get_all_actors_of_class(unreal.EditorLevelLibrary.get_editor_world(), cls)[0]

def set_sun(elev, azim, intensity, color, north_offset=0.0, temp=None):
    a = first(unreal.DirectionalLight)
    a.set_actor_rotation(unreal.Rotator(roll=0, pitch=-elev, yaw=azim + 180 + north_offset), False)
    c = a.get_component_by_class(unreal.DirectionalLightComponent)
    c.set_intensity(intensity)                      # lux
    c.set_light_color(unreal.LinearColor(*color), True)
    if temp: c.set_use_temperature(True); c.set_temperature(temp)
    c.set_atmosphere_sun_light(True)

def set_fog(density, falloff, vol=True, ext=1.0, color=(0.45,0.55,0.7,1), maxop=1.0):
    f = first(unreal.ExponentialHeightFog).component
    f.set_fog_density(density); f.set_fog_height_falloff(falloff)
    f.set_volumetric_fog(vol); f.set_volumetric_fog_extinction_scale(ext)
    f.set_fog_inscattering_color(unreal.LinearColor(*color)); f.set_fog_max_opacity(maxop)

def set_clouds(coverage, density, bottom=6000.0, height=6000.0, albedo=(1,1,1,1)):  # Einheiten: km? -> Header: Layer* in km
    vc = first(unreal.VolumetricCloud).get_component_by_class(unreal.VolumetricCloudComponent)
    vc.set_layer_bottom_altitude(bottom/1000.0); vc.set_layer_height(height/1000.0)   # in km (Header), ungeprüft
    mid = vc.get_editor_property("material")
    mid = unreal.MaterialInstanceDynamic if False else mid   # ggf. MaterialInstanceConstant per Editor-Lib setzen:
    unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(mid, "Cloud_GlobalCoverage", coverage)
    unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(mid, "Cloud_GlobalDensity", density)
    unreal.MaterialEditingLibrary.set_material_instance_vector_parameter_value(mid, "Cloud_AlbedoColor", unreal.LinearColor(*albedo))
```
Hinweise: Wolkenmaterial als eigene `MaterialInstanceConstant`-Kopie von `m_SimpleVolumetricCloud_Inst` ablegen und je Preset ueberschreiben (nie das Engine-Asset aendern). Wolkenparameter auch zur Laufzeit per `MaterialInstanceDynamic` setzbar. SkyAtmosphere: `RayleighScatteringScale`, `MieScatteringScale`, `MieAnisotropy`, `AerialPespectiveViewDistanceScale`, `HeightFogContribution`, `GroundAlbedo` per `set_editor_property`. HDRI: `HDRIBackdrop` Actor `set_editor_property("Cubemap", tex)`, `("Intensity", 1.0)`, `("Rotation", yaw)` (BP-Variablen, ungeprüft). Sonne per Datum: `unreal.SunPositionFunctionLibrary.get_sun_position(lat, lon, tz, dst, y, m, d, h, mi, s)` -> Struct (ungeprüft Rueckgabeform in Python).

## 4. Preset-Vorschlag (Startwerte, ungeprüft – visuell abstimmen)
Sonnenintensitaet in Lux (Standard UE ~10 lux-Skala; bei aktivem Auto-Exposure bleiben hohe Werte ok, bei fester Belichtung EV100 ≈ 14 tags / 9 abends setzen).
| Preset | Elev/Azim | Sonne (lux, Temp K) | Cloud Coverage / Density | Fog Density / Falloff / Vol.Ext | Niederschlag |
|---|---|---|---|---|---|
| clear | 55 / 150 | 100000 / 6500 | 0.15 / 0.4 | 0.002 / 0.2 / 0.5 | – |
| overcast | 45 / 150 | 20000 / 7000, SkyLight-Intensitaet 1.5 | 0.9 / 1.0 | 0.01 / 0.15 / 1.0 | – |
| fog | 25 / 120 | 8000 / 6500 | 0.5 / 0.6 | 0.08 / 0.05 / 3.0, `VolumetricFogDistance` 6000, `FogMaxOpacity` 1.0 | – |
| rain | 40 / 150 | 12000 / 7500, SkyAtmosphere `MieScatteringScale` 1.5 | 1.0 / 1.2, `Cloud_AlbedoColor` dunkelgrau (0.35) | 0.02 / 0.1 / 1.5 | NS_Rain SpawnRate hoch, Boden Wetness 0.8 |
| snow | 35 / 150 | 15000 / 7500 | 0.95 / 0.9 (hell, Albedo 0.8) | 0.03 / 0.08 / 2.0 | NS_Snow SpawnRate mittel, Boden-Weiss (Landmass `Snow`-Layer als Idee) |
| sunset | 4 / 260 | 8000 / 3200 (warm) | 0.35 / 0.6 | 0.004 / 0.15 / 1.0, `DirectionalInscatteringExponent` 16 | – |
Nacht/Daemmerung: Sonne < -6 deg + Mond-DirectionalLight (Intensitaet ~0.3 lux) – ungeprüft; Sterne `T_Sky_Stars` liegt in `E\Content\EngineSky`.

## 5. Offen / Risiken
- Elevation/Azimut-Konvention (Yaw-Offset) und Einheit der Cloud-Hoehe (km laut Header-Kommentar erwartet) zuerst per Testbild pruefen.
- Python-Zugriff auf BP-Variablen von `SunSky`/`HDRIBackdrop` nur per `set_editor_property` auf Actor; Namen aus String-Scan.
- Rain/Snow-Niagara und nasse Materialien muessen selbst gebaut werden (nichts im Engine-Install, auch nicht in Water/PCGBiomeSample per Namenssuche).
- SkyAtmosphere + HeightFog + Cloud-Parameter interagieren (Auto-Exposure!) – bei Detektionsdaten feste Belichtung loggen.
