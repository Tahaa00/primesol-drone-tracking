# 01 – Ground Truth / Labels in UE 5.8.4

Pfade relativ zu `C:\Program Files\Epic Games\ff\Engine\` (nur gelesen). "ungeprüft" = nicht im Quelltext belegt.
`MP` = `Plugins/MovieScene/MovieRenderPipeline`, `MASK` = `Plugins/MovieScene/MoviePipelineMaskRenderPass`.

## Empfehlung
1. **Primär: MRQ-Object-ID-Pass** (`UMoviePipelineObjectIdRenderPass`, "Object Ids (Limited)"), `IdType = Actor`, je Drohne ein Actor mit eindeutigem **Actor-Label** `drone_<trackid>`. Liefert Cryptomatte-EXR mit Coverage -> Box aus sichtbaren Pixeln.
2. **Gegenprobe: Custom Stencil** (Wert = Track-ID 1..255) + Tiefenvergleich im Post-Process-Material.
3. **Fallback-Box ohne Maske:** Pinhole-Projektion der 3D-Ecken in Python (kein `ProjectWorldToScreen`, s. 3).
4. **Tiefe:** Zusatz-Post-Process `MovieRenderQueue_WorldDepth` (32 Bit).

## 1. MRQ Object-ID-Pass
- Klasse: `MASK/Source/MoviePipelineMaskRenderPass/Public/MoviePipelineObjectIdPass.h`: `UCLASS(MinimalAPI, BlueprintType) class UMoviePipelineObjectIdRenderPass final : UMoviePipelineImagePassBase`. `UPROPERTY(EditAnywhere, BlueprintReadWrite)`: `IdType`, `bIncludeTranslucentObjects`. Python: `unreal.MoviePipelineObjectIdRenderPass`, `.id_type`, `.include_translucent_objects` (Namen aus UHT-Regel abgeleitet, ungeprüft ohne Editor-Lauf).
- Enum `EMoviePipelineObjectIdPassIdType` (`UENUM(BlueprintType)`, `MASK/.../Private/MoviePipelineObjectIdUtils.h`:23): `Full, Material, Actor, ActorWithHierarchy, Folder, Layer`. Python vermutlich `unreal.MoviePipelineObjectIdPassIdType.ACTOR` (ungeprüft).
- **ID-Schema** (`GenerateProxyIdGroup()`, `MoviePipelineObjectIdUtils.h`:113): Namensstring -> `HashNameToId()` (`Private/MoviePipelineHashUtils.h`:48; MurmurHash3_32 der UTF-8-Bytes, bei Exponent 0/0xFF `Hash ^= 1<<23`).
  - `Actor`: `InActor->GetActorLabel()`, Ordner ignoriert; alle Komponenten/Materialien eines Actors = 1 ID. **Gewünscht.**
  - `ActorWithHierarchy`: `<FolderPath>/<Label>`. `Full`: `<Folder>/<Label>.<Komponente>[<MatIdx>.<SectionIdx>]`.
  - Genutzt wird das **Label**, nicht `GetName()`. `AActor::SetActorLabel(FString, bool)` ist `UFUNCTION(BlueprintCallable)` (`Runtime/Engine/Classes/GameFramework/Actor.h`:2741) -> `actor.set_actor_label("drone_007")`. Label im Editor-Level vor PIE setzen; ob zur Laufzeit gespawnte Actors es behalten: ungeprüft.
- **Rendering:** `GetViewShowFlags()` (`MoviePipelineObjectIdPass.cpp`:132): `SetHitProxies(true)`, Unlit, kein Post-Process/Screen-Percentage. RT `PF_B8G8R8A8` (`CreateViewRenderTargetImpl`, Z.61). Pro Frame `UpdateManifestAccelerationData()` mappt HitProxy-Farbe -> Hash. Hit-Proxies sind tiefengetestet -> **nur sichtbare Pixel**; Verdeckung durch Bäume/Kreuzungen/Bildrand stimmt automatisch.
- **Nur Editor:** `MASK/MoviePipelineMaskRenderPass.uplugin`: Modul `"Type": "UncookedOnly"`, `EnabledByDefault: false`, Beschreibung "(Editor Only)". Plugin "Movie Render Queue Additional Render Passes" aktivieren. Ob `-game` mit Hit-Proxies geht: ungeprüft; Epic-Beispiele nutzen den PIE-Executor (s. 5).
- **Ausgabe** (`MoviePipelineObjectIdPass.cpp`:43-54, `MovieRenderOverlappedMask.cpp::FetchFinalPixelDataLinearColor` Z.431-530): 3 Layer `ActorHitProxyMask00/01/02`, je RGBA-Float: **R = ID_a (uint32-Bits als float), G = Coverage_a, B = ID_b, A = Coverage_b**. Layer 00 = Rang 1-2, 01 = Rang 3-4, 02 = Rang 5-6; Coverage auf Summe 1 normiert (max. 6 Einflüsse/Pixel = "Limited").
  - Ausgabe als **EXR**: `UMoviePipelineImageSequenceOutput_EXR` (`MP/Source/MovieRenderPipelineRenderPasses/Public/MoviePipelineEXROutput.h`:201), `bMultilayer` (Z.237, Default true Z.214). Kanalnamen `<Layer>.R/G/B/A` (`MoviePipelineEXROutput.cpp::GetChannelName`, Z.435-471). PNG ist ungeeignet (Float-IDs; Schluss aus Format, ungeprüft).
  - **Cryptomatte-Header** (`UpdateCryptomatteMetadata()`, `MoviePipelineObjectIdUtils.h`:348): `cryptomatte/<7hex>/manifest` (JSON `{"drone_007":"<hash8hex>",...}`), `/name`, `/hash`=`MurmurHash3_32`, `/conversion`=`uint32_to_float32`. Manifest wächst je Frame, enthält alle Actors mit Hit-Proxy plus `"default"` (Hintergrund).
- **ID -> Track-ID:** (a) Manifest aus EXR-Header lesen, `drone_<id>` parsen; (b) Hash selbst berechnen (Murmur3_32 + Exponent-Fix) – robuster, Trackliste ist bekannt.
- Grenzen: Translucent nur opak (`bIncludeTranslucentObjects`); keine AA/DoF/Motion-Blur im Pass -> `bDisableMultisampleEffects=True` am Deferred-Pass (`MoviePipelineDeferredPasses.h`:140). Foliage/ISM: `HInstancedStaticMeshInstance` -> Besitzer-Actor, also alle Instanzen = 1 ID -> Drohnen als **eigene Actors**, nie als ISM-Instanzen.
- Movie Render Graph: `UMovieGraphObjectIdNode` (`MASK/.../Public/Graph/MovieGraphObjectIdNode.h`; `IdType`, `SpatialSampleCount`, `bIncludeTranslucentObjects`, je `bOverride_*`), gleiche Technik. Python-Beispiel `MP/Content/Python/MovieGraphCreateConfigExample.py`.

## 2. Custom Depth / Stencil
- `Runtime/Engine/Classes/Components/PrimitiveComponent.h`: `bRenderCustomDepth` (Z.712), `CustomDepthStencilValue` (Z.862, 0-255), `CustomDepthStencilWriteMask` (Z.840). Setter `UFUNCTION(BlueprintCallable)` (Z.2092-2100): `SetRenderCustomDepth(bool)`, `SetCustomDepthStencilValue(int32)`, `SetCustomDepthStencilWriteMask(ERendererStencilMask)` -> Python `comp.set_render_custom_depth(True)`, `comp.set_custom_depth_stencil_value(7)`. Gilt je Komponente: alle Primitive-Komponenten der Drohne durchlaufen (`actor.get_components_by_class(unreal.PrimitiveComponent)`).
- Voraussetzung `r.CustomDepth = 3` (`Runtime/Engine/Private/SceneUtils.cpp`:14-22: 3 = Stencil-Writes an). MRQ setzt das nur selbst bei Stencil-Clip-Layern (`MoviePipelineDeferredPasses.cpp`:355-372) -> sonst Project Setting "Custom Depth-Stencil Pass = Enabled with Stencil" oder CVar per Config.
- **Limit:** 8 Bit -> 1..255 IDs (0 = Hintergrund) pro Clip, **ein** Wert je Pixel, kein Coverage/Antialiasing. CustomDepth hat eigenen Tiefenpuffer und ist nicht gegen die Szene verdeckt -> im Material `SceneTexture:CustomDepth <= SceneDepth + eps` prüfen, sonst gelten verdeckte Drohnen als sichtbar (Verhalten aus Engine-Wissen, im Quelltext ungeprüft). Szenentextur `PPI_CustomStencil`: `Runtime/Engine/Public/MaterialSceneTextureId.h`:65.
- **Maske rendern:** Post-Process-Material (Domain Post Process, *After Tonemapping*, Ausgabe Stencil/255) in `UMoviePipelineDeferredPassBase::AdditionalPostProcessMaterials` (`MoviePipelineDeferredPasses.h`:156; `FMoviePipelinePostProcessPass`: `bEnabled`, `Name`, `Material`, `bHighPrecisionOutput`, `bUseLosslessCompression`, Z.19-52). Mit `bDisableMultisampleEffects`. Material per Python bauen: ungeprüft, notfalls einmal von Hand speichern.

## 3. Fallback-Boxen per Projektion
- `UGameplayStatics::ProjectWorldToScreen(APlayerController const*, FVector, FVector2D&, bool)` (`Runtime/Engine/Classes/Kismet/GameplayStatics.h`:1462, `BlueprintPure`) und `APlayerController::ProjectWorldLocationToScreen` (`GameFramework/PlayerController.h`:742) brauchen einen PlayerController/Viewport; ob dessen View der MRQ-Kamera entspricht: ungeprüft -> **nicht verwenden**.
- Besser: Pinhole-Mathe in Python mit eigenen Kameradaten. `UCameraComponent::FieldOfView` = **horizontales** FOV (`Runtime/Engine/Classes/Camera/CameraComponent.h`:37-44; Hinweis: bei Vertical-FOV-Constraint, z. B. Sequencer, wird umgerechnet -> prüfen). `fx = (W/2)/tan(hFOV/2)` = 1662.77 px bei 1920 px/60°, `fy = fx`. UE: X vor, Y rechts, Z oben, cm.
- Box = Projektion der 8 Ecken der Drohnen-Bounding-Box, an Bild clippen; **ohne Verdeckung** -> nur Plausibilität (Maskenbox liegt innerhalb) und Fallback.

## 4. Visible-Pixel-Boxen aus EXR (Python außerhalb UE)
Pakete `OpenEXR`, `numpy` (Verfügbarkeit ungeprüft).
```python
import numpy as np, OpenEXR, Imath
def ue_id(name):                      # = HashNameToId; murmur3_32 z. B. mmh3.hash(s, signed=False)
    h = murmur3_32(name.encode("utf-8"))
    e = (h >> 23) & 0xFF
    return h ^ (1 << 23) if e in (0, 0xFF) else h
f = OpenEXR.InputFile("clip.0001.exr"); dw = f.header()["dataWindow"]
W, H = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
ch = lambda n: np.frombuffer(f.channel(n, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(H, W)
ids = {ue_id(f"drone_{t:03d}"): t for t in tracks}
cover = {t: np.zeros((H, W), np.float32) for t in tracks}
for L in ("ActorHitProxyMask00", "ActorHitProxyMask01", "ActorHitProxyMask02"):
    for idc, cc in ((L + ".R", L + ".G"), (L + ".B", L + ".A")):
        idv, cov = ch(idc).view(np.uint32), ch(cc)
        for h, t in ids.items():
            cover[t] += np.where(idv == h, cov, 0)
# je Track: m = cover[t] > 0.5 ; ys, xs = np.nonzero(m) ; left=xs.min(); top=ys.min(); w=xs.max()-left+1; h=ys.max()-top+1
```
- MOT: `frame,id,left,top,width,height,1,1,1`; YOLO: `0 cx/W cy/H w/W h/H`. Maske endet am Bildrand -> Frame-Exit automatisch geclippt. Mindestfläche (z. B. < 4 px = nicht labeln) als Projektregel festlegen.
- Float32 lesen (HALF verliert ID-Bits). Kanalnamen im Multilayer-/Einzel-EXR an 1 Frame prüfen (ungeprüft).

## 5. Passliste / Tiefe / Python-Gerüst
- Deferred-Klassen (`MP/Source/MovieRenderPipelineRenderPasses/Public/MoviePipelineDeferredPasses.h`): `UMoviePipelineDeferredPassBase` ("FinalImage"), `_Unlit`, `_DetailLighting`, `_LightingOnly`, `_ReflectionsOnly`, `_PathTracer`. Object-ID separat (MASK).
- **Tiefe:** `MoviePipelineDeferredPasses.cpp`:46-65 seedet `AdditionalPostProcessMaterials` mit `/MovieRenderPipeline/Materials/MovieRenderQueue_WorldDepth` (`bHighPrecisionOutput=true`) und `..._MotionVectors`, beide `bEnabled=false` -> auf True setzen. Weitere Assets in `MP/Content/Materials/`: `MovieRenderQueue_WorldNormal`, `_WorldPos`, `_AmbientOcclusion`, `MoviePipeline_StencilCutout`. Einheit/Kanal der Tiefe (vermutlich cm, R): ungeprüft (binäres .uasset).
- Gerüst (belegt durch `MP/Content/Python/MoviePipelineEditorExample.py`:98,159-169; `find_or_add_setting_by_class` = `UMoviePipelineConfigBase::FindOrAddSettingByClass`, `MoviePipelineConfigBase.h`:145; Output-Properties `MoviePipelineOutputSetting.h`:38-62):
```python
import unreal
cfg = job.get_configuration()
out = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
out.output_resolution = unreal.IntPoint(1920, 1080)
out.use_custom_frame_rate = True; out.output_frame_rate = unreal.FrameRate(30, 1)
out.file_name_format = "{sequence_name}.{frame_number}"
dp = cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
dp.disable_multisample_effects = True
for p in dp.additional_post_process_materials:        # Pfadzugriff ungeprüft (Soft-Object-Ptr)
    if "WorldDepth" in str(p.material):
        p.enabled = True
oid = cfg.find_or_add_setting_by_class(unreal.MoviePipelineObjectIdRenderPass)
oid.id_type = unreal.MoviePipelineObjectIdPassIdType.ACTOR
cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_EXR)
ex = unreal.MoviePipelinePIEExecutor(subsystem)
subsystem.render_queue_with_executor_instance(ex)      # UMoviePipelineQueueSubsystem, MoviePipelineQueueSubsystem.h:84
```

## Offene Risiken
1. Object-ID nur Editor/PIE (UncookedOnly), GPU nötig; Headless-/Batchlauf vor Serienproduktion mit 1 Clip testen.
2. Label statt Name: doppelte Labels verschmelzen IDs; zur Laufzeit gespawnte Drohnen müssen das Label tragen.
3. EXR-Lesen (Kanalnamen, Float32) und Python-Namen der MRQ-Klassen/Enums nicht ausgeführt -> Smoke-Test mit 1 Frame.
4. Stencil-Verdeckungstest und Material-Erzeugung per Python ungeprüft; 255-Limit.
5. FOV: horizontal 60 bei 1920x1080 per Testobjekt am Bildrand messen (CineCamera/Sequencer-Constraint).
