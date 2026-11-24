# 05 – Prozedurale Szenen (UE 5.8.4)

Wurzel: `C:\Program Files\Epic Games\ff` (schreibgeschuetzt; Assets in ein eigenes Projekt kopieren/migrieren).
Pfade relativ zu `Engine/Plugins/` (= `P/`) bzw. `Templates/`. Befund = aus Dateisystem/Headern gelesen; "ungeprueft" = nicht im Editor ausgefuehrt.

## 1. PCG-Kern (`P/PCG`, `EnabledByDefault: true`)
Header: `P/PCG/Source/PCG/Public/PCGComponent.h`
- `UPCGComponent.Seed` (int, Default 42, `BlueprintReadWrite`) -> Python `comp.set_editor_property("seed", n)`; `bActivated`.
- `GenerateLocal(bool bForce)` und `CleanupLocal(bool bRemoveComponents)` sind `UFUNCTION(BlueprintCallable)` -> Python `comp.generate_local(True)`, `comp.cleanup_local(True)`. Laut Header "will be delayed" = asynchron; nach dem Aufruf Editor-Ticks abwarten (Abschnitt 5).
- `Generate(bool)`/`Cleanup(bool)` sind die replizierten Varianten; offline reicht `*_Local`.
- `GetGraphInstance()` (PCGComponent.h ~Z.189) liefert `UPCGGraphInstance`; Header-Kommentar: Graph-Parameter am Component ueber die GraphInstance setzen. `SetGraph(UPCGGraphInterface*)` setzt den Graph.
- Actor mit Component: `PCGVolume` (`PCGVolume.h`, Property `PCGComponent`) -> `unreal.PCGVolume`; Volumen-Bounds = Generierungsgebiet.
- `GenerationTrigger` (`EPCGComponentGenerationTrigger::GenerateOnLoad / GenerateOnDemand / GenerateAtRuntime`): fuer Offline `GenerateOnDemand` + eigener Aufruf.

### Graph-Parameter aus Python
`P/PCG/Source/PCG/Public/Helpers/PCGGraphParametersHelpers.h`: `UPCGGraphParametersHelpers : UBlueprintFunctionLibrary` mit
`Set{Float,Double,Bool,Byte,Int32,Int64,Name,String,Enum,SoftObjectPath,SoftObject,SoftClass,Object,Class,Vector,Rotator,Transform,Vector4,Vector2D,Quaternion}Parameter(UPCGGraphInterface*, Name, Value)`, passende `Get...Parameter` und `IsOverridden`. Python-Name nach UE-Konvention `unreal.PCGGraphParametersHelpers` (ungeprueft, per `dir(unreal)` pruefen).
Voraussetzung: Der Graph definiert "User Parameters" mit passendem Namen/Typ. Override immer auf der **Instanz** (`comp.get_graph_instance()`), nicht auf dem Asset.

```python
import unreal
eas = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)   # EditorLevelLibrary ist deprecated (ungeprueft in 5.8)
vol = eas.spawn_actor_from_class(unreal.PCGVolume, unreal.Vector(0, 0, 0))
vol.set_actor_scale3d(unreal.Vector(200, 200, 50))               # Brush-Basis 100 cm -> 200 x 200 m
comp = vol.get_editor_property("pcg_component")
comp.set_graph(unreal.load_asset("/PCG/SampleContent/SimpleForest/PCGGraphs/SimpleForest"))  # Mount-Pfad ungeprueft
comp.set_editor_property("seed", 1234)
H = unreal.PCGGraphParametersHelpers
H.set_float_parameter(comp.get_graph_instance(), "Density", 0.4)   # nur falls Parameter im Graph existiert
comp.cleanup_local(True)
comp.generate_local(True)
```

## 2. PCGPythonInterop (`P/PCGInterops/PCGPythonInterop`, `EnabledByDefault: false`, braucht PythonScriptPlugin)
Kein Python-Zugriff *auf* PCG, sondern ein PCG-**Knoten**: `UPCGExecutePythonScriptSettings` ("Execute Python Script": inline / Input / Datei; `Public/Elements/PCGExecutePythonScript.h`) plus `UPCGPythonDataBridge` (`GetInputCollection`, `SetOutputCollection`, `AddToCollection(Data, PinLabel, Tags)`). Nur Editor-Modul `PCGPythonInteropEditor`. Fuer unser Seed-Skript nicht noetig; nuetzlich fuer eigene Punkt-Logik im Graph.
PCG-Klassen sind ohnehin per `unreal.PCG*` skriptbar; Beispiel `P/PCG/Content/Python/test_pcg_manage_asset.py` (`AssetToolsHelpers.get_asset_tools().create_asset(name, path, unreal.PCGGraph, None)`).
Weitere Interops: `PCGGeometryScriptInterop`, `PCGExternalDataInterop`, `P/Experimental/PCGInterops/PCGWaterInterop`, `...PCGInstancedActorsInterop`, `...PCGNaniteAssembliesInterop`.

## 3. Fertiger Starter-Wald (PCG-Beispiele)
`P/PCG/Content/SampleContent/`: `SimpleForest`, `HiGenForest`, `Grammar`, `FlatnessDetection`, `MeshSockets`, `SpawnPointsFromPoints`.
- `SimpleForest/PCGGraphs/SimpleForest.uasset`, `SimpleForestWorldRayHits.uasset`, Map `SimpleForest/SimpleForest.umap`
- Meshes `SimpleForest/Meshes/PCG_Tree_01|02|03`, `PCG_Boulder_02`, `PCG_Seedling_01`; Materialien `Materials/PCG_Foliage_01(_Inst, _Inst_wpo)`, `PCG_Trunk_01`, `PCG_Rocks`.
- `HiGenForest/HiGenGraph.uasset` + `HiGenForest.umap` (hierarchische Generierung, grosse Flaechen).
- Vorlagen `P/PCG/Content/GraphTemplates/TPL_Showcase_SimpleForest`, `TPL_Showcase_HierarchicalGenerationForest`, `TPL_Showcase_RuntimeGrassGPU`, `TPL_Showcase_ShapeGrammar`, `TPL_Sampler_Volume|Spline|SplineInterior|Texture|CollisionData`.
Empfehlung: erste Wald-Variante = `SimpleForest`-Graph auf PCGVolume, Seed variieren.

## 4. PCGBiomeCore + PCGBiomeSample (`P/Experimental/PCGBiomeCore`, `.../PCGBiomeSample`; beide `EnabledByDefault: false`, experimentell, v0.2)
Sample-Content `P/Experimental/PCGBiomeSample/Content/` (235 Dateien):
- **Biome** (`BiomeDefinitions/`, `BiomeAssets/`): `BroadleafForest`, `ConiferousForest`, `MountainForest`, `Desert`, `Landslide`; Children `Child_Boulder(2)`, `Child_Seedlings`, `Child_Desert_Seedlings`; `Specific/Specific_CropField_01` (Acker).
- **Meshes** (`Meshes/`): `PCG_Tree_01|02`, `PCG_Pine_01`, `PCG_Spruce_01`, `PCG_Sapling_01|02`, `PCG_Seedling_01|02`, `PCG_Boulder_01`, `PCG_Cactus_01`, GPU-Varianten `Meshes/GPURuntime/*`. **Keine Gebaeude**; Gras nur per GPU-Graph `BiomeGenerators/Runtime/GroundScatterGeneratorGraphGPU_*`.
- **Verteilung**: `Tiles/BiomesMap`, `Tiles/Flow_x*_y*`, `Tiles/SunExposure_x*_y*` (4x4), Generatoren `BiomeGenerators/ElevationLines`, `Shared_Trees`, `Shared_Rocks`, `SpatialNoise_FracBrownian2D`.
- Map `Maps/BiomeSampleLevel.umap` mit Landscape (LayerInfos `Land_`, `Mountain_`, `Shore_LayerInfo`) = Berge/Ufer/Land fertig.
- Core-Actors `P/Experimental/PCGBiomeCore/Content/Blueprints/`: `BP_PCGBiomeCore` (Hauptactor), `BP_PCGBiomeVolume`, `BP_PCGBiomeSpline`, `BP_PCGBiomeTexture`, `BP_PCGBiomeExclusionVolume|Spline`, `BP_PCGBiomeCore_Runtime(GroundScatter)`, `BP_PCGSpecificCropField`.
Brauchbar fuer Laub-/Nadelwald, Gebirge, Wueste, Feld. Schnee ist kein Biom: weisses Landscape-Material + `ConiferousForest` bauen (ungeprueft). Seed: PCGComponent des `BP_PCGBiomeCore` wie oben setzen (ungeprueft).

## 5. Generierung abwarten
`generate_local` kehrt sofort zurueck. Im Editor per `unreal.register_slate_post_tick_callback(fn)` ein paar Ticks warten bzw. `bGenerated` (Header Z.~403, Python-Name `generated` ungeprueft) pollen; Alternative `unreal.PCGSubsystem` (ungeprueft). Unter `-ExecutePythonScript` ohne Tick-Loop gegebenenfalls nicht fertig -> im Editor-Modus mit Tick-Callback arbeiten, dann Screenshot/Sequencer-Render.

## 6. Terrain (Landscape / Landmass)
- `Engine/Source/Runtime/Landscape/Classes/LandscapeProxy.h`: `LandscapeImportHeightmapFromRenderTarget(RT, bFromRG, EditLayerIndex)` (~Z.1574), `LandscapeImportWeightmapFromRenderTarget(RT, LayerName, EditLayerIndex)` (~Z.1581), `LandscapeExportHeightmapToRenderTarget` (~Z.1258): alle `BlueprintCallable`. Eine Python-Funktion zum **Neuanlegen** eines Landscape habe ich nicht gefunden (kein `UFUNCTION` in `Source/Editor/LandscapeEditor*`) -> ungeprueft, vermutlich nur UI/Level-Template.
- Einfachste Variante fuer variierten Boden: (a) `BiomeSampleLevel.umap` als Basis kopieren; (b) einmal ein Landscape per UI anlegen (Landscape-Modus > Import Heightmap, 16-bit PNG/RAW), dann Heightmap-Varianten per Python als RenderTarget importieren (Noise-Material mit Seed-Parameter); (c) Landmass (`P/Experimental/Landmass`, `EnabledByDefault` nicht gesetzt, Plugin aktivieren): `Content/Landscape/BlueprintBrushes/Brushes/LandmassBrush_ProceduralNoise`, `_Erosion`, `_Terraces`, `_TextureStamp`, `_MeshStamp`, `BrushManager` – Blueprint-Brushes, Noise-Seed per `set_editor_property` (ungeprueft).
- `Engine/Content/OpenWorldTemplate/LandscapeMaterial/M_ProcGrid(_Inst)`: nur Gitter-Material, kein Terrain.
- Ohne Landscape: flache Ebene + PCG-Surface-Sampler (`TPL_Sampler_Volume`) – ok fuer Feld/Dorf, nicht fuer Berge.

## 7. ProceduralVegetationEditor (`P/Experimental/ProceduralVegetationEditor`, `EnabledByDefault: false`)
Baeume aus Skeleton-Graphen (`UProceduralVegetation`). Presets `Content/SampleAssets/StarterContent/Presets/PVE_Preset_Leaf_Tree_01..04, _Pine_01, _Spruce_01|02, _Sapling_01, _Shrub_01, _Tropical_01`; Beispiele `ConiferTree_01`, `DeciduousTree_01`, `Deciduous_Shrub_01`, `Plant_01`, `Tree_European_Beech_01`, `Tree_Norway_Maple_01`, `Tree_Common_Hazel_01`, `Tree_European_QuakingAspen_01`; `WindSettings`; Map `SampleAssets/Maps/Asset_Zoo.umap`; `DefaultAssets/PCG/SeedPointScatter(_Inst)`. Relevanz: variantenreichere Baeume als PCG-Spawn-Meshes (Okklusion). Python-API fuer Baumgenerierung ungeprueft.

## 8. Water (`P/Experimental/Water`, `EnabledByDefault: false`)
`WaterBody{Lake,River,Ocean,Custom}Actor`, `WaterBodyExclusionVolume` (`Water/Source/Runtime/Public/`), Content `Materials/Meshes/Blueprints/Caustics`. Fuer Drohnen-Clips optional (See im Hintergrund); braucht Landscape-Einbindung, hoher Setup-Aufwand, Prio niedrig.

## 9. Gebaeude/Dorf – was die Installation hat
- **Kein `StarterContent`**: weder `Engine/Content/StarterContent` noch in `FeaturePacks/*.upack` (Suche "starter" in TP_ThirdPersonBP.upack: 0 Treffer, `unzip -l`). FeaturePacks = nur Gameplay-Templates (FirstPerson, ThirdPerson, TopDown, VehicleAdv, VR, HandheldAR).
- Einzige Architektur: `Templates/TemplateResources/Standard/ArchVis/Content/SampleScene/` (`SampleLevel.umap`, `Building/Meshes/BaseCol_001..007`, `CWall_001..010`, `CWall_Panels_*`, Materialien Glass/Aluminum/White) und `Templates/TP_AEC_ArchvisBP/Content/ArchvisProject/Levels/Exterior.umap`. Moderner Glas-Buerobau, **kein Dorf/Stadthaus**; hoechstens Stadt-/Industriekulisse.
- Weitere Template-Level (`Variant_Strategy`, `Variant_Combat`, `Variant_Shooter` ...) sind Greybox; `Templates/TemplateResources/Standard/Building` und `Geometry` nicht gelistet (ungeprueft).
- Konsequenz: Dorf/Stadt = Fab/Quixel (`Plugins/Fab`, `Plugins/MegascansPlugin` vorhanden; Download braucht Epic-Login) oder prozedural: PCG-Shape-Grammar (`TPL_Showcase_ShapeGrammar`, `SampleContent/Grammar`) mit Wuerfel-/Dach-Meshes aus `Engine/Content/BasicShapes` auf Spline/Volume, Hausmasse per Graph-Parameter randomisieren.

## 10. Szenen-Matrix (Vorschlag, ungeprueft)
| Szene | Boden | Vegetation/Objekte | Quelle |
|---|---|---|---|
| Wald | flach/huegelig | `SimpleForest` oder `BroadleafForest` | PCG-Sample / Biome |
| Nadelwald/Schnee | Landscape + weisses Material | `ConiferousForest`, `PCG_Spruce_01` | PCGBiomeSample |
| Berge | `BiomeSampleLevel`-Landscape | `MountainForest`, `Landslide` | PCGBiomeSample |
| Feld | flach | `Specific_CropField_01`, `Child_Seedlings` | PCGBiomeSample |
| Dorf/Stadt | flach | Shape-Grammar-Haeuser oder Fab | PCG Grammar / Fab |

Plugins im `.uproject` aktivieren: `PCG`, `PCGBiomeCore`, `PCGBiomeSample`, optional `PCGPythonInterop`, `Landmass`, `ProceduralVegetationEditor`, `PythonScriptPlugin`.
