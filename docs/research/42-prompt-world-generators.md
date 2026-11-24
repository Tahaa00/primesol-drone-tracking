# 42 - Prompt-to-3D-world generators as scene sources

Source: Gemini via agy, checked by Claude Sonnet against primary sources (GitHub LICENSE files via API, READMEs, official docs). Checked 2026-11-24. Legend: ✱ = corrected vs Gemini, UNVERIFIED = no primary source found, not to be quoted in the pitch.

## Verified table

| Tool (org) | Open? | Licence (LICENSE file) | Output | VRAM (README) | Repo |
|---|---|---|---|---|---|
| HunyuanWorld-1.0 (Tencent) | code+weights | Tencent HunyuanWorld-1.0 Community, EU/UK/KR excluded, ✱ 1M MAU cap | pano; layered mesh `.ply` (+ optional `.drc`) ✱ no `.obj` | ✱ no number; "Lite runs on 4090"; "<17 GB" UNVERIFIED | Tencent-Hunyuan/HunyuanWorld-1.0 |
| HunyuanWorld-Voyager | code+weights | own Community licence, EU/UK/KR excluded, 1M MAU | RGB-D video + point-cloud | ✱ min 60 GB (540p), 80 GB recommended (not 24) | Tencent-Hunyuan/HunyuanWorld-Voyager |
| HunyuanWorld-Mirror | code+weights | own Community licence, EU/UK/KR excluded, 1M MAU | `gaussians.ply`, points, depth, normals | UNVERIFIED (16-24 GB not in README) | Tencent-Hunyuan/HunyuanWorld-Mirror |
| HY-WorldPlay | code+weights | own Community licence, EU/UK/KR excluded, 1M MAU | video only | UNVERIFIED (README only says 5B model "fits small-VRAM GPUs") | Tencent-Hunyuan/HY-WorldPlay |
| HY-World 2.0 | code+weights | own Community licence, EU/UK/KR excluded, 1M MAU | pano, 3DGS, mesh, point cloud | ✱ none stated (12-24 GB UNVERIFIED; HY-Pano-2 ~80B, WorldStereo-2 ~17B params) | Tencent-Hunyuan/HY-World-2.0 |
| Matrix-Game 1-4 (Skywork) | code+weights | MIT (repo root, v1/v2); Apache-2.0 (v3, v4) | video only (interactive stream) | v4: A100 80 GB; RTX 5080 ~9.6-12.8 GB, 5070 Ti ~9-11 GB; ✱ "18.5 GiB on 5090" UNVERIFIED | SkyworkAI/Matrix-Game |
| Matrix-3D (Skywork) | code+weights | MIT; uses FLUX.1-dev (credited in README) | pano/video, 3DGS `.ply` ✱ no mesh export found | whole pipeline min 16 GB; 720p video 19 GB low-VRAM; 5B model 12 GB | SkyworkAI/Matrix-3D |
| Marble (World Labs) | closed SaaS/API | proprietary; ToS text not read, UNVERIFIED | 3DGS `.spz`/`.ply`, pano, collider mesh; textured `.glb` | cloud | worldlabs.ai (docs.worldlabs.ai) |
| Genie 3 (DeepMind) | closed | proprietary | video only; downloadable videos; no 3D export found | cloud | deepmind.google (no repo) |
| Oasis 500M (Decart/Etched) | weights + code | MIT (HF model card; ✱ repo etched-ai/open-oasis now returns 404, fork cocktailpeanut/open-oasis is MIT) | video only | UNVERIFIED | huggingface.co/Etched/oasis-500m |
| WorldGen (ZiYang-xie) | code+weights | Apache-2.0; needs gated FLUX.1-dev | splat `.ply`; mesh saved as `.ply` ✱ (not glb/obj) | `low_vram=True` ~10 GB, else 24 GB | ZiYang-xie/WorldGen |
| FlashWorld (ICLR 2026) | code+weights | Apache-2.0 | 3DGS | ✱ 7 s on A100; 51 GB default, 24 GB or 9 GB with offload flags (not 40-80 GB) | imlixinyang/FlashWorld |
| LayerPano3D | code+weights | Apache-2.0; FLUX-based pano LoRA | layered pano, `gsplat_layer{id}.ply` | UNVERIFIED | 3DTopia/LayerPano3D |
| WonderWorld (CVPR 2025) | code | ✱ confirmed: no LICENSE file | 3D Gaussian scene | 48 GB (README) | KovenYu/WonderWorld |

## Licence traps (verified)
- All five Tencent licences open with: "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA ...". ✱ The MAU cap in every one is 1 million, not 100 million. The hackathon is in the EU (CF Hackathon), so these are not licensed for us.
- Apache/MIT repos (WorldGen, Matrix-3D, LayerPano3D) still pull FLUX.1-dev, which is non-commercial; fine for a hackathon demo, not for a product. FLUX licence text itself was not re-read, UNVERIFIED.
- Marble: ✱ Free plan can generate but not export; Standard exports splats, panoramas, collider mesh; Pro adds textured GLB and commercial rights (docs.worldlabs.ai). ✱ "Sunset on 8 Jan 2027" not found anywhere; World Labs released Atlas as successor model, Marble not announced as discontinued.
- WonderWorld: no licence = all rights reserved.

## Usable for DroneSynth?
- Polygon geometry: only HunyuanWorld-1.0 (mesh `.ply`/`.drc`, EU-blocked), HY-World 2.0 (EU-blocked), WorldGen (mesh `.ply`) and Marble Pro (GLB). A `.ply` triangle mesh converts to GLB/FBX in Blender (Blender's built-in importers cover glTF 2.0, OBJ, PLY per the Blender manual). UE 5.8 glTF/Interchange import UNVERIFIED for 5.8 (check in editor); FBX via Blender is the safe path.
- Gaussian splats (Matrix-3D, FlashWorld, WorldGen, LayerPano3D, Marble) are not static meshes. UE needs a plugin: JI20/unreal-splat (MIT, UE 5.5), mlslabs MLSLabsGaussianSplattingRenderer-UE (Apache-2.0), XV3DGS (Apache-2.0, UE 5.1-5.3 only, ✱ official XVERSE repo URL 404, mirror zenkibomb/XV3DGS-UEPlugin). Plugin support for UE 5.8 UNVERIFIED. Blender: KIRI 3dgs-render addon, ✱ licence is GPL-2.0 (not 3.0). Splats give no triangle depth/occlusion for our object-ID pass, so use them only as backdrop plus a hidden proxy mesh.
- Panoramas (WorldGen, Matrix-3D, HY-Pano) work as sky dome / HDRI backdrop in both tools; low effort and safe.
- Video-only models (Matrix-Game, Genie 3, Oasis, WorldPlay) give no geometry and no exact labels: not usable for ground truth.
- Licence fit (demo, EU team): Apache/MIT repos (WorldGen, FlashWorld, Matrix-3D, LayerPano3D) are fine for a non-commercial hackathon demo; FLUX.1-dev dependency forbids commercial use. Tencent models: avoid. Marble: paid Pro needed for GLB and commercial use.
- Colab: no official notebook found (only commented-out Colab badges in Tencent and FlashWorld READMEs). T4/L4: WorldGen low-VRAM (~10 GB), FlashWorld with offload (9-24 GB, slow), Matrix-3D 5B (12 GB). ✱ Voyager needs 60 GB+, so A100 80 GB, not 40 GB. Colab fit of others UNVERIFIED.

### Top picks
1. WorldGen (Apache-2.0 code, FLUX.1-dev gated): mesh `.ply` + splat + pano, ~10 GB.
2. Matrix-3D (MIT): panorama + 3DGS `.ply`, 12-19 GB; backdrop only.
3. Marble Pro (paid): textured GLB, commercial rights; cloud, no GPU needed.

## Sources
- GitHub LICENSE files and READMEs of all repos in the table (gh api repos/<owner>/<repo>/license), checked 2026-11-24
- https://huggingface.co/Etched/oasis-500m
- https://docs.worldlabs.ai/marble/export/gaussian-splat.md ; https://worldlabs.ai/blog/atlas
- https://blog.google/innovation-and-ai/models-and-research/google-deepmind/project-genie/
- https://github.com/zenkibomb/XV3DGS-UEPlugin ; https://github.com/JI20/unreal-splat ; https://github.com/mlslabs/MLSLabsGaussianSplattingRenderer-UE ; https://github.com/Kiri-Innovation/3dgs-render-blender-addon
- https://docs.blender.org/manual/en/latest/files/import_export.html
