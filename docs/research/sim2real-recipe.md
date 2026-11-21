# Making synthetic drone video help a real detector (2026-11-21)

**The problem.** Our 1:1 copy-paste synthetic frames did not help on the hard held-out clip. F1 went from 0.749 to 0.742: recall rose from 0.65 to 0.74, but precision fell from 0.90 to 0.75. This note collects what published work says about why that happens and how to fix it. It ends with a concrete recipe for our generator.

**Sources.** Everything below was read on the primary source (arXiv abstract/HTML/PDF, GitHub API for licences). A Gemini (agy) draft was checked claim by claim. ✱ marks a place where Gemini was wrong and has been corrected. UNVERIFIED marks a claim we could not check. Simulator, asset and camera-realism notes are in `synthetic-sims-and-games.md` and are not repeated here.

## 1. Papers

"pp" = percentage points. mAP50 = mean average precision at IoU 0.5.

| Paper | Method | Synthetic : real | Schedule | Measured effect (exact) | Code / licence |
|---|---|---|---|---|---|
| Akyon et al. 2021, Drone-vs-Bird winner (AVSS), arXiv 2111.12389 | 3D drone renders pasted on 2D backgrounds; blur, film grain and size distribution tuned | **500 synthetic : 10,000 real (5 %)**, picked from a 10k synthetic set | Mixed, YOLOv5m6 from COCO | Drone-vs-Bird val mAP50: real only 74.6 → real + 5 % synthetic **78.1 (+3.5)**. Synthetic only: 55.6. Kalman tracker plus "track boosting" on top: 76.1 → **79.4**. ✱ Gemini gave 83.2 → 84.5; those numbers are not in the paper | SAHI (MIT); no training code |
| Laroca et al. 2025, Drone-vs-Bird winner (IJCNN), arXiv 2504.19347 | Copy-paste of drone **and bird** crops with blur, noise and brightness jitter; colour-difference (ΔE) check before pasting; birds kept as a second class and dropped at inference | not stated | Mixed, YOLO11m | Tiling (full image + 4 overlapping crops): mAP50 0.552 → **0.739**. No copy-paste ablation | none |
| Sim2Air, Barišić et al. RA-L 2022, arXiv 2110.05145 | Blender; realistic shape, pose and light, but **random unrealistic textures** | synthetic only, then fine-tune | Synthetic → 20 epochs on real at a lower learning rate | YOLOv4-tiny, real test set T1: realistic texture 30.11 % → random textures **47.16 %** (+17 pp); T2 +3.71 pp. After real fine-tuning: T2 76.44 % vs 65.73 % real-only (+10.7 pp) | github.com/larics/synthetic-UAV, **no LICENSE file** ✱ (Gemini: CC BY-NC-SA) |
| Wisniewski et al. 2024, arXiv 2411.09077 | Blender Cycles, structured domain randomisation (camera, focal length 15–300 mm, HDRI sky) | 5,000 synthetic; no gain from 5k to 15k | Synthetic only, Faster R-CNN | AP50: MAV-Vid **97.0** (real-trained 97.8), Drone-vs-Bird 49.8, Anti-UAV 67.8. Adding noise: DvB 48.4 → 49.7, Anti-UAV 63.0 → 66.7. JPEG: no significant effect. **Adding birds as unlabelled distractors: DvB 49.7 → 40.3** | Code repo has no LICENSE ✱; dataset on Hugging Face CC-BY-4.0 |
| SynDroneVision, Lenhard et al. WACV 2025, arXiv 2411.05633 | UE5 + Colosseum, surveillance view, ~7 % background-only frames | 131k synthetic + 5.2k DUT real (~4 % real, our calculation) | Mixed vs synthetic-only vs real-only. ✱ Pretrain → fine-tune is **not** tested (Gemini said it was) | YOLOv9e on DUT Anti-UAV, mAP50: real 0.915 → hybrid **0.955**; mAP50-95 0.643 → **0.723 (+8.0)**. ✱ Gemini wrote +26.3 by mixing in the synthetic-only value. Synthetic-only models have the highest false-discovery rate (0.055–0.103) | Data: Zenodo 13360116, CC BY 4.0. ✱ Gemini's record 13350274 is an unrelated fish-gene paper |
| SDV-W (weather), arXiv 2608.16191 | SynDroneVision with seasons, rain, snow, fog | 140k synthetic + 7.8k real (~5 %), plus 48k weather images | Mixed | Long-range LRDDv1 mAP50 +10.4 to +14.1 pp across 7 YOLOs. On DUT, missed detections fall ~4.4 pp, **but the false-discovery rate rises for 6 of 7 models** (up to +4.3 pp). Tiling: extra-small mAP50 0.133 → 0.312, false-discovery rate 0.235 → 0.426 | dataset "on acceptance" |
| Liiv et al. 2026 (SPIE), arXiv 2608.17799 | Thermal; FLUX/web backgrounds, Blender drones, post-processed sensor noise | 20k synthetic (+19,875 RGB bird images) : 100 real | **Synthetic pretrain → fine-tune on 100 real** | Synthetic-only "limited generalization"; small real fine-tune fixes most of it. Birds as hard negatives helped RF-DETR, mixed for YOLO. Introduces KDD (KID on DINOv2 features) as a diagnostic, without a formal correlation test ✱ (Gemini: "significantly outperforms … prove") | none |
| UAVGen, arXiv 2604.02966 | Layout-conditioned diffusion on dense small-object crops, then pasted back | 738 synthetic : 6,471 real (VisDrone) | Mixed | VisDrone mAP 24.5 → **25.9**, APsmall 15.4 → 16.7. **Plain copy-paste: 23.6, below the 24.5 real-only baseline.** FID 34.3 (best), but GLIGEN with the worst FID still beat copy-paste | github.com/Sirius-Li/UAVGen, no LICENSE. Venue "CVPR 2026" UNVERIFIED |
| Kisantal et al. 2019, arXiv 1902.07296 | Oversample images with small objects, paste small objects many times | not stated ✱ (Gemini's "1:1 to 3:1" is not in the paper) | Mixed | COCO small objects: +7.1 % relative (detection), +9.7 % relative (segmentation) | no official code |
| Ghiasi et al. 2021 (Simple Copy-Paste), arXiv 2012.07177 | Random real-on-real pasting with large scale jitter (0.1–2.0) | on the fly | Mixed | COCO 57.3 box AP (+1.5 over prior best); LVIS rare +3.6 mask AP over the 2020 winner. **No blending scores the same as Gaussian blending** (Table 10). ✱ Gemini said sharp pasting "prevents shortcut learning" and quoted +2.9 AP; neither is in the paper | Apache-2.0 (TF TPU repo, UNVERIFIED) |
| Dwibedi et al. 2017 (Cut, Paste and Learn), arXiv 1708.01642 | Copy-paste; trains the detector to ignore paste artefacts | — | Mixed | Synthetic + real: >21 % relative gain; synthetic + 10 % real beats all-real in a cross-domain test | — |
| MOTSynth, Fabbri et al. ICCV 2021, arXiv 2108.09518 | GTA V, 768 clips, 1.38M frames | synthetic only, or synthetic → real | Both | MOT17: Tracktor trained only on synthetic beats real-trained by **+3.4 MOTA, +4.6 IDF1**. CenterTrack synthetic-only had **6,035 ID switches vs 2,583** real; after real fine-tune 65.1 MOTA, 4,377 ID switches. Re-ID trained on synthetic matches Market1501 in the tracker (50.3 MOTA both) | baselines MIT; dataset terms UNVERIFIED |
| UAV-reID, arXiv 2104.06219 | Real drone re-ID benchmark | — | — | Best mAP 81.9 % when views are close in time, **46.5 % big-to-small** (scale change) | — |
| SDQM, arXiv 2510.06596 | Training-free quality score for synthetic detection data | — | — | r = 0.87 with YOLO11 mAP50 (v1 HTML); older metrics weak | github.com/ayushzenith/SDQM (licence UNVERIFIED) |

Not readable (MDPI blocks automated access, so UNVERIFIED): Dieter et al. 2023 (Electronics 12:2197, UE + AirSim, measures the sim-to-real gap), SynthAirDrone 2026 (Drones 10:306; search snippet says pure synthetic mAP50 0.46 vs 0.84 with 50 % real on USC-Drone). The 2023 IEEE CAI diffusion paper on UAVs gives no numbers in its abstract. ✱ Gemini's "+17 / +20 pp" for it are Sim2Air's numbers.

## 2. Rules

1. **Keep synthetic data a small minority, or pretrain on it and finish on real.** The challenge winner used 5 % synthetic (Akyon: +3.5 mAP50). SynDroneVision and SDV-W used about 95 % synthetic, but on top of thousands of real images, and still saw more false alarms. Sim2Air and Liiv pretrain on synthetic and fine-tune on real. Our 1:1 mix with ~850 real frames is outside every working setup in the table.
2. **A recall rise with a precision drop is the normal failure, not our bug alone.** SDV-W: missed detections −4.4 pp and false discoveries up for 6 of 7 models. Synthetic-only models have the highest false-discovery rate (SynDroneVision). Plain copy-paste fell below the real-only baseline on VisDrone (UAVGen: 23.6 vs 24.5).
3. **Match blur first, then size, then noise.** Akyon's ablation ranks the amount of blur as the most important property, followed by the drone-size distribution and film-grain noise. Wisniewski: noise +1.3 to +3.7 AP50, JPEG no effect. Gemini's "blur shortcut" explanation is a plausible hypothesis but UNVERIFIED.
4. **For tiny drones, shape counts, texture does not.** Random textures gave +17 pp on the harder real set (Sim2Air). Under 30 px only the silhouette, contrast against the sky and motion blur survive.
5. **Match the real size range; don't overshoot to "tiny".** Too-far cameras (320 m) hurt (Wisniewski). Sim2Air's set with more small objects did worse. Akyon used a size distribution fitted to the target data.
6. **Edge blending is optional; the colour and lighting match is not.** Ghiasi found no gain from Gaussian blending. Laroca checks the colour difference (ΔE) before pasting. Dwibedi trains through paste artefacts.
7. **Add negatives carefully and test them.** Background-only frames (~7 % in SynDroneVision) are cheap and safe. Birds are mixed: as a trained second class they worked for the 2025 winner (Laroca), and real bird images helped RF-DETR (Liiv). As unlabelled synthetic distractors they cut DvB AP50 from 49.7 to 40.3 (Wisniewski). Use real bird crops, label them `bird`, and drop that class at inference.
8. **Let the tracker remove one-frame false alarms.** A Kalman tracker added up to +1 AP and track boosting another +1.5 (Akyon). Random false positives do not build up enough hits to start a track.
9. **For tracking, synthetic clips mainly help motion and association; appearance re-ID across scale is weak.** MOTSynth: synthetic-only Tracktor +4.6 IDF1, but CenterTrack synthetic-only more than doubled ID switches until it was fine-tuned on real. Drone re-ID falls to 46.5 % mAP when the size changes (UAV-reID). So re-entry for small drones should lean on motion, position and time gaps, not on embeddings learned from synthetic crops.
10. **Measure the gap on drone crops, not whole frames.** FID tracked detection gains only loosely (UAVGen). Feature-space scores built for detection do better: SDQM r = 0.87; Liiv uses KDD (KID on DINOv2). A real-vs-fake crop classifier is a standard two-sample test (Lopez-Paz & Oquab, arXiv 1610.06545).

## 3. Our recipe

### Generator settings (`synth/presets/fara_like.yaml`)
| Knob | Now | Change to | Rule |
|---|---|---|---|
| `size_px` | 30–180 | The **measured** width histogram of drones in the real train clips (expect many under 30 px); sample from it | 5 |
| `motion_blur` + crop sharpness | 0.1–0.5; blur already matched to the photo's sharpness (`generate.py`) | Also check pasted crops against **real drones of the same size** (Laplacian variance within ±15 %); never upscale a crop | 3 |
| noise | Poisson-Gaussian exists in `camera_fx.py` | Make sure it runs on every training frame, on the **whole frame after compositing**, before `jpeg_quality` | 3 |
| `birds` | 0 | Real bird crops on 10–20 % of frames, labelled class `bird` (dropped at inference). Run one ablation without them | 7 |
| background-only frames | none | 5–10 % of synthetic frames with no drone (real backgrounds with drones painted out) | 7 |
| texture/tone | `tone` dark/light | Add random tint/texture on 3D-rendered drones (`synth3d/`) | 4 |
| `occlusion` | 0.5 | Keep, with the new depth matte; label only the visible part | (existing notes) |

### Ratio and schedule (YOLO nano, ~850 real frames)
Run three arms against the same held-out clip:
- **A. Low mix:** real + **5 % synthetic** (≈ 45 images), then 10 % (`make_trainsets.py --ratio 0.05` / `0.1`).
- **B. Pretrain → fine-tune:** train on synthetic (+ real background-only frames) first, then fine-tune on real only for ~20 epochs at a lower learning rate (Sim2Air schedule).
- **C. Baseline:** real only, same epochs and seed.

Keep the arm that wins on F1 **and** does not lose precision. Use 2–3 seeds; a 0.007 F1 change like our last result is likely noise.

### What to measure
- Held-out clip: precision, recall, F1, **false alarms per minute**, split by drone width (<15, 15–30, >30 px).
- Tracking: IDF1, ID switches, re-entry with the same ID, with and without track confirmation (≥3 hits).
- Before training (cheap gate): (a) real-vs-synthetic **crop classifier** AUROC on 64×64 drone crops, aiming for under ~0.65; (b) KID on DINOv2 features of drone crops; (c) the gap between the baseline detector's mean confidence on synthetic and on real drones of the same size. The AUROC target and the confidence-gap test are our own heuristics, not from a paper.
- Log every run in `docs/RESULTS.md` with the hardware named.

### Honest limits
Most numbers above come from other datasets (Drone-vs-Bird, DUT, VisDrone) and bigger detectors than YOLO nano. None show that one of these predictors works on our data. That has to be measured.
