# Research report: drone tracking, re-identification and edge detection

Collected findings from our literature research (Nov 2026). The annotated reading list with one line per paper is in `PAPERS.md`.
Status labels: **checked** = we read the source and confirmed the claim; **exists** = we only confirmed the paper exists; **unverified** = could not confirm.

## 1. The gap the papers admit themselves
- **IDs are lost after long absence or out-of-view movement.** PPTracker (CVPRW 2025, anti-UAV swarms): "persistent challenges remain in maintaining identity consistency for targets experiencing prolonged occlusion or out-of-view movement." [paper](https://openaccess.thecvf.com/content/CVPR2025W/Anti-UAV/papers/Qin_PPTracker_Tracking_UAV_Swarms_with_Prior_Prompt_CVPRW_2025_paper.pdf) (checked)
- **YOLO + BoT-SORT gives new IDs after brief occlusion and swaps IDs when drones overlap** (Sec. 4.5). [arXiv 2503.17237](https://arxiv.org/abs/2503.17237) (checked)
- **The 2025 Anti-UAV winner assumes "the target is likely to appear near its previous location"**, which breaks on an 8 s exit. [arXiv 2505.04917](https://arxiv.org/abs/2505.04917) (checked)
- **SAMURAI for drones (DLR 2026): unstable or oversized boxes when the drone leaves and re-enters.** [arXiv 2601.04798](https://arxiv.org/abs/2601.04798) (checked)
- **Swarm-motion trackers lose their benefit when track history is sparse** and run ~21 FPS on Jetson Orin NX. [EECTracker, arXiv 2609.15171](https://arxiv.org/abs/2609.15171) (exists)
- **ARC-SORT 2026:** "For players who leave the frame for seconds, motion extrapolation carries no information, so our offline re-identification drops the usual motion gate and links tracklets by appearance alone." That fails for identical drones. [arXiv 2610.22306](https://arxiv.org/abs/2610.22306) (exists)
- **Context-Aware Identity Prediction (anti-UAV, 2026):** recovers dormant tracks, but stops at 120 frames and runs 17.8 FPS on an RTX 4090. [Remote Sensing 18(13):2084](https://www.mdpi.com/2072-4292/18/13/2084) (exists)
- **Wearable-camera MOT (ICASSP 2021):** existing MOT methods "can not handle well frequent disappearing/reappearing targets in the field of view". [doi](https://doi.org/10.1109/icassp39728.2021.9414747) (exists)
- **EgoTracks (2023):** previous datasets under-emphasise re-detection, so report results per re-entry event, not only overall IDF1.

## 2. Were our ideas done before?
| Idea | Verdict | Prior art |
|---|---|---|
| World map from chained camera motion | Building blocks published; infrastructure, not the headline | [HomView-MOT](https://arxiv.org/abs/2403.10830), [SoccerNet GSR minimap](https://arxiv.org/abs/2404.11335), [UCMCTrack](https://arxiv.org/abs/2312.08952), [FieldMOT](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Chen_FieldMOT_A_Field-Registered_Multi-Object_Tracking_for_Sports_Videos_CVPRW_2025_paper.pdf) (register to field coords, then track) |
| World memory from a moving UAV | Exists, but needs GPS or gimbal telemetry | [Memory Maps, IROS 2023](https://doi.org/10.1109/iros55552.2023.10342453), [Sea You Later, WACVW 2024](https://doi.org/10.1109/wacvw60836.2024.00093) |
| Possibility cloud with negative information | **Principle is established radar/robotics theory.** New only in our setting: sky, handheld phone, no GPS/IMU, identical drones, on a Pi | [Koch 2005](https://doi.org/10.1016/j.inffus.2005.09.002), [ACC 2017](https://doi.org/10.23919/ACC.2017.7963180), [FISST bounded FOV 2020](https://doi.org/10.23919/fusion45008.2020.9190174), [Moore 2021](https://www.frontiersin.org/articles/10.3389/frobt.2021.744185/full), [PMBM](https://arxiv.org/abs/1703.04264), [Quo Vadis](https://arxiv.org/abs/2210.07681) |
| CNN checker on low-threshold YOLO | Published | [Rozantsev](https://arxiv.org/abs/1411.7715), [DroBoost](https://arxiv.org/abs/2407.00830), [drone-vs-bird sequences](https://arxiv.org/abs/2207.10409), [Seidaliyeva 2020](https://www.mdpi.com/1424-8220/20/14/3856) |
| Copy-paste synthetic data | Published for images; trajectory-consistent re-entry test videos: no precedent found | [Chen 2017](https://arxiv.org/abs/1712.00863), [Track Boosting](https://arxiv.org/abs/2111.12389) |

**Pitch framing:** "We took mature radar and cell-biology tracking theory and made it run on a phone-video counter-drone problem at the edge." Never claim to have invented the mechanism; radar-literate judges will catch it.

## 3. Borrowable techniques, ranked (gap → borrowed solution → Pi/Hailo fit)
1. **Re-entry ID loss → negative-information belief in sky coordinates.** Areas the camera looked at without a detection lose probability: "we know where the drone isn't". CPU only, cheap.
2. **Background-aware detection probability P_D(x)** (cell tracking with a varying detection profile, [TMI 2015](https://doi.org/10.1109/tmi.2015.2390647); [expected P_D, arXiv 2511.20239](https://arxiv.org/abs/2511.20239)). Against open sky "not seen" is strong evidence; against trees it is weak. One rule covers camouflage and re-entry. No drone precedent found.
3. **Premature new IDs → cell-biology gap-closing assignment** (u-track / [TrackMate LAP](https://imagej.net/plugins/trackmate/trackers/lap-trackers)). One assignment over track ends and starts, with explicit birth/death options. Few-by-few Hungarian, under 1 ms. Not found on drones.
4. **Same-frame exclusion** ([idtracker.ai](https://arxiv.org/abs/1803.04351), [exclusion CVPR 2013](https://doi.org/10.1109/cvpr.2013.472)). Two drones seen together can never share an ID. Free; established, so use it but don't pitch it as new.
5. **Calibrated confidence → radar track score** (Blackman SPRT, [trackScoreLogic](https://www.mathworks.com/help/fusion/ref/trackscorelogic.html), [dimensionless MHT score, Bar-Shalom 2007](https://doi.org/10.1109/taes.2007.357141), [BASE](https://arxiv.org/abs/2309.12035)). Drops while a drone is only predicted.
6. **Camouflaged drones → shift-and-stack on detection lists** ([Stetzler 2025](https://doi.org/10.3847/1538-3881/ae0e1a), [synthetic tracking](https://arxiv.org/abs/1309.3248)). Stack weak sub-threshold boxes along predicted paths; needs only a low NMS threshold, not raw Hailo score maps.
7. **Gap jumps → OC-SORT re-update** ([CVPR 2023](https://doi.org/10.1109/cvpr52729.2023.00934)): re-fit motion over the gap when a track is re-found.
8. **Fast turns → expansion IoU** ([Deep-EIoU](https://arxiv.org/abs/2306.13074), [C-BIoU](https://arxiv.org/abs/2211.14317)): cheap consistency gain, not a novelty point.
9. **Open-set "unknown" for returning drones** ([Liao et al.](https://arxiv.org/abs/1408.0872)): if no candidate is clearly ahead, stay "ambiguous" until more frames decide.
10. **Pitch story from biology:** [mosquito swarms, MHT + particle filter on identical flying specks](https://doi.org/10.1098/rsif.2012.0150).

## 4. Detector size and appearance findings
- **Full-frame resolution beats tiling** (Becker et al., Fraunhofer IOSB, [arXiv 2611.12657](https://arxiv.org/abs/2611.12657), checked): YOLOv10s on VisDrone AP@[.5:.95]: 640 = 22.86, 1280 = 33.66, 2048 = 38.47, SAHI = 31.52. Test larger full-frame inputs on the Hailo before any tiling.
- **Similar-looking aircraft degrade generic MOT** (AGVS-T24, [T-ITS 2026](https://doi.org/10.1109/TITS.2026.3658559)): up to 40% drop, but appearance similarity is one cause among several.
- **Drone appearance re-ID** ([UAV-ReID](https://arxiv.org/abs/2104.06219), checked): 61 drones, mAP 81.9% when close in time, 46.5% matching large to small views. Some signal, not tested on identical tiny drones; backgrounds may leak identity. Use appearance only as a measured extra.
- **Deep OC-SORT** ([arXiv 2302.11813](https://arxiv.org/abs/2302.11813)): detector confidence controls the embedding memory update; association weight comes from the best-vs-second-best similarity margin.
- **SAMURAI++** ([CVPR Findings 2026](https://openaccess.thecvf.com/content/CVPR2026F/html/Yang_Extending_Segment_Anything_Model_2_to_Multi-Object_Tracking_by_Optimizing_CVPRF_2026_paper.html)): short- vs long-term memory idea is useful; SAM2-based, too heavy for a Pi.
- **MOTIP, MeMOTR:** real, but 12.7-22.8 FPS on an RTX A5000; not edge-viable.
- **WildlifeReID-10k** ([CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/FGVC/papers/Adam_WildlifeReID-10k_Wildlife_re-identification_dataset_with_10k_individual_animals_CVPRW_2025_paper.pdf)): open-set and time-aware evaluation splits worth copying. No evidence it transfers to drones.
- **Camera registration is uncertain:** phone translation and tree parallax break the flat-plane assumption; carry registration error into prediction spread.

## 5. Evaluation recommendations
- Re-entry ID accuracy per event, bucketed by gap length (0-1, 1-2, 2-4, 4-8 s).
- False re-ID rate (wrong old-ID links / all old-ID links) and unknown false-accept rate (Liao).
- Recapture latency ([AR²-4FV, CVPR 2026](https://arxiv.org/abs/2603.07758)).
- HOTA/AssA and IDF1 via TrackEval.
- Extra offline stress tests for identical targets: [DanceTrack](https://doi.org/10.1109/cvpr52688.2022.02032), [UAVSwarm (3-23 drones)](https://doi.org/10.3390/rs14112601).
- Split data by recording, never by frame.

## 6. Not verified / treat with care
- All millisecond timings from model-generated reports.
- "+73% bird rejection" for arXiv 2207.10409; AFLink "24K params"; CMRTrack (2607.23209) quotes.
- Gimballed-camera PMBM (2026) and A2MGA-Track (2026): existence supported, full claims unverified.
- Moore 2021 sections 3-7 were read through a summary.
