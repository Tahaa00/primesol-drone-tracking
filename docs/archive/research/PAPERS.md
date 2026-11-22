# Research papers: what each one is and how it can help us

Reading list for the Fara drone-tracking challenge. Part A = ideas we plan to use. Part B = useful background we are not (yet) using.
Links are to the original pages (arXiv, CVF, publisher). Collected findings are in `docs/archive/research/RESEARCH_REPORT.md`.
Status: "checked" = we opened the page and confirmed the claim; "exists" = we only confirmed the paper exists.

## Part A: used in our approach

### Re-entry / "where could the lost drone be"
| Paper | What it does | How it helps us |
|---|---|---|
| Moore et al. 2021, [Frontiers Robotics & AI](https://www.frontiersin.org/articles/10.3389/frobt.2021.744185/full) (checked) | Particle beliefs for cars seen from a UAV camera; areas the camera looked at without a detection lower the belief there ("negative information"); handles leaving and re-entering the view | Core idea of our lost-drone map: erase the parts of the sky the camera saw empty |
| Koch 2005, [negative sensor evidence](https://doi.org/10.1016/j.inffus.2005.09.002) (exists) | Original radar paper on using "no detection" as evidence | Citation for the jury: the idea is radar theory, we port it |
| PMBM, [arXiv 1703.04264](https://arxiv.org/abs/1703.04264) (exists) | Radar multi-target filter that models undetected targets, births and missed detections | Formal version of what we approximate; good answer to "isn't this just radar?" |
| LeGrand & Ferrari, [arXiv 2004.00795](https://arxiv.org/abs/2004.00795) (exists) | Bounded field of view + negative information in random-finite-set tracking | Shows how limited camera view is handled in theory |
| Quo Vadis, [arXiv 2210.07681](https://arxiv.org/abs/2210.07681) (exists) | Predicts several possible futures of a person to bridge long occlusions | Supports "spread the prediction over time" instead of a single guess |

### Matching returning drones
| Paper | What it does | How it helps us |
|---|---|---|
| u-track (Jaqaman) / [TrackMate LAP trackers](https://imagej.net/plugins/trackmate/trackers/lap-trackers) (exists) | Cell tracking: links track ends to track starts in one joint assignment, with "new" and "ended" options | Our re-entry step: match all lost drones and all new tracks at once, "new drone" allowed |
| idtracker.ai, [arXiv 1803.04351](https://arxiv.org/abs/1803.04351) (exists) | Tracks identical-looking animals | Exclusion rule: a drone visible now can't be the one coming back |
| Liao et al., open-set re-ID, [arXiv 1408.0872](https://arxiv.org/abs/1408.0872) (exists) | Re-ID that may answer "unknown" instead of forcing a match | Our "not sure yet, wait a few frames" state |
| Mosquito swarms, [J R Soc Interface 2012](https://doi.org/10.1098/rsif.2012.0150) (exists) | Tracks many identical insects with motion models | Pitch story: identical flying targets were tracked by motion before |

### Detection probability and weak detections
| Paper | What it does | How it helps us |
|---|---|---|
| Cell tracking with varying detection profile, [IEEE TMI 2015](https://doi.org/10.1109/tmi.2015.2390647) (exists) | Detection probability depends on where the object is | Our rule: "not seen" counts a lot in open sky, little in front of trees |
| Expected P_D for occlusion-aware MOT, [arXiv 2511.20239](https://arxiv.org/abs/2511.20239) (exists) | Lowers detection probability where targets are likely hidden | Same idea in modern MOT |
| Stetzler 2025, [shift-and-stack, AJ](https://doi.org/10.3847/1538-3881/ae0e1a) (exists) | Finds faint asteroids by summing weak signals along predicted paths | Simplified into: accept weak detections where we expect a lost drone |
| ByteTrack, [arXiv 2110.06864](https://arxiv.org/abs/2110.06864) (exists) | Second matching pass with low-score detections | Our two-stage matching for active tracks |

### Confidence column
| Paper | What it does | How it helps us |
|---|---|---|
| Blackman track score / [MATLAB trackScoreLogic](https://www.mathworks.com/help/fusion/ref/trackscorelogic.html) (exists) | Radar running score: up on hits, down on misses | Basis of our per-box confidence |
| Bar-Shalom 2007, [dimensionless track score, TAES](https://doi.org/10.1109/taes.2007.357141) (exists) | Closed-form track score | Same, citable |

### Detector and hardware
| Paper | What it does | How it helps us |
|---|---|---|
| Becker et al. 2026, [arXiv 2611.12657](https://arxiv.org/abs/2611.12657) (checked) | VisDrone: YOLOv10s AP 640 = 22.9, 1280 = 33.7, SAHI tiling = 31.5 | A bigger full image beats tiling: we test 1024 vs 1280 input, no tiles |
| [Hailo Model Zoo, Hailo-8 detection table](https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8/HAILO8_object_detection.rst) (checked) | Chip FPS per model (desktop host, 640x640) | YOLOv8s ~491 FPS vs YOLO11s ~111 at batch 1: why we use YOLOv8 |
| [Ultralytics Hailo export](https://docs.ultralytics.com/integrations/hailo) (checked) | `format=hailo` export, x86 Linux only | Our compile path |
| UAV-ReID, [arXiv 2104.06219](https://arxiv.org/abs/2104.06219) (checked) | Recognising individual drones by looks: mAP 81.9% close in time, 46.5% across scales | Looks help only a bit: we use a simple brightness/colour check, no trained re-ID model |
| Re-entry metrics: AR²-4FV, [arXiv 2603.07758](https://arxiv.org/abs/2603.07758) (exists) | Recapture rate and latency | How we grade re-entry (plus accuracy by gap length) |

### Our optional CNN checker
| Paper | What it does | How it helps us |
|---|---|---|
| Rozantsev et al., [arXiv 1411.7715](https://arxiv.org/abs/1411.7715) (exists) | Motion-compensated image patches + CNN to detect flying objects | Closest prior work to the 3-frame checker; use motion-compensated crops |
| DroBoost, [arXiv 2407.00830](https://arxiv.org/abs/2407.00830) (exists) | Second-stage checker on drone detections | Same role as our checker |

## Part B: useful background, not in the plan right now

### The gap (good for pitch slides)
| Paper | Why read it |
|---|---|
| PPTracker, [CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/Anti-UAV/papers/Qin_PPTracker_Tracking_UAV_Swarms_with_Prior_Prompt_CVPRW_2025_paper.pdf) (checked) | Anti-UAV swarm tracker; admits IDs are lost after long out-of-view gaps |
| Strong Baseline anti-UAV, [arXiv 2503.17237](https://arxiv.org/abs/2503.17237) (checked) | YOLO + BoT-SORT gives new IDs after brief occlusion and swaps IDs when drones overlap |
| 2025 Anti-UAV winner, [arXiv 2505.04917](https://arxiv.org/abs/2505.04917) (checked) | Assumes the target reappears "near its previous location": breaks on long exits |
| SAMURAI for drones (DLR), [arXiv 2601.04798](https://arxiv.org/abs/2601.04798) (checked) | Unstable boxes when the drone leaves and re-enters |
| Context-Aware Identity Prediction, [Remote Sensing 2026](https://www.mdpi.com/2072-4292/18/13/2084) (exists) | Reactivates dormant drone IDs, but only up to 120 frames and 17.8 FPS on an RTX 4090 |
| ARC-SORT, [arXiv 2610.22306](https://arxiv.org/abs/2610.22306) (exists) | Says motion carries no information after long exits and falls back to looks, which fails for identical drones |
| EECTracker, [arXiv 2609.15171](https://arxiv.org/abs/2609.15171) (exists) | Swarm-motion tracker, ~21 FPS on Jetson Orin NX |

### Trackers and camera-motion compensation
| Paper | Why read it |
|---|---|
| BoT-SORT, [arXiv 2206.14651](https://arxiv.org/abs/2206.14651) | Our baseline; includes camera-motion compensation (configure it fairly) |
| OC-SORT, [CVPR 2023](https://doi.org/10.1109/cvpr52729.2023.00934) | Re-fits motion after a gap so the Kalman filter doesn't jump |
| Deep OC-SORT, [arXiv 2302.11813](https://arxiv.org/abs/2302.11813) | Adaptive weighting of appearance by how distinct candidates are |
| BoostTrack++, [arXiv 2408.13003](https://arxiv.org/abs/2408.13003) | Boosts weak detections near existing tracks |
| Deep-EIoU, [arXiv 2306.13074](https://arxiv.org/abs/2306.13074) / C-BIoU, [arXiv 2211.14317](https://arxiv.org/abs/2211.14317) | Expanded boxes for fast, erratic motion (sports) |
| UCMCTrack, [arXiv 2312.08952](https://arxiv.org/abs/2312.08952) | Tracking in camera-motion-compensated coordinates |
| HomView-MOT, [arXiv 2403.10830](https://arxiv.org/abs/2403.10830) | Homography-based view alignment for MOT |
| FieldMOT, [CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Chen_FieldMOT_A_Field-Registered_Multi-Object_Tracking_for_Sports_Videos_CVPRW_2025_paper.pdf) | Register to world coordinates first, then track |
| Memory Maps on UAVs, [IROS 2023](https://doi.org/10.1109/iros55552.2023.10342453) / Sea You Later, [WACVW 2024](https://doi.org/10.1109/wacvw60836.2024.00093) | World-coordinate memory for re-ID, but they need GPS |
| Grid-birth PMBM, [arXiv 2103.10775](https://arxiv.org/abs/2103.10775) | Grid-based births in a limited field of view; close to our belief grid |

### Small-object detection
| Paper | Why read it |
|---|---|
| SAHI, [arXiv 2202.06934](https://arxiv.org/abs/2202.06934) | Sliced inference (+5-7 AP); our fallback if full-frame fails |
| SL-YOLO, [arXiv 2411.11477](https://arxiv.org/abs/2411.11477) | YOLOv8s + P2 small-object head: 43.0 to 46.2 mAP50 on VisDrone |
| SOD-YOLO, [arXiv 2507.12727](https://arxiv.org/abs/2507.12727) | P2 head alone +4.0 mAP50 on YOLOv8m |
| Copy-paste augmentation, [arXiv 1712.00863](https://arxiv.org/abs/1712.00863) | Paste drones onto backgrounds to get multi-drone training images |
| Drone vs bird sequence models, [arXiv 2207.10409](https://arxiv.org/abs/2207.10409) | Using motion over time to reject birds |

### Datasets for extra testing
| Dataset | Why |
|---|---|
| DUT Anti-UAV (Apache-2.0) | Extra drone detection/tracking clips for a generalisation check |
| UAVSwarm, [Remote Sensing 2022](https://doi.org/10.3390/rs14112601) | 3-23 drones per clip: stress test for many identical drones |
| DanceTrack, [CVPR 2022](https://doi.org/10.1109/cvpr52688.2022.02032) | Identical-looking targets, hard association |
| WildlifeReID-10k, [CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/FGVC/papers/Adam_WildlifeReID-10k_Wildlife_re-identification_dataset_with_10k_individual_animals_CVPRW_2025_paper.pdf) | Open-set re-ID evaluation protocol |

## Claims we found to be wrong (don't put on slides)
- "YOLOv8-P2 +2.94 mAP with 3M params": no source exists.
- "RE-YOLO 85% anti-UAV": misattributed; the real paper is about objects in UAV imagery.
- Per-tracker FPS numbers on Pi 5 from AI reports: no source. Only our own Pi measurements count.
- Gimballed-camera PMBM (2026): exists, full claims unverified.
