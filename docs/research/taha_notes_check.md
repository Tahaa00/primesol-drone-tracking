# Check of Taha's research notes (Sat 21 Nov 2026, ~2am)

Codex checked each claim against sources. Its full report is kept outside the repo (not committed). I re-checked the tiling paper's numbers myself on arXiv.

## Verdict per claim
| Claim in notes | Result |
|---|---|
| FieldMOT (register into world/field coords, then track) | Confirmed ([CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Chen_FieldMOT_A_Field-Registered_Multi-Object_Tracking_for_Sports_Videos_CVPRW_2025_paper.pdf), [code](https://github.com/maomao726/FieldTrack)). Supports our "register first" sky map. It covers a flat field, not the sky. |
| AGVS-T24: generic MOT degrades on similar aircraft | Exists ([T-ITS 2026](https://doi.org/10.1109/TITS.2026.3658559)), up to 40% drop. Overstated: similar appearance is one cause among scale, viewpoint, IR and others. |
| SAMURAI++ short- vs long-term memory | Confirmed ([CVPR Findings 2026](https://openaccess.thecvf.com/content/CVPR2026F/html/Yang_Extending_Segment_Anything_Model_2_to_Multi-Object_Tracking_by_Optimizing_CVPRF_2026_paper.html)). SAM2-based, so it can't run on the Pi. Borrow the idea only. |
| Nov 2026 study: tiling gain is mostly resolution | **Confirmed, and I checked it myself.** Becker et al., Fraunhofer IOSB, [arXiv 2611.12657](https://arxiv.org/abs/2611.12657). YOLOv10s on VisDrone, AP@[.5:.95]: 640 = 22.86, 1280 = 33.66, 2048 = 38.47, SAHI = 31.52. A 1280 full frame beats SAHI. |
| MOTIP, MeMOTR | Real. Not edge-viable: MOTIP runs 12.7-22.8 FPS on an RTX A5000. |
| MegaDescriptor / WildlifeReID-10k open-set | WildlifeReID-10k has open-set and time-aware splits ([CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/FGVC/papers/Adam_WildlifeReID-10k_Wildlife_re-identification_dataset_with_10k_individual_animals_CVPRW_2025_paper.pdf)). MegaDescriptor's own results are closed-set. No evidence either works on drones. |
| Drone appearance ReID | [UAV-ReID](https://arxiv.org/abs/2104.06219): 61 drones, best mAP 81.9% when the query is close in time and 46.5% when matching a large view to a small one. There is some appearance signal, but it was not tested on identical models at tiny sizes, and backgrounds may leak identity. Nothing found shows identical tiny drones can be told apart. |
| Deep OC-SORT "weights appearance by crop quality" | Mechanism corrected ([paper](https://arxiv.org/abs/2302.11813)). Detector confidence controls the embedding *memory update*. The *association weight* comes from the best-vs-second-best similarity margin. |

## What changes in our plan
1. **Test a bigger detector input on Hailo: 640 vs 960 vs 1280 full frame, before any tiling.** A 13 px drone shrinks to about 4 px at 640, and the paper shows +10.8 AP going from 640 to 1280. The open risk is FPS: YOLOv8n at 1280 on Hailo-8 is unmeasured. That's the first Pi test.
2. **Add an "unknown / ambiguous" result for a returning drone** instead of forcing an old ID. This is open-set re-ID. The cloud scores already give it: if no cloud is clearly ahead, the drone stays "ambiguous" until more frames decide.
3. **Report re-entry metrics with citations:**
   - re-entry ID accuracy
   - false re-ID rate (wrong old-ID links / all old-ID links)
   - unknown false-accept rate (FAR, from [Liao et al. open-set ReID](https://arxiv.org/abs/1408.0872))
   - recapture latency (from [AR²-4FV, CVPR 2026](https://arxiv.org/abs/2603.07758))
   - accuracy by gap length (0-1, 1-2, 2-4, 4-8 s; our own extension)
   - HOTA/AssA and IDF1 via TrackEval
4. **Appearance stays a measured extra, not the backbone.** The notes' OSNet/FastReID gallery needs per-drone identity labels we don't have, and our drones are identical. Do one ablation: motion only vs motion + appearance used only on large, sharp crops. Report whichever wins.
5. **Treat the homography as uncertain.** Phone translation and tree parallax break the flat-plane assumption, so carry the registration error into the cloud's spread.

Already in our rules: split by recording/flight, never by frame (see the eval protocol in project memory).
