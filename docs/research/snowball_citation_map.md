# Snowball citation search: drone re-ID (Sat 21 Nov 2026, ~1:30am)

Method: we took 14 seed papers and pulled each one's references (backward) and the papers that cite it (forward). Then we did one more hop from the 3 best new finds. The source was OpenAlex, because Semantic Scholar rate-limited us.
- Codex took the re-entry/drone seeds (41 papers kept). Antigravity took the cross-domain seeds (42 kept).
- Full raw reports are kept outside the repo (not committed).
- I web-checked that 4 of the top finds exist: ARC-SORT, Context-Aware Identity Prediction (anti-UAV), EECTracker and SCT-MOT. I could not find Gimballed-camera PMBM (AIAA 2026) or A2MGA-track (2026) on the open web. They came from the OpenAlex API only, so treat them as unconfirmed.
- All Pi/Hailo speed claims in the raw reports are the models' guesses.

## Verdict: what is still ours
Nobody does the whole pipeline. But **the negative-information cloud is an established tracking idea**:
- [Koch 2005, "negative sensor evidence"](https://doi.org/10.1016/j.inffus.2005.09.002)
- [Particle filter leveraging lack of measurement, ACC 2017](https://doi.org/10.23919/ACC.2017.7963180)
- [FISST bounded FOV and negative information, FUSION 2020](https://doi.org/10.23919/fusion45008.2020.9190174)
- [Moore 2021](https://doi.org/10.3389/frobt.2021.744185)
- Gimballed-camera PMBM 2026 (unconfirmed)

**World-coordinate memory from a moving UAV also exists**, but it needs GPS or gimbal telemetry: [Memory Maps on UAVs, IROS 2023](https://doi.org/10.1109/iros55552.2023.10342453) and [Sea You Later, WACVW 2024](https://doi.org/10.1109/wacvw60836.2024.00093).

**What stays ours:**
- vision-only sky map from a handheld phone (no GPS/IMU)
- identical airborne targets
- out-of-view gaps up to 8 s
- measured FPS on the Pi
- the specific combination below

**Pitch framing:** "We took mature radar and cell-biology tracking theory and made it run on a phone-video counter-drone problem at the edge." Don't claim to have invented the mechanism. CTOs who know radar will catch that.

## New, better ideas from the snowball
1. **Background-aware detection probability P_D(x)** (from cell tracking with a time-varying detection profile, [TMI 2015](https://doi.org/10.1109/tmi.2015.2390647), and [Expected P_D, occlusion-aware MOT](https://arxiv.org/abs/2511.20239)).
   - Against open sky, P_D is high, so "looked and saw nothing" kills particles.
   - Against trees, P_D is low, so not seeing the drone is weak evidence and the particles survive.
   - This handles camouflage and re-entry in one rule. It's the strongest upgrade to our cloud, costs nothing on the CPU, and I found no precedent for drones.
2. **Shift-and-stack on detection lists, not pixels** ([Stetzler 2025, AJ](https://doi.org/10.3847/1538-3881/ae0e1a)).
   - Keep the sub-threshold YOLO boxes and stack them along the cloud's velocity hypotheses, so a weak but consistent camouflaged drone gets confirmed.
   - **This removes the Hailo risk from last round**: we don't need raw score maps, just a low NMS threshold.
3. **Dimensionless MHT track score** ([Bar-Shalom 2007, TAES](https://doi.org/10.1109/taes.2007.357141)). A closed-form radar score that drives the confidence column.
4. **OC-SORT re-update after a gap** ([CVPR 2023](https://doi.org/10.1109/cvpr52729.2023.00934)). When a drone is re-found, re-fit its motion on a virtual path across the gap, so the Kalman doesn't jump. Cheap.
5. **Exclusion and tracklet linking** ([Detection- and trajectory-level exclusion, CVPR 2013](https://doi.org/10.1109/cvpr.2013.472), [network-flow tracklet stitching 2011](https://doi.org/10.1109/aero.2011.5747436), [set-cover track graphs CVPR 2011](https://doi.org/10.1109/cvpr.2011.5995515)). Same-frame exclusion is established, so use it but don't pitch it as new.
6. **Pitch story from biology:** [wild mosquito swarms, MHT + particle filter on identical flying specks (J R Soc Interface 2012)](https://doi.org/10.1098/rsif.2012.0150). It's the closest cross-domain analog to identical drones and a memorable line for the jury.

## Gaps quoted by the papers (to put on a slide)
- **ARC-SORT 2026** ([arXiv 2610.22306](https://arxiv.org/abs/2610.22306)): "For players who leave the frame for seconds, motion extrapolation carries no information, so our offline re-identification drops the usual motion gate and links tracklets by appearance alone". This fails for identical drones. A cloud with negative information is exactly the answer.
- **Context-Aware Identity Prediction, anti-UAV 2026** ([Remote Sensing 18(13):2084](https://doi.org/10.3390/rs18132084)): recovers dormant tracks but stops at 120 frames and runs 17.8 FPS on an RTX 4090. Our gaps are up to 240 frames, on a Pi.
- **Wearable-camera MOT 2021** ([ICASSP](https://doi.org/10.1109/icassp39728.2021.9414747)): "existing MOT methods can not handle well frequent disappearing/reappearing targets in the field of view".
- **EgoTracks 2023**: "Previous datasets under-emphasize this re-detection problem". So report our metrics split by re-entry events, not just overall IDF1.

## Evaluation ideas
- Report re-ID accuracy per re-entry event, bucketed by gap length (EgoTracks-style).
- [DanceTrack](https://doi.org/10.1109/cvpr52688.2022.02032) and [UAVSwarm dataset (3-23 drones)](https://doi.org/10.3390/rs14112601) can serve as extra offline stress tests for identical-appearance association.

## Citation map (seed -> best finds)
- Moore 2021 -> lack-of-measurement PF 2017 -> Koch 2005 negative evidence. Forward: Gimballed PMBM 2026.
- PMBM -> Grid-birth PMBM 2021 -> FISST negative info 2020.
- Quo Vadis -> SUSHI 2023, exclusion CVPR 2013, network flow 2008, LTTrack 2024 (zombie-track re-match).
- PPTracker -> UAVSwarm dataset, SiamAD anti-UAV re-detection.
- Strong Baseline (2503.17237) -> Context-Aware Identity Prediction anti-UAV 2026.
- Deep-EIoU -> C-BIoU 2023, ARC-SORT 2026, Sea You Later 2024 -> Memory Maps 2023.
- u-track -> TrackMate, LAPJV solver, adaptive P_D cell tracking 2015.
- BASE -> dimensionless MHT score 2007, OC-SORT, BoostTrack.
- Synthetic tracking -> catalog shift-and-stack 2025, orbit-prior stacking 2026.
- GReTA -> mosquito swarm MHT+PF 2012, set-cover track graphs 2011.
- Out of Sight -> object permanence ICCV 2021, EgoTracks, Whareformer 2026.
