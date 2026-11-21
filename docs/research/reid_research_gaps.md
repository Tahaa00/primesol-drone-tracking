# Drone re-ID: research gaps and borrowed solutions (Fri 20 Nov 2026)

Sources: my own search plus ChatGPT (Codex) and Gemini (Antigravity) runs. Full raw reports are kept outside the repo (not committed).
Checked by me against the real page: Moore 2021, 2503.17237, 2505.04917, DLR SAMURAI 2601.04798, HomView-MOT 2403.10830, GL-YOMO 2411.02582. Existence-checked only: DroBoost, EECTracker, SCT-MOT, the rest. All ms timings are model estimates, not measured.

## The gap the papers admit themselves
- **IDs are lost after long absence / out-of-view.** PPTracker (CVPRW 2025, Anti-UAV swarm): "persistent challenges remain in maintaining identity consistency for targets experiencing prolonged occlusion or out-of-view movement." [paper](https://openaccess.thecvf.com/content/CVPR2025W/Anti-UAV/papers/Qin_PPTracker_Tracking_UAV_Swarms_with_Prior_Prompt_CVPRW_2025_paper.pdf)
- **YOLO + BoT-SORT gives new IDs after brief occlusion and swaps IDs when UAVs overlap** (verified, Sec. 4.5). [arXiv 2503.17237](https://arxiv.org/abs/2503.17237)
- **The 2025 Anti-UAV winner assumes "the target is likely to appear near its previous location"** (verified), which breaks on an 8 s exit. [arXiv 2505.04917](https://arxiv.org/abs/2505.04917)
- **SAMURAI for drones (DLR 2026): unstable or oversized boxes when the drone leaves and re-enters the frame** (verified). [arXiv 2601.04798](https://arxiv.org/abs/2601.04798)
- **Swarm-motion trackers lose their benefit when track history is sparse**, and run at about 21 FPS on Jetson Orin NX. [EECTracker 2609.15171](https://arxiv.org/abs/2609.15171)

## Were our ideas done before?
| Idea | Verdict | Prior art |
|---|---|---|
| World map (chained homography) | Building blocks published. Use it as infrastructure, not the headline. | [HomView-MOT](https://arxiv.org/abs/2403.10830) (frame-pair homography, ground objects), [SoccerNet GSR minimap](https://arxiv.org/abs/2404.11335), [UCMCTrack](https://arxiv.org/abs/2312.08952) |
| Possibility cloud | **The principle is published.** Moore et al. 2021 keep particle beliefs with *negative information* through FOV exits and re-entries, with probabilistic association (ground cars, downward UAV camera, road network). Quo Vadis 2022 forecasts several futures in a world frame to bridge long occlusions. **New only in our setting:** sky, handheld rotating phone, unconstrained motion, identical drones. | [Moore 2021](https://www.frontiersin.org/articles/10.3389/frobt.2021.744185/full), [Quo Vadis](https://arxiv.org/abs/2210.07681) |
| CNN checker on low-threshold YOLO | Published | [DroBoost](https://arxiv.org/abs/2407.00830), [Sequence models drone-vs-bird](https://arxiv.org/abs/2207.10409), [Seidaliyeva 2020](https://www.mdpi.com/1424-8220/20/14/3856) |
| Copy-paste synthetic data | Published for images. **Trajectory-consistent videos with exits and re-entries as a test harness: no precedent found.** | [Chen 2017](https://arxiv.org/abs/1712.00863), [Track Boosting](https://arxiv.org/abs/2111.12389) |

## Ranked shortlist: gap -> borrowed solution -> Pi/Hailo fit
1. **Re-entry ID loss -> "negative-information" possibility cloud in a sky atlas** (from robotics/radar: Moore 2021, PMBM with P_D(x)=0 outside the view). Particles in the area the camera is looking at, where it sees nothing, get killed. So the cloud learns "it's not here, so it must be over there." The pitch line: "we know where the drone ISN'T." Needs a joint assignment across all lost drones, not per-drone density. **Fit:** CPU only, a few hundred particles x 10 drones, no NPU. **Honest pitch:** a radar/robotics technique carried over to handheld counter-UAV for the first time, not a new principle. Sources: [Moore](https://www.frontiersin.org/articles/10.3389/frobt.2021.744185/full), [PMBM](https://arxiv.org/abs/1703.04264).
2. **Premature new IDs and crossing swaps -> cell-biology two-stage gap-closing LAP** (Jaqaman u-track / TrackMate). Stage 1 links frames. Stage 2 runs one assignment over track ends and starts, with explicit "birth" and "death" options, scored by the cloud likelihood. **Fit:** a few-by-few `scipy linear_sum_assignment`, under 1 ms CPU. Not found applied to drones. Sources: [TrackMate LAP](https://imagej.net/plugins/trackmate/trackers/lap-trackers), [u-track](https://github.com/DanuserLab/u-track).
3. **Same-frame exclusion as a free hard constraint** (idtracker.ai / TRex animal tracking). Two drones seen at the same time can never share an ID, so a returning drone can't take the ID of one that's still visible. Use it as a constraint in #2, not as an appearance model (our drones look identical). **Fit:** free. Sources: [idtracker.ai](https://arxiv.org/abs/1803.04351), [new idtracker.ai 2025](https://elifesciences.org/articles/107602).
4. **Calibrated confidence (5% of score) -> radar track score.** Use the log-likelihood ratio / SPRT track confirmation (Blackman), plus a per-ID probability from #1. The confidence column then means something: it drops while a drone is only predicted, and it shows "82% drone 3" at re-entry. **Fit:** a few flops per track. Sources: [MATLAB trackScoreLogic](https://www.mathworks.com/help/fusion/ref/trackscorelogic.html), [BASE probabilistic MOT](https://arxiv.org/abs/2309.12035).
5. **Camouflaged drones in trees -> space-debris track-before-detect.** Shift-and-stack / DP-TBD of the YOLO score map along candidate velocities, in the stabilized frame, so a weak but consistent blob beats a flickering branch. **Partly prior:** Rozantsev used motion-compensated cubes, and TBD exists for static IR. **Risk:** it needs the raw pre-NMS score grid from Hailo, and the stock HEFs do NMS on chip, so we'd have to recompile without it. Sources: [synthetic tracking](https://arxiv.org/abs/1309.3248), [DP-TBD analysis](https://arxiv.org/abs/2512.11170).
6. **Fast turns break IoU -> sports expansion-IoU** (Deep-EIoU, C-BIoU from SportsMOT). This is a cheap tracking-consistency gain, not a novelty point. Sources: [Deep-EIoU](https://arxiv.org/abs/2306.13074), [C-BIoU](https://arxiv.org/abs/2211.14317).

**Recommendation:** pitch #1+#2+#3+#4 as one story ("radar + cell-biology tracking brought to a handheld counter-drone camera"), use #6 quietly, and try #5 only if Hailo can output raw score maps. The synthetic re-entry videos are how we prove it: IDF1 and re-ID numbers versus plain BoT-SORT.

## Not verified
- Timings in ms (the models' estimates).
- The "+73% bird rejection" claim for 2207.10409.
- The AFLink "24K params" claim.
- The CMRTrack (2607.23209) quotes.
- Moore 2021 Sections 3 to 7 (read through a summary).
