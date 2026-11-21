# Extra public drone datasets (search of 21 Nov 2026)

What we looked for, matched to the test footage: handheld Pixel, 1920x1080, 30 fps, filmed from the ground looking up at open sky (overcast, dusk), motion blur, drone boxes 13 to 288 px wide (typically 50 to 100), two or more possibly identical drones leaving and re-entering the picture. Detector: YOLOv8s, one class `drone`, RGB only.

Priorities from the brief:
- **P1** ground-to-sky colour video or images of small, blurry drones
- **P2** "not a drone" images (birds, planes, kites, balloons, insects, empty sky) against false alarms
- **P3** multi-drone video with a track ID per drone, to test re-ID after re-entry
- **P4** harder colour backgrounds (trees, buildings, clouds, dusk)

Already owned, so not listed: Fara's dataset (our `drone_v1`), DUT Anti-UAV, Svanström / Halmstad drone dataset, Anti-UAV RGB part, our 1,854 synthetic Pixel-style images.

How this was checked: every row was opened on its official page, repo or paper on 21 Nov 2026 (web fetch and a real browser, both run by Claude). **checked** = the facts in the row come from that page. Anything the page does not say is written "not stated". **UNVERIFIED** = we could not open the primary source. Datasets are linked here, never committed to this repo.

## Top 3 to add now

All three can arrive today and download in Colab (not on a laptop). Licences are summarised in the table below.

1. **MAV-VID** (P1). About 40k labelled frames from 64 videos, already in YOLO format, and part of it was filmed with handheld mobile devices, the closest public match to our camera situation. No conversion needed.
   - Steps: in Colab, `curl -L -o mav_vid_dataset.zip https://bitbucket.org/alejodosr/mav-vid-dataset/raw/master/mav_vid_dataset.zip`, then `unzip -q mav_vid_dataset.zip -d /content/ext/mav_vid`. This is already cell 5 of `extra_videos_colab.ipynb` in Waleed's Drive (`MyDrive/CFHackathon`); cell 6 prints the folder layout and a sample label.
   - Before training: drop close-ups and keep 1 frame in 10, exactly like the other external sets, and let it count inside the external cap (see "Keeping Fara's data first" below).
   - Watch out: the Kaggle copy is gone (page not found); Bitbucket is the live source. Zip size is not shown on the repo page. No licence file in the repo.
2. **FBD-SV-2024** (P2). 28,694 frames from 483 fixed surveillance clips of flying birds, 1280x720. Half of the birds are under 32x32 px and most are 10 to 70 px, the same size as our drones, so they are the false alarms most likely to fool the detector.
   - Steps: download from figshare https://figshare.com/articles/dataset/FBD-SV-2024/27377595 (1.67 GB; Kaggle mirror `swjtuziwei/fbd-sv-2024`), extract frames with the authors' script from https://github.com/Ziwei89/FBD-SV-2024_github.
   - Use as negatives only: write an empty label file per frame (birds are "not a drone"), take about 1 frame in 20 so it adds roughly 1,000 to 1,500 images.
   - Watch out: research and learning use only, not commercial (figshare page). Fine for the hackathon; ask Fara before any product use.
3. **MCL USC drone dataset** (P1). 30 clips of a drone on the USC campus, 1920x1080, the same resolution as the test videos (camera position not stated on the page).
   - Steps: Hugging Face `uscmcl/MCL_drone_dataset`, two zips (`usc drone-001.zip`, `drone data-20250510T042718Z-002.zip`), already cell 5 of `extra_videos_colab.ipynb`. Boxes are on every 15th frame as `x_center y_center w h` in pixels: divide by 1920 and 1080 to get YOLO, use only the labelled frames.
   - Watch out: 5.63 GB, above the brief's 5 GB "ask Waleed first" line. Waleed asked for it earlier in the day; it is his call whether the cell runs. One drone model only.

Runner-up for P4: **DAB-Sky2** on Roboflow (39,827 images, CC BY 4.0, real DSLR and surveillance frames plus Blender/Unreal renders). It needs a free Roboflow account and API key, which a teammate has to create; we do not type keys.

P3 honest answer: we found **no free, ground-filmed, multi-drone set with track IDs that can arrive today**. UAV-M4 (identical drones, MOT `gt.txt` with IDs, 87 MB) is the closest, but it sits behind an IEEE DataPort subscription. Until then, re-ID is tested on the 3 practice videos and our 12 synthetic multi-drone clips. Recording our own two-drone Pixel clip and labelling it would beat any public set.

## Keeping Fara's data first

Waleed's rule for these additions: training stays centred on Fara's data, and new sets must not swamp it or delay the current run.

Current mix of run 1 (notebook v4), computed from the counts in `docs/TRAINING.md` and our data notes, not measured on Drive:

| Part | Entries in the training list | Share |
|---|---|---|
| Fara `drone_v1` train, non-Pixel frames | 8,922 | about 35% |
| Fara Pixel frames (`PXL_*`, 927 images, repeated 3x) | 2,781 | about 11% |
| External sample (DUT, Svanström, Anti-UAV), including about 800 negatives | 12,000 | about 47% |
| Synthetic drones pasted on Pixel frames | 1,854 | about 7% |

So Fara's data is about 46% of what the model sees, frames that look like the test camera (Pixel plus synthetic) about 18%, and "not a drone" images about 3%.

For run 2 (only after run 1 has practice-video scores to compare against):
- New drone sets (MAV-VID, MCL) **replace** part of the 12,000 external sample instead of adding to it, so Fara's share does not drop.
- FBD-SV-2024 birds go in as negatives on top, raising "not a drone" images from about 3% to about 8%.
- Validation stays `drone_v1` val plus the 3 practice videos, so run 1 and run 2 are compared on the same footage.
- Nothing above changes run 1.

## All candidates

| Dataset (official link) | Serves | What it shows | Size | Labels | Licence (commercial?) | Access | Fit 1-5 | YOLO effort | Status |
|---|---|---|---|---|---|---|---|---|---|
| [MAV-VID](https://bitbucket.org/alejodosr/mav-vid-dataset) | P1 | 64 videos (53 train / 11 val), 40,232 frames; sources include handheld mobile devices | zip size not shown | YOLO boxes, one class | none stated, no licence file (treat as research only) | direct zip, no login | 4 | none | checked (benchmark README, Bitbucket repo; Kaggle copy gone) |
| [MCL USC drone dataset](https://huggingface.co/datasets/uscmcl/MCL_drone_dataset) | P1 | 30 clips on the USC campus, about 1 min each, 1920x1080, 15 fps, one drone model; camera position not stated | 5.63 GB (2 zips) | boxes on every 15th frame, `x_c y_c w h` in pixels; no track IDs stated | USC copyright notice: free of charge, keep the notice; commercial not stated | public Hugging Face | 4 | small (normalise) | checked |
| [Real World Object Detection Dataset for Quadcopter UAV Detection](https://github.com/Maciullo/DroneDetectionDataset) (Pawełczyk & Wojtyra, IEEE Access 2020) | P1, P4 | 51,446 train + 5,375 test frames, 640x480, cut from public YouTube videos; viewpoint not stated | about 5 GB; HF mirror [pathikg/drone-detection-dataset](https://huggingface.co/datasets/pathikg/drone-detection-dataset) 4.65 GB parquet | XML boxes (original), COCO-style `[x,y,w,h]` on the HF mirror; one class | MIT "for image tags" (labels only); frames come from YouTube, image rights not covered | HF mirror public; original on chomikuj.pl | 3 | small (parquet to jpg + txt) | checked |
| [FBD-SV-2024](https://github.com/Ziwei89/FBD-SV-2024_github) | P2 | 483 fixed surveillance clips, 28,694 frames, 1280x720, 25 fps; 28,366 flying birds, mostly 10 to 70 px | 1.67 GB (figshare) | VOC XML boxes, class `bird`, `track_id` in the VID labels; `voc2yolo.py` included | no licence named; figshare: research and learning only, **not commercial** | figshare, Kaggle, Baidu, no login stated | 4 | small (script provided; we use empty labels) | checked |
| [Open Images V7](https://docs.ultralytics.com/datasets/detect/open-images-v7) (class subset) | P2 | general photos; classes Bird, Airplane, Aircraft, Helicopter, Kite, Balloon, Insect. **No Drone class**, so a drone in these photos would be unlabelled | full set 561 GB; a class subset is far smaller (not measured) | boxes, 601 classes | CC BY 4.0 badge on the Ultralytics page; per-image licences UNVERIFIED | public, download by class with FiftyOne | 3 | small (export classes as empty labels) | checked (class list), licence partly |
| [UAV detection dataset, KIOS / EVAI](https://zenodo.org/records/7477569) | P1 | 1,535 images (768 / 384 / 383), 1,620 drones; angles and lighting vary; viewpoint and resolution not stated | 1.2 GB | COCO, YOLO and VOC; one class `Drone` | CC BY 4.0 (Zenodo) (commercial yes, with credit) | direct Zenodo links, no login | 2 | none | checked |
| [DAB-Sky2](https://universe.roboflow.com/mama-f9hsf/dab-sky2) | P4, P1 | 39,827 drone images from DSLR and 2K surveillance cameras plus Blender / Unreal renders | not stated | boxes and polygon masks; class `Drone` | CC BY 4.0 (commercial yes, with credit) | Roboflow account and API key | 3 | none (YOLOv8 export) | checked, size UNVERIFIED |
| [UAVDB](https://github.com/wish44165/UAVDB) | P1 | 18,061 frames from static ground cameras watching drones (built on the multi-view drone tracking data of Li et al., IROS 2020), 1920x1080 to 3840x2160 | not stated | paired `.jpg` / `.txt` boxes plus SAM2 masks; format not named | repo is MIT; dataset licence not stated | **no dataset download link on the repo page** | 4 if obtainable | not known | checked, access UNVERIFIED |
| [UAV-M4 (Fourier Tracker)](https://ieee-dataport.org/documents/fourier-tracker) | P3 | swarms of identical drones, 11,850 frames, 640x480, 30 fps, 4 flight patterns; viewpoint not stated | 87 MB | MOTChallenge `gt.txt` **with track IDs** | CC BY 4.0 (commercial yes, with credit) | IEEE DataPort login and subscription | 3 | none (already MOT) | checked |
| [MM-UAV](https://xuefeng-zhu5.github.io/MM-UAV/) | P3 | 1,321 RGB + thermal + event sequences, 1 to 4 drones each, scored with IDF1 / ID switches; viewpoint not stated | not stated (over 2.8M frames) | not stated | not stated (paper is CC BY-NC-SA 4.0) | page says both "released soon" and "released at Baidu Cloud" | 2 | not known | checked, access UNVERIFIED |
| [Drone Dataset (UAV)](https://github.com/dasmehdix/drone-dataset) (Mehdi Özel) | P4 | about 1,359 images scraped from Google / Yandex and YouTube; boxes 183 to 3,101 px, so mostly close-ups | 364 MB | `.txt` and `.xml` boxes; one class | MIT ("academical and fun purpose") | Kaggle / Dataset Ninja | 1 | none | checked |
| [Drone, sky, trees](https://universe.roboflow.com/bignose/drone-sky-trees/dataset/1) | P4 | 318 images (278 / 27 / 13) | not stated | boxes implied by export formats; classes not stated | not stated | Roboflow account | 1 | none | checked |
| [SOD4SB / MVA2023 small birds](https://arxiv.org/pdf/2307.09143) | P2 | 39,070 images of small birds filmed **from drones** (4K) over cities, parks, fields | not stated | boxes, class `bird` | not stated | Google Drive folder from the paper | 2 | small | checked |
| [Kaggle Drone Object Detection](https://www.kaggle.com/datasets/sshikamaru/drone-yolo-detection) | P1 | 4,000+ drone images, varied backgrounds | not stated | YOLO, one class | not stated | Kaggle login | 2 | none | UNVERIFIED (only a third-party page read) |

## Rejected

- **AirBirds**: 165 GB, request form, CC BY-NC-SA (non-commercial), birds average under 10 px, smaller than our smallest drones.
- **BirDrone** (IEEE DataPort): needs an IEEE DataPort subscription; 2,970 images is small anyway.
- **Drone-vs-Bird**: videos only by email request plus a signed agreement, research only; will not arrive today (annotations are public, videos are not).
- **ARDrone** (Peraton Labs, Pixel 2 on a tripod): no public download.
- **Det-Fly** (and its Roboflow copy): air-to-air; the copy is research only, not commercial.
- **UAVSwarm, MOT-Fly, AIRMOT**: air-to-air swarm sets, per the SCT-MOT paper; low priority.
- **ARD-MAV, LRDDv3**: filmed from a flying drone (air-to-air).
- **DynUAV**: filmed from a DJI Mini 4 Pro at 80 to 120 m (top-down), no download link yet.
- **Anti-UAV410, Anti-UAV600, AOT, Hui**: no RGB in the "Securing the Skies" survey table (thermal or other modality).
- **Synthetic Drone (CORD 2022)**: classification only.
- **MAV-VID on Kaggle**: page no longer exists; use the Bitbucket copy.
- **Gremleen/drone-detection-dataset**: duplicate of the pathikg mirror.

Not checked (page blocked, fetch failed or out of time): M3OT (reCAPTCHA on PMC), GL-DT (arXiv fetch failed), FL-Drones, NPS-Drones, MMAUD, RGBT-Tiny. "UAV-M4" turned out to be the Fourier Tracker set above.

## Our YouTube link list against this brief

Collected earlier today (`links_good`, `links_maybe`, `links_negative`; 149 videos, all under 3 minutes, no FPV-view clips). They are not datasets in the brief's sense because **none has labels**, so they need our detector plus a hand check before training.

| List | Videos | Serves | Fit to the test footage | Licence |
|---|---|---|---|---|
| good | 57 | P1, P4 | filmed from the ground, but judged from thumbnails most drones are larger and closer than our typical 50 to 100 px (not measured); sunset silhouettes and city or tree flybys help P4 | 25 CC-BY, 32 standard YouTube |
| maybe | 29 | P1 | phone and news sightings, toy drones; needs a look | 7 CC-BY, 22 standard YouTube |
| negative | 63 | P2 | birds, planes, helicopters, kites, balloons, insects, empty sky; usable as empty-label frames once checked for drones; also sky frames for Hailo calibration | 8 CC-BY, 55 standard YouTube |

- P3: a few two-drone clips exist, but without IDs they cannot score re-ID.
- Licence: standard YouTube licence grants no reuse, so those 109 videos stay out of the repo and the demo (commercial: no). The 40 CC-BY ones can be shown with credit (commercial: yes, with credit).
- Downloads run in Waleed's own Colab (`extra_videos_colab.ipynb`) into his Drive folder; nothing was uploaded to the team Drive.
