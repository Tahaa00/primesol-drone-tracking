# Run1 Hailo preparation

Owner: Tahaa00; branch: task/run1-hailo.

Scope: notebooks/compile_hailo_334_run1.ipynb; compiler/runtime rectangular-input fixes and tests only if inspection proves necessary; README.md; required STATUS, RESULTS, LEARNINGS and PRESENTATION_LOG records.

Download artifacts outside git; inspect ONNX without inference; prepare DFC 3.34 CPU Colab workflow; score Waleed saved BoT-SORT MOT/returns against practice GT. No host compile/train/inference, tracker changes, PR or merge. Stop on gdown permission/quota failure.

Prepared: selected downloads and IDs external; ONNX and 500-image count verified; existing rectangular path needs no code change. Notebook statically verified, not executed. Saved results/ BoT-SORT: 0/11 returns, pooled IDF1 .509437, MOTA .806954, 25 switches, 39 predicted IDs. Host suite: 487 passed, 7 skipped. New compile and Pi benchmark remain for lead. No PR requested.

2026-11-21 continuation authorized by Taha: benchmark compiled run1 HEF on Pi using deployed defaults, capture/replay exact detections, score and diagnose returns, update required records, commit and open an assigned PR. Scope includes the existing README index. No tracker changes or merge into main.

Completed: pinned3aa4d05 source and HEF staged separately; all three full captures and unlogged throughput runs match byte-for-byte, as do host cache and instrumented diagnostic replays. Baseline/Case2 scoring: run1 IDF1 .407619/MOTA .312100,2switches,5IDs,detF1 .477037,0/11 returns; cal500 .800330/.749374,9switches,12IDs,.877338,4/11. Three detector-miss/eight low-score return failures. Raw files/cache remain external under _run1/pi. Pi idle/unlocked/left on; no system changes. Current-main documentation reconciled for publication; runtime provenance remains pinned to measured source. 487 original-source and598 final publication-source host tests passed,7 skipped each.
