# Run1 Hailo preparation

Owner: Tahaa00; branch: task/run1-hailo.

Scope: notebooks/compile_hailo_334_run1.ipynb; compiler/runtime rectangular-input fixes and tests only if inspection proves necessary; README.md; required STATUS, RESULTS, LEARNINGS and PRESENTATION_LOG records.

Download artifacts outside git; inspect ONNX without inference; prepare DFC 3.34 CPU Colab workflow; score Waleed saved BoT-SORT MOT/returns against practice GT. No host compile/train/inference, tracker changes, PR or merge. Stop on gdown permission/quota failure.

Prepared: selected downloads and IDs external; ONNX and 500-image count verified; existing rectangular path needs no code change. Notebook statically verified, not executed. Saved results/ BoT-SORT: 0/11 returns, pooled IDF1 .509437, MOTA .806954, 25 switches, 39 predicted IDs. Host suite: 487 passed, 7 skipped. New compile and Pi benchmark remain for lead. No PR requested.
