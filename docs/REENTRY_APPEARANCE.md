# Re-entry appearance experiment

The accuracy goal was not met. Keep the deployed defaults: 4/11 same-ID returns,
pooled IDF1 0.800330 on the cal500 replay. The opt-in runtime is available for
further research; none of its tested settings warrants deployment.

All replay/export measurements below use an Apple M3 Pro MacBook Pro, 18 GB,
Darwin arm64 CPU, OpenCV 4.10.0, four OpenCV threads. Detection caches were
replayed without detector inference, training, camera correction, CNN or cloud.
These are tracking accuracy results on reused practice clips, not new Pi
throughput measurements. The three default prediction files match main b136dad
byte for byte on both cache sets.

## Before, components, and frozen result

Returns are easy/medium/hard, with denominators 1/1/9 (11 total). IDF1 and MOTA
are pooled by the existing scorer; IDs sum distinct predicted IDs per sequence.
FP means false-positive MOT rows at IoU 0.5. All numbers below were measured on
the Mac CPU replay of the stated cache set.

| Cache | Setting | Returns E/M/H; total | IDF1 | MOTA | IDSW | IDs | FP |
|---|---|---|---:|---:|---:|---:|---:|
| 832 | Baseline | 0/1/5; 6/11 | .780364 | .772462 | 7 | 10 | 355 |
| 832 | Appearance weight 1 | 0/1/4; 5/11 | .696572 | .771905 | 9 | 11 | 355 |
| 832 | Hold .033 s | 0/1/4; 5/11 | .703776 | .775243 | 8 | 10 | 380 |
| 832 | Retention 60 s | 0/1/5; 6/11 | .780364 | .772462 | 7 | 10 | 355 |
| 832 | Retention 60 s + growing size gate | 0/1/5; 6/11 | .780364 | .772462 | 7 | 10 | 355 |
| 832 | Frozen baseline | 0/1/5; 6/11 | .780364 | .772462 | 7 | 10 | 355 |
| cal500 | Baseline | 0/1/3; 4/11 | .800330 | .749374 | 9 | 12 | 487 |
| cal500 | Appearance weight 1 | 0/1/3; 4/11 | .708196 | .748818 | 11 | 14 | 487 |
| cal500 | Hold .033 s | 0/1/4; 5/11 | .779643 | .754381 | 8 | 12 | 507 |
| cal500 | Retention 60 s | 0/1/3; 4/11 | .800330 | .749374 | 9 | 12 | 487 |
| cal500 | Retention 60 s + growing size gate | 0/1/3; 4/11 | .800330 | .749374 | 9 | 12 | 487 |
| cal500 | Frozen baseline | 0/1/3; 4/11 | .800330 | .749374 | 9 | 12 | 487 |

## Grouped selection

The same fixed 24 configurations were evaluated on both cache sets. Grid:
retention/growth pairs (20 s, 0), (60 s, 0), (60 s, .5), crossed with confirmation
.10/.033 s and appearance weights 0/1/3/6. Gallery K=5 and sample period=1 s
were fixed. The size ratio limit is `3 * (1 + growth * sqrt(seconds_lost))`;
the visible-track gate and physical displacement limit remain unchanged.
No additional search followed the negative results.

Select on the training group by maximum same-ID returns subject to its pooled
IDF1 being at least baseline; break ties by IDF1, fewer FP, then grid order.
The held-out group is never used to choose its thresholds. Easy and medium are
one capture group. Results on Mac CPU replay:

- 832, train easy+medium, test hard: choose .033 s hold, weight 0, retention 20 s;
  held-out IDF1 .663126 -> .523678, returns 5/9 -> 4/9.
- 832, train hard, test easy+medium: choose baseline; held-out IDF1 .928230
  unchanged, returns 1/2 unchanged.
- cal500, train easy+medium, test hard: choose .033 s hold, weight 0,
  retention 20 s; held-out IDF1 .760902 -> .722276, returns 3/9 -> 4/9.
- cal500, train hard, test easy+medium: choose baseline; held-out IDF1 .850784
  unchanged, returns 1/2 unchanged.

The adoption gate fails. `configs/reentry_appearance.json` freezes the existing
global defaults. The short hold's extra cal500 return is accompanied by lower
identity consistency and 20 extra FP rows. Longer retention and the widened
gate alone cannot overcome the existing cost/ranking problem.

The cache worker's extra-data inventory found four unlabelled cached videos
and detection-only label archives, with zero additional identity-labelled
sequences. Unknown extra-video return counts are not zero. Independent
identity generalization cannot be established from these data.

## Runtime and cost

`SkyTracker(..., cfg=TrackerConfig(appearance_weight=1),
appearance=DINOAppearance(model_path))` opts in; supply the matching source BGR
image with `step(..., frame_bgr=frame)`. The normal pipeline and tracker defaults
remain unchanged. The replay script has `--cache-dir`, never runs a detector,
and lazily decodes only source frames needed for crop inference.

Confirmed tracks sample confident boxes (score >= birth) at most once per
second, excluding clipped/near-edge and under-four-pixel boxes. Each gallery
holds at most five unit embeddings. Only physically eligible LOST revival pairs
receive `weight * clip(1 - cosine(query, gallery_centroid), 0, 1)`. Missing
appearance is neutral. Queries are computed once per candidate confirmation,
shared across lost candidates, and cannot open a gate or affect visible
assignment. Galleries transfer with revived IDs. No GT identity or future
observation enters the runtime or embedding memo.

DINOv2-small is exported at fixed 224px with a 384-dimensional CLS output and
ImageNet normalization. Positional interpolation is precomputed exactly for
this fixed input. Four seeded input checks against CPU PyTorch gave maximum
raw-output error .0000361800 (< .001); ONNX checker also passed. OpenCV 4.10
forward mean: 78.889 ms/crop after warmup (20 calls). The model artifact SHA-256
is d360695e4b50990ececa7cdcb13b7d00397b4ca40aa3b01798f45700bff39394.
The official [DINOv2 LICENSE](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)
is Apache-2.0. No new runtime library is required; weights remain external.

For weight 1, logical calls on 832 are 30/30/73 and on cal500 are 29/31/80 for
easy/medium/hard. These include gallery and query calls even when a memo avoids
repeated grid inference. Cal500 measured crop preparation + forward mean is
78.625 ms (244 unique calls across all settings), p95 90.211 ms. Estimated
amortized cal500 embedding cost is 4.462/3.418/4.575 ms/frame at Mac crop speed,
excluding video decoding and memo I/O. The frozen config makes zero calls.
Pi CPU cost is unmeasured: only about 1.1x slowdown on hard would exceed the
5 ms/frame budget, so the optional embedder is a deployment cost risk.

The earlier GT-crop embedding study is not a validation of this runtime:
this experiment uses detector crops and fixed 224px input; the earlier study
used a different preprocessing/input-size path. Tiny, noisy boxes and gallery
contamination remain risks. A bounded positive appearance cost can discourage
correct reuse against the unchanged birth cost. Do not claim its GT result
transfers to tracking.

## Reproduction and artifacts

Export with `scripts/export_reentry_appearance.py --checkpoint <snapshot>
--out <external-output>` using a local immutable DINOv2 snapshot. Its export-only
dependencies are torch, transformers and onnx; inference uses cv2.dnn only.
Run `scripts/eval_reentry_appearance.py --cache-dir <cache> --videos <practice>
--model <external-output>/dinov2_small_224.onnx --out <new-output>` for each cache
set. `protocol.json`, all 24 `config_XX` prediction directories, per-video
`results.json`, `logo.json`, model/cache hashes and latency samples are saved.
The external appearance report also records tests and the Git write limitation.
Use `REENTRY_TEST_CACHE=<cache>` with `python -m pytest -q` to enable all-three
main-versus-current byte comparisons. Unit tests cover bounded costs, lazy
queries, physical gates, sparse/eligible galleries and unchanged visible IDs.
