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


## Round 2: diagnosis-driven controls (cal500)

Keep all three mechanisms opt-in. Neither LOGO direction selects a change, and
no tested config improves returns while preserving pooled baseline IDF1.
The global frozen config remains the deployed baseline. This supersedes round
one's broad appearance-cost search; its historical measurements above remain
round-one evidence. Hardware and scoring conventions are unchanged.

| Setting | Returns E/M/H; /11 | Pooled IDF1 | MOTA | IDSW | IDs | FP |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 0/1/3; 4/11 | 0.800330 | 0.749374 | 9 | 12 | 487 |
| Tie centroid m=.05 w=.1 | 0/1/3; 4/11 | 0.800330 | 0.749374 | 9 | 12 | 487 |
| Tie nearest m=.05 rank (w=.25 same) | 0/1/4; 5/11 | 0.778878 | 0.749652 | 8 | 12 | 487 |
| Low revival .25 | 0/1/4; 5/11 | 0.575769 | 0.655076 | 13 | 15 | 836 |
| Low revival .35 | 0/1/4; 5/11 | 0.636412 | 0.692072 | 11 | 16 | 699 |
| Conditional size gate 5 | 0/1/3; 4/11 | 0.800330 | 0.749374 | 9 | 12 | 487 |
| Combined fixed config | 0/1/4; 5/11 | 0.574941 | 0.653686 | 13 | 15 | 844 |
| Final frozen baseline | 0/1/3; 4/11 | 0.800330 | 0.749374 | 9 | 12 | 487 |

The 29 settings were fixed before scoring: baseline; margins .05/.2/.5 crossed
with centroid or nearest-gallery pooling and pure ranking or additive weights
.1/.25/.5 (24); low revival thresholds .25/.35 (2); conditional size gate 5 (1);
and one combined setting (margin .2, nearest, weight .25, low .25, gate 5).
The smaller 112px model was chosen for every appearance setting before scoring;
224px was timed for comparison, not searched as another accuracy configuration.
No per-video thresholds or post-result search were used.

Selection uses the original training-group rule: maximize returns subject to no
training IDF1 loss, then IDF1, fewer FP, grid order. Easy+medium remain one capture
group. Easy+medium→hard selects baseline: held-out 3/9 returns and IDF1 .760902
unchanged. Hard→easy+medium also selects baseline: held-out 1/2 and .850784
unchanged. The promotion test requires a pooled return gain without pooled IDF1
loss and no loss of returns or IDF1 in either held-out direction. It fails.
`configs/reentry_appearance.json` freezes ONE global config with all additions
off: appearance_tiebreak=null, low_revive_score=0, revival_size_gate=0 and legacy
appearance_weight=0. No default was promoted.

### Generic runtime rules

Each mechanism has one opt-in TrackerConfig field:

- `appearance_tiebreak={"margin": .05, "weight": .25, "pooling": "nearest"}`:
  first compute the ordinary motion/size costs and reuse eligibility. Only LOST
  edges within `margin * abs(best_cost)` of the best in a detection row or a
  competing-candidate column receive appearance. Other pairs remain unchanged.
  Weight zero permutes the original tied motion costs according to appearance;
  positive weight adds the specified bounded cosine distance on tied edges only.
  Nearest means maximum cosine similarity over the bounded five-sample gallery;
  centroid means cosine against its normalized mean. Neither opens a physical
  gate. Visible assignment remains unchanged. The legacy broad appearance_weight
  and the new tie setting are mutually exclusive.
- `low_revive_score=.25` (or .35): after ordinary active/tentative matching and
  high-score confirmation, jointly assign remaining below-birth detections to
  LOST tracks through the existing physical gates and reuse cost threshold.
  A weak detection can revive once immediately, never create a new ID, and two
  detections cannot reuse the same LOST track. Unassigned weak candidates vanish.
- `revival_size_gate=5`: use the larger ratio only if the time since last seen
  is at least the existing history horizon (2 seconds), or the current/previous
  image box touches the source boundary (one-pixel tolerance). The visible size
  gate stays 3; speed/displacement gates and reuse costs stay unchanged.

Tie mode saves at most five confident, unclipped gallery samples per track,
spaced by one second. DINOAppearance stores prepared crop blobs, not full source
frames, and computes no embeddings until an actual eligible tie. Replay retains
past frame/box references and decodes them only on demand. Deferred samples are
embedded and cached at the first tie; each query is embedded once and shared.
No GT or future sample is used. Legacy appearance_weight keeps round-one eager
gallery behavior for reproducibility; it is off in every round-two setting.

### What the event evidence actually shows

Three pre-exit detector misses have no tracker ID to recover; these are outside
this intervention. The hard GT2 848→928 return has only two matched detections:
frame 946 score .1627073 and frame 949 score .1096506, both below .25/.35. Neither
requested weak threshold can recover it. Low revival instead adds clutter and
changes earlier assignments: .25 adds 349 FP rows and lowers IDF1 to .575769.
At .35 the extra FP count is 212 and IDF1 .636412. No lower threshold was tried.

Widening the easy GT2 gate admits ratio 4.183517 at frame 437, but ID2's cost
2.998131 still exceeds the unchanged 2.6 reuse threshold. ID3 costs 2.309309.
Removing this gate alone therefore changes no output bytes or metrics.

The two competing-ID margins from diagnosis are 1.879645 vs 2.150110 and
.586503 vs .595506. The latter contains a scorer quirk: hard GT1 1130→1148 has
immediately pre-exit ID5, but return ID1 restores the earlier true identity
(last matched GT1 at frame 1027). The return scorer compares only the immediate
pre-exit ID, counting this restoration as failure. Nearest m=.05 rank-only or
weight .25/.5 preserves ID5 instead: its nominal extra return is this event,
not a new correct global identity recovery. IDF1 falls to .778878 even while
switches fall 9→8. We keep both metrics and do not redefine the scorer.

### Smaller input and backend cost

DINOv2-small remains the same immutable Apache-2.0 checkpoint, with fixed-size
positional interpolation and ImageNet normalization; no training or added model.
The official [DINOv2 LICENSE](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)
was rechecked. Four seeded inputs at 112px give maximum raw OpenCV/PyTorch error
.0000348091, below .001; ONNX checker passes. The 112px ONNX SHA256 is
`82600659d8c6c699e8ef69b50a274f9493bb62e655cf6e72bf22594d5e873b61`.

On Apple M3 Pro CPU with four threads, 20 warmed forwards per backend measured
224px OpenCV/PyTorch 68.413/19.737 ms/crop and 112px 24.892/7.670 ms/crop.
Round one's 78.889ms is a separate run, not a paired torch comparison.
The exporter now times both backends with the same blobs/model/threads and can
record OpenCV per-layer timings. A warmed OpenCV224 profile totals 61.474ms:
MatMul 32.029, elementwise 12.893, GELU 8.724, reductions 2.798, softmax 2.718.
This forward-only gap excludes crop preprocessing and reflects backend execution.
The precise kernel/BLAS reason for the speed difference is UNVERIFIED; these data
do not establish that fused attention or a particular acceleration library caused it.
The patch token count falls from 256 to 64 at 112px; interpolation and graph
sizes match that exported input. Lower resolution accuracy is evaluated above.

Logical embedding calls (including delayed gallery inference) E/M/H: margin .05
0/0/11; margin .2 0/8/27–29; margin .5 0/8/33; combined 0/0/12. All off, low-only
and size-only settings make 0/0/0 calls. Calls depend on the resulting assignments.
These calls occur in bursts at confirmations; average per-frame cost does not
prove a real-time frame budget. Gallery crop preparation/storage and video seek
cost are separate from forward time; Pi inference and burst latency are unmeasured.

### Reproduce and verify round two

Export with `scripts/export_reentry_appearance.py --checkpoint <snapshot>
--out <external-output> --input-size 112`; repeat at 224 only for cost comparison.
Run `scripts/eval_reentry_appearance.py --cache-dir <cal500-cache>
--videos <practice-root> --model <external-output>/dinov2_small_112.onnx
--input-size 112 --out <external-replay-output> --baseline-source <main-skytrack>`.
The fixed grid, all MOTs, per-event scores, both LOGO directions, explicit adoption
decision, cache/model hashes and logical calls are saved. Existing memoization is
model-hash scoped; clearing it changes measured inference work, not logical calls.
Full replay results are external under `round2/cal500`; the short external report
is `round2_report.md`, and export checks/profile are under `round2`.

Mac CPU suite: 459 passed, six skipped. All three cal500 default MOTs are
byte-identical to main b136dad; opt-in contracts cover row/column ties, centroid
versus nearest, no-call single candidates, weak no-birth/no-duplicate-ID behavior,
and conditional size gates. Two reused capture groups and no additional
identity-labelled holdout remain the generalization limit. No Pi runs or push.
