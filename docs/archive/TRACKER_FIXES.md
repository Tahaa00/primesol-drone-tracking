# Combined tracker fixes

All numbers: **reused practice data, not blind; Apple M3 Pro CPU, Darwin arm64**.

The size gate (`fixed|growing`), continuity (`off|on`) and birth guard (`off|on`) coexist. Defaults remain **fixed/off/off**, with size growth zero. All original positional configuration arguments retain their indices. Growing mode’s cap also bounds the optional revival gate; behavioral tests cover a ratio above three before the cap and actual step-level reuse.

Cal500 pooled IDF1: OFF .800330; size .800330; continuity .656391; birth .598214; continuity+birth .699318; all .699318. OFF has9 switches/12IDs/4of11returns; reference combinations have11switches/11IDs/4of11returns. Oracle L0/L1 and FP-only improvements do not establish real-detector benefit. Best combined candidate `combo_0_wide_0.1` still loses cal500 IDF1; training-only LOVO over18 candidates has a regressing fold. Easy/medium share a recording.

Keep size OFF because cal500 does not improve and L0 drops; continuity OFF because cal500 IDF1/returns drop; birth OFF because higher returns accompany lower IDF1 and held-out regressions; combinations OFF because cal500/LOVO fail the rule. Real-cache diagnosis identifies wrong reuse at hard559/853 for continuity, medium389 and hard799/810 for birth guarding; short-window returns can preserve an already-wrong identity.

Tracker-only ms/frame: OFF 0.159749 [0.157993–0.163545]; best combined 0.178037 [0.176461–0.179684]. Detection, decoding, stabilization and I/O excluded; end-to-end FPS/mAP/Pi timing not measured. Four extra no-GT caches load; ID counts are not accuracy evidence. Historical legacy YOLOv8s832 lineage is inferred; exact checkpoint/hash is UNVERIFIED.

Validation: **545 passed,7skipped**; all36 OFF MOT files byte-identical to `d7bdf47`, including all3 deployed cal500 files. No commit. The resolved source could not be staged because the sandbox denies shared `index.lock` creation; the index remains unmerged.

Reproduce with eval_tracker_fixes.py (historical script removed during cleanup), passing `--cal`, `--oracle`, `--videos`, `--extra` and an external `--out`. The external report.md, scores.json, lovo.json, timing.json, extra.json, switches.json and provenance.json retain full tables, seed ranges, frame evidence and hashes. Handoff (historical local evidence unavailable in this checkout); [results](../RESULTS.md).
