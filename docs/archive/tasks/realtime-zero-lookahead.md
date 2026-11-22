# Strict causal realtime pipeline

Owner Taha; branch `agent/realtime-zero-lookahead`, base `e2b65f8`.
User-authorized scope: `src/primesol/skytrack.py`, `scripts/run_pipeline.py`,
`scripts/eval_idlayer.py`, new realtime evaluator/latency reporter/Pi measurement
script, realtime config, causality/latency tests, README and required team records,
`.agent/realtime_report.md`. No other owner's files changed.

Offline only: reproduce calibrated delayed combo; implement opt-in suppression
and immediate flushed output; verify immutable prefixes and write-before-read;
frame/seconds/motion grid with LOVO and Mac CPU timing; prepare Pi command.
Read-only source caches/videos/GT; no held-out evaluation, new dependency, model,
training, Pi run, commit or push. See `.agent/realtime_report.md` for measurements
and audit. Main already includes PR49 single-file output; deployed runtime and
launcher still require updating for realtime mode.
