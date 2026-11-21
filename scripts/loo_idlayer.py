"""Leave-one-video-out check of the three SkyTracker knobs on cached detections.

Replay/scoring are shared with eval_idlayer; no detector or video decoding runs.
All grid scores stay in memory so selection and ablations never replay a pair.
"""
import argparse
from dataclasses import asdict
from itertools import product
import json
import math
from pathlib import Path
import platform
import statistics
import tempfile
import time

from eval_idlayer import TrackerConfig, load_cache, replay_cache
# These are exactly the scorer and discovery functions used by eval_idlayer.
from primesol.evaluation import discover_videos, mot_accumulator, score_sequences


KNOBS = ("detection_iou_gate", "process_noise_boxes_s", "lost_growth_boxes_s")
AXES = ((0.3, 0.4, 0.5, 0.6, 0.7, 1.0), (6, 12, 24, 48), (0.9, 1.5, 3, 6))
FINAL = (0.5, 24, 3)
UNTUNED = (1.0, 6, 0.9)


def knobs(config):
    return "/".join(f"{v:g}" for v in config)


def distance(config):
    """Squared Euclidean distance in grid-index units (equal knob weighting)."""
    return sum((axis.index(value) - axis.index(final)) ** 2
               for axis, value, final in zip(AXES, config, FINAL))


def mean_score(results, config, names, metric):
    return statistics.mean(results[config][name][metric] for name in names)


def ranking(results, names):
    # Final tuple gives reproducible ordering if all requested tie-breaks tie.
    return sorted(results, key=lambda c: (
        -mean_score(results, c, names, "idf1"),
        sum(results[c][name]["num_switches"] for name in names), distance(c), c))


def metric_cell(row):
    return (f'{row["idf1"]:.6f} / {row["num_switches"]} / '
            f'{row["predicted_ids"]} / {row["mota"]:.6f}')


def report(results, names, elapsed, frames):
    ordered = ranking(results, names)
    best = ordered[0]
    top = [mean_score(results, c, names, "idf1") for c in ordered[:10]]
    final_mean = mean_score(results, FINAL, names, "idf1")
    idf1_rank = 1 + sum(mean_score(results, c, names, "idf1") > final_mean for c in ordered)
    hardware = f"{platform.system()} {platform.release()} {platform.machine()} CPU"
    lines = ["# ID-layer leave-one-video-out check", "",
             f"Hardware: {hardware}; Python {platform.python_version()}.", "",
             f"Runtime: {elapsed:.3f} s; {len(results)} configurations × {len(names)} videos = "
             f"{len(results) * len(names)} replays; {frames} source frames per configuration.", "",
             "Cached detections/transforms only; no inference or stabilization. Runtime includes "
             "cache I/O, tracker replay, temporary MOT writing and scoring; end-to-end FPS and mAP@50 are not measured.", "",
             "Knob order: detection_iou_gate / process_noise_boxes_s / lost_growth_boxes_s. "
             f"Final: {knobs(FINAL)}; untuned: {knobs(UNTUNED)}. All other knobs use TrackerConfig defaults.", "",
             "Grid: IoU {0.3,0.4,0.5,0.6,0.7,1.0} × process noise {6,12,24,48} × lost growth {0.9,1.5,3,6}.", "",
             "Selection uses unrounded, equal-video mean IDF1 on training videos only; ties use "
             "fewer summed IDSW, then shortest Euclidean distance to final in grid-index units, "
             "then lexicographic knob order. Metrics use the existing primesol.evaluation scorer at IoU 0.5.", "",
             "## Leave-one-video-out", "",
             "Each metric cell is IDF1 / IDSW / predIDs / MOTA. Mean rows average each column "
             "equally over videos; they are not pooled MOT scores.", "",
             "| Held-out video | Chosen knobs | Training mean IDF1 | Held-out chosen | Shared final | Untuned |",
             "|---|---|---:|---|---|---|"]
    held_rows = []
    for held in names:
        training = [name for name in names if name != held]
        chosen = ranking(results, training)[0]
        row = results[chosen][held]
        held_rows.append(row)
        lines.append(f"| {held} | {knobs(chosen)} | "
                     f"{mean_score(results, chosen, training, 'idf1'):.6f} | {metric_cell(row)} | "
                     f"{metric_cell(results[FINAL][held])} | {metric_cell(results[UNTUNED][held])} |")
    def average_cell(rows):
        return " / ".join(f"{statistics.mean(r[k] for r in rows):.6f}"
                          for k in ("idf1", "num_switches", "predicted_ids", "mota"))
    lines += [f"| Mean | — | — | {average_cell(held_rows)} | "
              f"{average_cell([results[FINAL][n] for n in names])} | "
              f"{average_cell([results[UNTUNED][n] for n in names])} |", "",
              "## All-video grid and flatness", "",
              f"Best config: **{knobs(best)}**, mean IDF1 **{mean_score(results, best, names, 'idf1'):.6f}**, "
              f"total IDSW {sum(results[best][n]['num_switches'] for n in names)}. "
              f"Is the selected best the final config? **{'yes' if best == FINAL else 'no'}**.", "",
              f"Final mean IDF1: **{final_mean:.6f}**; rank with all tie-breaks: "
              f"**{ordered.index(FINAL) + 1}/{len(ordered)}**; IDF1-only competition rank: **{idf1_rank}/{len(ordered)}**.", "",
              f"Top-10 mean IDF1 range: **{min(top):.6f}–{max(top):.6f}** "
              f"(spread **{max(top) - min(top):.6f}**).", "",
              "| Rank | Knobs | Mean IDF1 | Total IDSW |",
              "|---:|---|---:|---:|"]
    for i, config in enumerate(ordered[:10], 1):
        lines.append(f"| {i} | {knobs(config)} | {mean_score(results, config, names, 'idf1'):.6f} | "
                     f"{sum(results[config][n]['num_switches'] for n in names)} |")
    lines += ["", "## Single-knob ablations", "",
              "Reset one knob to its untuned value, with the other two at final. "
              "Cells are IDF1 / IDSW / predIDs; mean counts are arithmetic means, not totals.", "",
              "| Variant | Knobs | " + " | ".join(names) + " | Mean |",
              "|---|---|" + "---|" * (len(names) + 1)]
    variants = [("Final", FINAL), ("Untuned", UNTUNED)]
    for i, name in enumerate(KNOBS):
        config = list(FINAL)
        config[i] = UNTUNED[i]
        variants.append((f"Reset {name}", tuple(config)))
    for label, config in variants:
        cells = [f"{results[config][n]['idf1']:.6f} / {results[config][n]['num_switches']} / "
                 f"{results[config][n]['predicted_ids']}" for n in names]
        mean = " / ".join(f"{mean_score(results, config, names, k):.6f}"
                          for k in ("idf1", "num_switches", "predicted_ids"))
        lines.append(f"| {label} | {knobs(config)} | " + " | ".join(cells) + f" | {mean} |")
    lines += ["", "## Interpretation limits", "",
              "Only three practice videos are available. The final config and grid were already informed "
              "by these videos; LOO refits grid selection but cannot undo that prior exposure. "
              "Closeness-to-final tie-breaking also encodes this prior. This is a sensitivity/overfitting "
              "check, not independent validation. Untuned resets only the three knobs on the current "
              "tracker, not an older implementation. Single-knob effects can interact.", "",
              "Other configuration defaults (reproducibility):", "", "```json",
              json.dumps({k: v for k, v in asdict(TrackerConfig()).items() if k not in KNOBS}, indent=2),
              "```", ""]
    return "\n".join(lines)


def run(args):
    start = time.perf_counter()
    sequences = discover_videos(args.videos)
    if len(sequences) != 3 or any(gt is None for _, _, gt in sequences):
        raise ValueError("Require exactly three labelled video sequences")
    cache_dir = Path(args.cache_dir)
    # Preflight all caches before starting the sweep; replay_cache owns validation.
    frames = sum(int(load_cache(cache_dir / f"{name}.npz")["n_frames"])
                 for name, _, _ in sequences)
    names = [name for name, _, _ in sequences]
    results = {}
    with tempfile.TemporaryDirectory(prefix="loo-idlayer-") as temporary:
        prediction = Path(temporary) / "prediction.txt"
        for index, config in enumerate(product(*AXES), 1):
            cfg = TrackerConfig(**dict(zip(KNOBS, config)))
            rows = {}
            for name, _, gt in sequences:
                row, _, _ = replay_cache(cache_dir / f"{name}.npz", prediction, cfg)
                score = score_sequences([mot_accumulator(gt, prediction)], [name])[name]
                if any(score[k] is None or not math.isfinite(score[k])
                       for k in ("idf1", "mota", "num_switches")):
                    raise ValueError(f"Undefined metrics for {name}, {knobs(config)}")
                rows[name] = {**score, "predicted_ids": row["predicted_ids"]}
            results[config] = rows
            if index == 1 or index % 8 == 0 or index == math.prod(map(len, AXES)):
                print(f"{index}/{math.prod(map(len, AXES))} configs; "
                      f"{time.perf_counter() - start:.1f} s elapsed", flush=True)
    elapsed = time.perf_counter() - start
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report(results, names, elapsed, frames))
    print(f"Wrote {out} ({elapsed:.3f} s)")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--videos", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
