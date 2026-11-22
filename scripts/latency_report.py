#!/usr/bin/env python3
"""Validate eight-column Fara results and report frame-weighted latency in ms."""
import argparse
import math
from pathlib import Path
import statistics


def percentile(values, q):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def summarize(pairs):
    delays = [(answer - got) * 1000 for got, answer in pairs]
    span = sum(b[0] - a[0] for a, b in zip(pairs, pairs[1:]))
    return dict(frames=len(pairs), p50_ms=statistics.median(delays),
                p95_ms=percentile(delays, .95), max_ms=max(delays),
                fps=(len(pairs) - 1) / span if span > 0 else None)


def read_frames(path):
    pairs = []
    previous = None
    with Path(path).open() as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = [float(v) for v in line.strip().split(',')]
            except ValueError as exc:
                raise ValueError(f'{path}:{line_no}: nonnumeric row') from exc
            if len(row) != 8 or not all(math.isfinite(v) for v in row):
                raise ValueError(f'{path}:{line_no}: expected eight finite columns')
            frame, identity, x, y, width, height, got, answer = row
            if frame != int(frame) or identity != int(identity) or got < 0 or answer < got:
                raise ValueError(f'{path}:{line_no}: invalid frame, ID or timestamp order')
            if (identity == -1 and any(v != 0 for v in (x, y, width, height))) or (
                    identity != -1 and (identity < 1 or min(width, height) <= 0)):
                raise ValueError(f'{path}:{line_no}: invalid box or empty-frame row')
            if frame == previous:
                if pairs[-1] != (got, answer):
                    raise ValueError(f'{path}:{line_no}: multiple timestamp pairs for frame {int(frame)}')
            else:
                if frame != len(pairs) + 1:
                    raise ValueError(f'{path}:{line_no}: frames must be contiguous from 1 in order')
                if pairs and got < pairs[-1][0]:
                    raise ValueError(f'{path}:{line_no}: receipt timestamps decreased')
                pairs.append((got, answer))
                previous = frame
    if not pairs:
        raise ValueError(f'{path}: empty result')
    return pairs


def report(paths):
    videos = [(str(p), read_frames(p)) for p in paths]
    pooled = [pair for _, pairs in videos for pair in pairs]
    total_intervals = sum(len(pairs) - 1 for _, pairs in videos)
    total_span = sum(pairs[-1][0] - pairs[0][0] for _, pairs in videos)
    result = [(name, summarize(pairs)) for name, pairs in videos]
    overall = summarize(pooled)
    overall['fps'] = total_intervals / total_span if total_span > 0 else None
    result.append(('POOLED', overall))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args(argv)
    try:
        rows = report(args.files)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print('video | frames | latency p50/p95/max ms | receipt FPS')
    for name, row in rows:
        fps = 'n/a' if row['fps'] is None else f"{row['fps']:.3f}"
        print(f"{name} | {row['frames']} | {row['p50_ms']:.3f}/{row['p95_ms']:.3f}/{row['max_ms']:.3f} | {fps}")
    return rows


if __name__ == '__main__':
    main()
