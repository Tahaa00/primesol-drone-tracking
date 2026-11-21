#!/usr/bin/env python3
"""Evaluate frozen Fara-val CNN thresholds on videos; never tune on practice GT."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.branchfilter import BranchFilter, FrameBuffer
from primesol.evaluation import discover_videos, load_mot


YOLO_GATE = 0.5  # Fixed design constant; never selected on practice videos.
CNN_MAX_BOXES = 20


def matched_predictions(boxes, truth, threshold=.5):
    """Maximum-cardinality IoU>=.5 assignment, then maximum summed IoU."""
    matched = np.zeros(len(boxes), bool)
    if not len(boxes) or not len(truth):
        return matched
    intersection = np.maximum(0, np.minimum(boxes[:,None,2:],truth[None,:,2:])
                              - np.maximum(boxes[:,None,:2],truth[None,:,:2])).prod(2)
    area_a = np.maximum(0, boxes[:,2:]-boxes[:,:2]).prod(1)
    area_b = np.maximum(0, truth[:,2:]-truth[:,:2]).prod(1)
    iou = intersection/np.maximum(1e-9,area_a[:,None]+area_b[None,:]-intersection)
    rows, cols = linear_sum_assignment(np.where(iou >= threshold,1-iou,1e6))
    matched[rows[iou[rows,cols] >= threshold]] = True
    return matched


def truth_by_frame(path):
    table = load_mot(path).reset_index()
    result = {}
    for frame, rows in table.groupby("FrameId"):
        xy = rows[["X","Y"]].to_numpy(float)
        result[int(frame)] = np.column_stack((xy,xy+rows[["Width","Height"]].to_numpy(float)))
    return result


def find_sequences(directory):
    directory = Path(directory)
    if directory.is_file():
        folder = directory.parent
        gt = next((p for p in (folder/"gt/gt.txt",folder/"gt.txt") if p.is_file()), None)
        return [(folder.name,directory,gt)]
    found = discover_videos(directory)
    if found:
        return found
    return [(name,video,gt) for name,video,gt in discover_videos(directory.parent)
            if video.parent == directory]


def load_filter(path, card_path=None, expected_frames=3):
    path = Path(path)
    if path.is_dir():
        path = path/"model.onnx"
    card = json.loads((Path(card_path) if card_path else path.parent/"model_card.json").read_text())
    if card.get("threshold_source") != "Fara val only":
        raise ValueError("Only thresholds selected on Fara val are allowed")
    if card.get("frames") != expected_frames:
        raise ValueError(f"Expected a --frames {expected_frames} trained model")
    hashes = card.get("onnx_sha256", {})
    if hashes and hashlib.sha256(path.read_bytes()).hexdigest() not in hashes.values():
        raise ValueError("ONNX does not match the supplied model card")
    threshold = float(card["threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid model-card threshold")
    return BranchFilter(path),threshold


def load_cache(path, metadata):
    if not path.is_file():
        return np.empty((0,6),np.float32),0,False
    with np.load(path,allow_pickle=False) as data:
        if json.loads(str(data["metadata"])) != metadata:
            return np.empty((0,6),np.float32),0,False
        return data["dets"],int(data["frames"]),bool(data["complete"])


def metric(count):
    if count["gt"] is None:
        return {**count,"recall":None,"precision":None,"f1":None}
    precision = count["tp"]/count["boxes"] if count["boxes"] else 0.0
    recall = count["tp"]/count["gt"] if count["gt"] else 0.0
    return {**count,"precision":precision,"recall":recall,
            "f1":2*precision*recall/(precision+recall) if precision+recall else 0.0}


def timing(values,patches):
    return {"cnn_ms_frame_mean":float(np.mean(values)) if values else 0.0,
            "cnn_ms_frame_p95":float(np.percentile(values,95)) if values else 0.0,
            "cnn_ms_patch":float(sum(values)/patches) if patches else None}


def evaluate(name, video, gt_path, args, filters, detector_factory, weights_hash):
    gt = truth_by_frame(gt_path) if gt_path and not args.no_gt else None
    if gt is None and not args.no_gt:
        raise ValueError(f"Missing GT for {name}; use --no-gt for timings only")
    stat = video.stat()
    metadata = {"video":video.name,"size":stat.st_size,"mtime_ns":stat.st_mtime_ns,
                "weights_sha256":weights_hash,"conf":.05,"imgsz":832,"class":0}
    cache_path = args.out/f"dets_{name}.npz"
    cached,cached_frames,complete = load_cache(cache_path,metadata)
    by_frame = {}
    for f in np.unique(cached[:,0]):
        by_frame[int(f)] = cached[cached[:,0] == f,1:]
    counts = {rule:{"boxes":0,"tp":0 if gt is not None else None,
                    "fp":0 if gt is not None else None,"gt":0 if gt is not None else None}
              for rule in ["A",*filters]}
    removed = {rule:{"fp_removed":0 if gt is not None else None,
                    "tp_lost":0 if gt is not None else None} for rule in filters}
    durations = {rule:[] for rule in filters}
    capped = {rule:0 for rule in filters}
    patch_counts = {rule:0 for rule in filters}
    scored = {rule:[] for rule in filters}
    new_dets = []
    buf = FrameBuffer()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video.name}")
    frame = 0
    reached_end = False
    try:
        while not args.max_frames or frame < args.max_frames:
            ok,image = cap.read()
            if not ok:
                reached_end = True
                break
            frame += 1
            buf.push(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
            if frame <= cached_frames:
                dets = by_frame.get(frame,np.empty((0,5),np.float32))
            else:
                result = detector_factory().predict(image,conf=.05,imgsz=832,device=args.device,
                                                    classes=[0],verbose=False)[0]
                dets = np.column_stack((result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()))
                if len(dets):
                    new_dets.append(np.column_stack((np.full(len(dets),frame),dets)))
            boxes = dets[:,:4]
            masks = {"A":dets[:,4] >= .1}
            cnn_scores = {}
            for rule,(runner,threshold) in filters.items():
                frames = buf.stack()
                if rule == "B1":
                    frames = [frames[-1]]*3
                gated = rule in ("G", "GG")
                needs_cnn = dets[:,4] < YOLO_GATE if gated else np.ones(len(boxes), bool)
                scores = np.full(len(boxes), np.nan, np.float32)
                scores[needs_cnn] = runner.score(frames,boxes[needs_cnn],conf=dets[needs_cnn,4],
                                                max_boxes=CNN_MAX_BOXES,
                                                align="global" if rule == "GG" else "local",
                                                prev_shift=None)
                cnn_scores[rule] = scores
                durations[rule].append(runner.last_ms)
                capped[rule] += int(runner.last_capped)
                patch_counts[rule] += int(np.isfinite(scores).sum())
                masks[rule] = (dets[:,4] >= .05) & (scores >= threshold)
                if gated:
                    masks[rule] |= dets[:,4] >= YOLO_GATE
            if len(dets):
                for rule in filters:
                    scored[rule].append(np.column_stack((np.full(len(dets),frame),dets,cnn_scores[rule])))
            truth = gt.get(frame,np.empty((0,4))) if gt is not None else None
            baseline_matches = None
            for rule,mask in masks.items():
                counts[rule]["boxes"] += int(mask.sum())
                if truth is not None:
                    matched = matched_predictions(boxes[mask],truth)
                    tp = int(matched.sum())
                    counts[rule]["tp"] += tp
                    counts[rule]["fp"] += int(mask.sum())-tp
                    counts[rule]["gt"] += len(truth)
                    if rule == "A":
                        baseline_matches = matched
            if truth is not None:
                # Removal/loss measures the exact baseline boxes, including duplicate FPs.
                for rule in filters:
                    dropped = ~masks[rule][masks["A"]]
                    removed[rule]["fp_removed"] += int((dropped & ~baseline_matches).sum())
                    removed[rule]["tp_lost"] += int((dropped & baseline_matches).sum())
            if frame % 50 == 0:
                print(f"{name}: {frame} frames",flush=True)
    finally:
        cap.release()
    cache_rows = np.concatenate([cached,*new_dets],axis=0) if new_dets else cached
    np.savez_compressed(cache_path,dets=cache_rows,frames=max(frame,cached_frames),
                        complete=bool(complete or reached_end),metadata=json.dumps(metadata))
    score_metadata = {"columns":["frame","x1","y1","x2","y2","yolo","cnn"],
                      "frame_base":1,"coordinates":"zero-based xyxy pixels",
                      "threshold_source":"Fara val only"}
    for rule,values in scored.items():
        prefix = {"B":"scored", "B1":"scored_1frame"}.get(rule, f"scored_{rule}")
        np.savez_compressed(args.out/f"{prefix}_{name}.npz",
                            boxes=np.concatenate(values).astype(np.float32) if values else np.empty((0,7),np.float32),
                            metadata=json.dumps({**score_metadata,"rule":rule,"max_boxes":CNN_MAX_BOXES,
                                                 "threshold":filters[rule][1],
                                                 "unscored":"NaN (cap or YOLO gate)"}))
    rows = []
    for rule,count in counts.items():
        row = {"video":name,"rule":rule,"frames":frame,**metric(count)}
        if rule in filters:
            row.update(timing(durations[rule],patch_counts[rule]))
            row.update(removed[rule])
            row["fp_removed_pct"] = 100*removed[rule]["fp_removed"]/counts["A"]["fp"] if counts["A"]["fp"] else None
            row["tp_lost_pct"] = 100*removed[rule]["tp_lost"]/counts["A"]["tp"] if counts["A"]["tp"] else None
            row["threshold"] = filters[rule][1]
            row["timing_patch_count"] = patch_counts[rule]
            row["cap_frames"] = capped[rule]
            row["cap_hit_pct"] = 100*capped[rule]/frame if frame else 0.0
        rows.append(row)
    return rows,durations,patch_counts


def aggregate_rows(rows, all_durations, filters):
    overall = []
    for rule in ["A",*filters]:
        source = [row for row in rows if row["rule"] == rule]
        count = {key:None if any(r[key] is None for r in source) else sum(r[key] for r in source)
                 for key in ("boxes","tp","fp","gt")}
        row = {"video":"OVERALL","rule":rule,"frames":sum(r["frames"] for r in source),**metric(count)}
        if rule in filters:
            patches = sum(r["timing_patch_count"] for r in source)
            row.update(timing(all_durations[rule],patches),timing_patch_count=patches,
                       threshold=filters[rule][1])
            fp_removed = None if count["gt"] is None else sum(r["fp_removed"] for r in source)
            tp_lost = None if count["gt"] is None else sum(r["tp_lost"] for r in source)
            row.update(fp_removed=fp_removed,tp_lost=tp_lost)
            baseline = overall[0]
            row["fp_removed_pct"] = 100*fp_removed/baseline["fp"] if baseline["fp"] else None
            row["tp_lost_pct"] = 100*tp_lost/baseline["tp"] if baseline["tp"] else None
            row["cap_frames"] = sum(r["cap_frames"] for r in source)
            row["cap_hit_pct"] = 100*row["cap_frames"]/row["frames"] if row["frames"] else 0.0
        overall.append(row)
    return overall


def markdown(rows):
    lines = ["| Video | Rule | Boxes | TP | FP | Recall | Precision | F1 | A FPs removed % | A TPs lost % | CNN ms/frame mean | p95 | ms/patch | Cap hit % frames |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):
        return "-" if v is None else str(v) if isinstance(v,int) else f"{v:.4f}"
    for row in rows:
        values = [row["video"],row["rule"]] + [fmt(row.get(key)) for key in
                  ("boxes","tp","fp","recall","precision","f1","fp_removed_pct","tp_lost_pct",
                   "cnn_ms_frame_mean","cnn_ms_frame_p95","cnn_ms_patch","cap_hit_pct")]
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos",type=Path,required=True,help="Collection, one sequence folder, or a video file")
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True,help="Three-frame ONNX or its output directory")
    parser.add_argument("--model-card",type=Path)
    parser.add_argument("--model-1",type=Path,help="Separately trained --frames 1 ONNX or output directory")
    parser.add_argument("--model-card-1",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--max-frames",type=int,default=0)
    parser.add_argument("--no-gt",action="store_true")
    parser.add_argument("--device",default="cpu",help="YOLO device; CNN always CPU")
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("max-frames must be >=0")
    cv2.setNumThreads(1)
    filters = {"B":load_filter(args.model,args.model_card,3)}
    filters.update(G=filters["B"], GG=filters["B"])
    if args.model_1:
        filters["B1"] = load_filter(args.model_1,args.model_card_1,1)
    args.out.mkdir(parents=True,exist_ok=True)
    sequences = find_sequences(args.videos)
    if not sequences:
        raise ValueError("No video sequences found")
    detector = None
    def detector_factory():
        nonlocal detector
        if detector is None:
            from ultralytics import YOLO
            detector = YOLO(str(args.weights))
        return detector
    weights_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    rows = []
    all_durations = {rule:[] for rule in filters}
    for name,video,gt in sequences:
        video_rows,durations,_ = evaluate(name,video,gt,args,filters,detector_factory,weights_hash)
        rows.extend(video_rows)
        for rule,values in durations.items():
            all_durations[rule].extend(values)
    overall = aggregate_rows(rows, all_durations, filters)
    hardware = platform.platform()
    header = (f"# CNN branch filter evaluation\n\nHardware: {hardware}; YOLO device: {args.device}; CNN: CPU.\n\n"
              "A: YOLO >=0.1. B: YOLO >=0.05 and three-frame CNN >= Fara-val threshold. "
              "G: keep YOLO >=0.5 directly; otherwise keep YOLO >=0.05 and CNN >= the same B threshold. "
              "CNN runs only on YOLO <0.5 boxes for G/GG. Gate 0.5 is a fixed design constant, "
              "not tuned on practice videos. GG: G with global alignment and prev_shift=None (zero shift, no correlation). "
              "B1: separately trained one-frame model, using its own Fara-val threshold.\n\n"
              "No thresholds or fused rules are chosen here. Removal/loss counts the exact baseline A boxes "
              "using A's Hungarian IoU>=0.5 labels; recall/precision/F1 are rematched for each rule. "
              "Timings include patches, alignment, inference and sigmoid on every decoded frame, including empty frames; "
              "ms/patch is total CNN time / actually scored boxes. All CNN rules cap at the top 20 "
              "eligible boxes by YOLO confidence; unscored CNN values are NaN and fail the CNN test. "
              "Cap hit % counts decoded frames with more than 20 CNN candidates (including empty frames in the denominator). "
              "No warmup excluded.\n\n")
    if not args.model_1:
        header += "One-frame ablation: not run (supply --model-1 trained with --frames 1).\n\n"
    header += "Thresholds: "+json.dumps({r:t for r,(_,t) in filters.items()})+"\n\n"
    table = markdown(rows+overall)
    (args.out/"results.md").write_text(header+table+"\n")
    (args.out/"results.json").write_text(json.dumps({"hardware":hardware,"yolo_device":args.device,
                                                   "cnn_device":"CPU","videos":rows,"overall":overall},indent=2,allow_nan=False)+"\n")
    print(table)


if __name__ == "__main__":
    main()
