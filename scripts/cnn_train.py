#!/usr/bin/env python3
"""Train on mined Fara patches, choose threshold on Fara val, export static ONNX."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.cnn_model import DroneCNN


def auc_score(y, score):
    """Mann-Whitney AUC with average ranks for ties; no sklearn dependency."""
    positive = y == 1
    npos, nneg = int(positive.sum()), int((~positive).sum())
    if not npos or not nneg:
        return None
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_score)) + 1]
    ends = np.r_[starts[1:], len(score)]
    ranks = np.empty(len(score), float)
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + 1 + end) / 2
    return float((ranks[positive].sum() - npos*(npos+1)/2) / (npos*nneg))


def recall_threshold(y, score, recall=.98):
    positive = np.sort(np.asarray(score)[np.asarray(y) == 1])
    if not len(positive):
        raise ValueError("Val must contain positive boxes to choose a recall threshold")
    # Inclusive >= threshold: at most floor((1-recall)*N) positives are dropped.
    allowed_lost = len(positive) - math.ceil(recall * len(positive))
    return float(positive[max(0, allowed_lost)])


def metric_row(y, score, threshold):
    y, score = np.asarray(y), np.asarray(score)
    keep = score >= threshold
    tp = int(((y == 1) & keep).sum())
    fp = int(((y == 0) & keep).sum())
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    return {"patches": len(y), "positives": npos, "negatives": nneg,
            "auc": auc_score(y, score), "recall": tp/npos if npos else None,
            "precision": tp/(tp+fp) if tp+fp else 0.0,
            "negatives_rejected_pct": 100*int(((y == 0) & ~keep).sum())/nneg if nneg else None}


def validation_metrics(data, score, score_margin=0.0):
    threshold = max(0.0, recall_threshold(data["y"], score) - score_margin)
    result = {"threshold": threshold, **metric_row(data["y"], score, threshold)}
    result["by_neg_type"] = {}
    for kind in sorted(set(data["neg_type"])):
        subset = data["neg_type"] == kind
        result["by_neg_type"][str(kind)] = metric_row(data["y"][subset], score[subset], threshold)
    result["by_is_seq"] = {}
    for flag in (False, True):
        subset = data["is_seq"] == flag
        result["by_is_seq"][str(flag).lower()] = metric_row(data["y"][subset], score[subset], threshold)
    return result


class Patches(Dataset):
    def __init__(self, data, frames=3, augment=False, seed=0):
        self.data, self.frames, self.augment = data, frames, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.data["y"])

    def __getitem__(self, index):
        patch = self.data["X"][index]
        rng = self.rng
        if self.augment:
            if rng.random() < .5:
                patch = patch[:, ::-1]
            if rng.random() < .5:
                patch = patch[::-1]
            patch = np.rot90(patch, int(rng.integers(4)))
            patch = patch.astype(np.float32)
            # Shared photometric transforms across time avoid synthetic flicker.
            patch = patch * rng.uniform(.8, 1.2) + rng.uniform(-.2, .2) * 255
            if rng.random() < .2:
                patch = cv2.GaussianBlur(patch, (3,3), float(rng.uniform(.3,1.0)))
            if rng.random() < .3:
                patch += rng.normal(0, rng.uniform(.5,3), (64,64,1)).astype(np.float32)
            patch = np.clip(patch, 0, 255).astype(np.uint8)
            # Mix repeated-frame examples into temporal training as a single-image fallback.
            if rng.random() < .2:
                patch = np.repeat(patch[:, :, 2:3], 3, axis=2)
        if self.frames == 1:
            patch = np.repeat(patch[:, :, 2:3], 3, axis=2)
        return torch.from_numpy(np.ascontiguousarray(patch.transpose(2,0,1))), float(self.data["y"][index])


def load_patches(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key:archive[key] for key in ("X","y","is_seq","group","size","neg_type")}
    if data["X"].dtype != np.uint8 or data["X"].shape != (len(data["y"]),64,64,3):
        raise ValueError("Expected uint8 NHWC 64x64x3 patches")
    if not np.isin(data["y"], [0,1]).all() or len(set(data["y"])) != 2:
        raise ValueError("Each split must contain both classes")
    return data


def choose_device(requested):
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def predict(model, loader, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for x, _ in loader:
            scores.append(model(x.to(device, dtype=torch.float32)).sigmoid().cpu().numpy().reshape(-1))
    return np.concatenate(scores)


def validate_export_scores(model, loader, exported_scores, training_scores):
    """Guard export fidelity against the same checkpoint's CPU float32 scores.

    Training-device scores can differ numerically from CPU inference; record
    that drift separately while keeping the strict 1e-4 CPU export safeguard.
    This only evaluates the already selected checkpoint, never reselects it.
    """
    reference = predict(model.to("cpu"), loader, "cpu")
    exported_scores = np.asarray(exported_scores).reshape(-1)
    training_scores = np.asarray(training_scores).reshape(-1)
    if not len(reference) or exported_scores.shape != reference.shape or training_scores.shape != reference.shape:
        raise ValueError("Export validation scores must match the nonempty CPU reference")
    if not all(np.isfinite(scores).all() for scores in (reference, exported_scores, training_scores)):
        raise ValueError("Export validation requires finite scores")
    export_error = float(np.max(np.abs(exported_scores-reference)))
    training_cpu_drift = float(np.max(np.abs(training_scores-reference)))
    if export_error > 1e-4:
        raise ValueError(f"ONNX validation-score mismatch against CPU reference: {export_error}")
    return export_error, training_cpu_drift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Directory containing train.npz and val.npz; defaults to --out")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=[1,3], default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("epochs and batch must be positive")
    args.data = args.data or args.out
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = choose_device(args.device)
    train, val = load_patches(args.data/"train.npz"), load_patches(args.data/"val.npz")
    if set(train["group"]) & set(val["group"]):
        raise ValueError("Recording leakage: train and val groups overlap")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(Patches(train,args.frames,True,args.seed), batch_size=args.batch,
                              shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(Patches(val,args.frames), batch_size=args.batch, shuffle=False, num_workers=0)
    model = DroneCNN().to(device)
    pos_weight = float((train["y"] == 0).sum() / (train["y"] == 1).sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best = (-1.0,-1.0)
    history = []
    start = time.perf_counter()
    best_metrics = None
    best_scores = None
    for epoch in range(1,args.epochs+1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, dtype=torch.float32)
            y = y.to(device, dtype=torch.float32).reshape(-1,1)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(y)
        scheduler.step()
        scores = predict(model,val_loader,device)
        metrics = validation_metrics(val,scores)
        selection = (metrics["negatives_rejected_pct"], metrics["auc"])
        history.append({"epoch":epoch,"loss":total_loss/len(train["y"]), **metrics})
        if selection > best:
            best, best_metrics, best_scores = selection, metrics, scores.copy()
            torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        "frames":args.frames,"epoch":epoch,"seed":args.seed}, args.out/"best.pt")
        print(f"epoch {epoch}/{args.epochs} loss={total_loss/len(train['y']):.5f} "
              f"AUC={metrics['auc']:.5f} recall={metrics['recall']:.5f} "
              f"precision={metrics['precision']:.5f} threshold={metrics['threshold']:.8f} "
              f"neg_rejected={metrics['negatives_rejected_pct']:.2f}%",flush=True)
    checkpoint = torch.load(args.out/"best.pt",map_location="cpu",weights_only=True)
    model = DroneCNN().eval()
    model.load_state_dict(checkpoint["state_dict"])
    import onnx
    onnx_hashes = {}
    for batch, name in ((1,"model.onnx"),(16,"model_batch16.onnx")):
        torch.onnx.export(model,torch.zeros(batch,3,64,64),str(args.out/name),
                          input_names=["patches"],output_names=["logit"],opset_version=11,
                          dynamic_axes=None,dynamo=False)
        exported = onnx.load(str(args.out/name))
        onnx.checker.check_model(exported)
        onnx_hashes[name] = hashlib.sha256((args.out/name).read_bytes()).hexdigest()
    # Select the final operating point from exported CPU scores on Fara VAL.
    # This also checks that the export preserves the trained model's predictions.
    net = cv2.dnn.readNetFromONNX(str(args.out/"model.onnx"))
    exported_scores = []
    for x, _ in val_loader:
        net.setInput(x.numpy().astype(np.float32))
        logits = net.forward().reshape(-1)
        exported_scores.append(1/(1+np.exp(-np.clip(logits,-80,80))))
    exported_scores = np.concatenate(exported_scores)
    export_max_error, training_cpu_drift = validate_export_scores(model, val_loader, exported_scores, best_scores)
    best_scores = exported_scores
    score_margin = max(export_max_error, 4 * float(np.finfo(np.float32).eps))
    best_metrics = validation_metrics(val,best_scores,score_margin)
    # Exactly balanced TRAIN-only calibration; replacement is explicit for small smokes.
    rng = np.random.default_rng(args.seed)
    indices = []
    replacements = {}
    for label in (0,1):
        pool = np.flatnonzero(train["y"] == label)
        replacements[str(label)] = len(pool) < 250
        indices.extend(rng.choice(pool,250,replace=len(pool)<250).tolist())
    rng.shuffle(indices)
    calibration = train["X"][indices].copy()
    if args.frames == 1:
        calibration[:] = calibration[:,:,:,2:3]
    np.save(args.out/"calib_500.npy",calibration)
    np.savez_compressed(args.out/"val_scores.npz",y=val["y"],cnn=best_scores,
                        is_seq=val["is_seq"],neg_type=val["neg_type"],group=val["group"])
    card = {"architecture":"16-16-pool-32-32-pool-64-64-pool-GAP-Linear(64,1)",
            "input":"NCHW float32 0..255; channels t-2,t-1,t; normalization inside model",
            "output":"one logit per input; sigmoid is the drone confidence",
            "frames":args.frames,"single_frame_inference":"repeat current frame in all three channels" if args.frames == 1 else None,
            "onnx_opset":11,"static_shapes":[[1,3,64,64],[16,3,64,64]],
            "onnx_sha256":onnx_hashes,"val_score_backend":"OpenCV DNN CPU ONNX",
            "export_max_score_error":export_max_error,
            "export_reference_backend":"PyTorch CPU float32 selected checkpoint",
            "training_cpu_max_score_drift":training_cpu_drift,
            "threshold_numerical_margin":score_margin,
            "threshold":best_metrics["threshold"],"threshold_source":"Fara val only",
            "target_recall":.98,"metrics":best_metrics,"best_epoch":checkpoint["epoch"],
            "selection":"maximum val negative rejection at >=98% positive recall; tie-break AUC",
            "seed":args.seed,"epochs":args.epochs,"batch":args.batch,"pos_weight":pos_weight,
            "device":device,"hardware":platform.platform(),"seconds":time.perf_counter()-start,
            "parameters":sum(p.numel() for p in model.parameters()),
            "calibration":{"source":"train only","shape":[500,64,64,3],"dtype":"uint8",
                           "positives":250,"negatives":250,"replacement_by_label":replacements},
            "hailo":"Compilation and quantized recall are not verified; use x86 Linux DFC later",
            "history":history}
    (args.out/"model_card.json").write_text(json.dumps(card,indent=2,allow_nan=False)+"\n")
    print("best validation: "+json.dumps(best_metrics,allow_nan=False),flush=True)
    print(f"Saved best.pt, model.onnx, model_batch16.onnx, model_card.json, calib_500.npy; seconds={card['seconds']:.1f}")


if __name__ == "__main__":
    main()
