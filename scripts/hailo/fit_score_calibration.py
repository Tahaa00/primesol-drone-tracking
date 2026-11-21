"""Fit HEF -> ONNX scores from box-matched training calibration predictions.

Both JSON inputs are lists of {image: name, detections: [[x1,y1,x2,y2,score,...]]}.
Use identical RGB geometry, NMS .05/.6/max50 and images on both devices. No GT is
read. Match one-to-one at IoU >= .5 before fitting a positive-slope logit sigmoid.
The caller must supply training-calibration predictions, never practice labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.special import expit, logit


def fit(hef_rows, onnx_rows):
    onnx = {r['image']: r['detections'] for r in onnx_rows}
    if len(onnx) != len(onnx_rows) or len({r['image'] for r in hef_rows}) != len(hef_rows):
        raise ValueError('Duplicate image names')
    if {r['image'] for r in hef_rows} != set(onnx):
        raise ValueError('Calibration image sets differ')
    pairs = []
    for row in hef_rows:
        a = np.asarray(row['detections'], dtype=float)[:, :5] if row['detections'] else np.empty((0,5))
        b = np.asarray(onnx[row['image']], dtype=float).reshape(-1, 5)
        if not len(a) or not len(b):
            continue
        inter = np.maximum(0, np.minimum(a[:,None,2:4],b[None,:,2:4])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
        union = np.maximum(0,a[:,2:4]-a[:,:2]).prod(1)[:,None]+np.maximum(0,b[:,2:4]-b[:,:2]).prod(1)[None,:]-inter
        iou = inter / np.maximum(union,1e-12)
        i,j = linear_sum_assignment(-(iou >= .5).astype(float)*10000-iou)
        pairs.extend((float(a[x,4]),float(b[y,4])) for x,y in zip(i,j) if iou[x,y] >= .5)
    pairs = np.asarray(pairs)
    if len(pairs) < 10 or not np.isfinite(pairs).all() or np.any((pairs < 0) | (pairs > 1)):
        raise ValueError('Need at least ten finite score pairs within [0,1]')
    x = logit(np.clip(pairs[:,0],1e-7,1-1e-7))
    result = least_squares(lambda p: expit(p[0]*x+p[1])-pairs[:,1], [1,0], bounds=([1e-6,-50],[50,50]))
    if not result.success:
        raise ValueError('Score fit did not converge')
    return {'version':1,'method':'logistic_logit','a':float(result.x[0]),'b':float(result.x[1]),
            'calibration_images':len(hef_rows),'matched_pairs':len(pairs),'fit_mae':float(np.abs(result.fun).mean()),
            'fit_data':'train calibration images; box IoU >=0.5, no GT'}, pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hef-predictions',type=Path,required=True)
    parser.add_argument('--onnx-predictions',type=Path,required=True)
    parser.add_argument('--hef',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    config,_=fit(json.loads(args.hef_predictions.read_text()),json.loads(args.onnx_predictions.read_text()))
    with args.hef.open('rb') as source:
        config['hef_sha256']=hashlib.file_digest(source,'sha256').hexdigest()
    config['prediction_sha256']={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in [('hef',args.hef_predictions),('onnx',args.onnx_predictions)]}
    args.out.write_text(json.dumps(config,indent=2)+'\n')
    print(json.dumps(config,indent=2))


if __name__ == '__main__':
    main()
