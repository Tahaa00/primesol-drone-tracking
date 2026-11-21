"""Capture train calibration box/score JSON for fit_score_calibration.py.

Run --hef on the Pi under its shared benchmark lock, and --onnx on a host.
Use the exact same training JPEGs on both; this script never reads GT labels.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from primesol.hailo_detect import HailoDetector, prepare_rgb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    backend=parser.add_mutually_exclusive_group(required=True)
    backend.add_argument('--hef',type=Path)
    backend.add_argument('--onnx',type=Path)
    parser.add_argument('--calib-dir',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    images=sorted(p for p in args.calib_dir.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg'} and not p.name.startswith('._'))
    if not images or len({p.name for p in images}) != len(images):
        raise ValueError('Need nonempty calibration images with unique names')
    cv2.setNumThreads(4)
    rows=[]
    def image(p):
        value=cv2.imread(str(p))
        if value is None or value.shape != (576,1024,3):
            raise ValueError('Require decoded 576x1024 training calibration images')
        return value
    if args.hef:
        with HailoDetector(args.hef,inflight=0) as detector:
            if detector.target != (1024,576):
                raise ValueError('Calibration capture requires the run1 rectangular HEF')
            for p in images:
                rows.append({'image':p.name,'detections':detector.detect(image(p),.05).tolist()})
    else:
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=4
        session=ort.InferenceSession(str(args.onnx),sess_options=options,providers=['CPUExecutionProvider'])
        for p in images:
            rgb=prepare_rgb(image(p),(1024,576))
            output=session.run(None,{session.get_inputs()[0].name:rgb.transpose(0,3,1,2).astype(np.float32)/255})[0][0].T
            if output.shape[1] != 5:
                raise ValueError('Require single-class run1 ONNX output')
            output=output[output[:,4]>=.05]
            boxes=output[:,:4].copy();boxes[:,:2]-=boxes[:,2:]/2;boxes[:,2:]+=boxes[:,:2]
            indices=np.asarray(cv2.dnn.NMSBoxes(np.column_stack((boxes[:,:2],boxes[:,2:]-boxes[:,:2])).tolist(),output[:,4].tolist(),.05,.6),dtype=int).reshape(-1)[:50]
            detections=np.column_stack((np.clip(boxes[indices],[0,0,0,0],[1024,576,1024,576]),output[indices,4]))
            rows.append({'image':p.name,'detections':detections.tolist()})
    args.out.write_text(json.dumps(rows)+'\n')
    print('Captured calibration images:',len(rows))


if __name__ == '__main__':
    main()
