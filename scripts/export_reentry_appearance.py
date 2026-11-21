"""Export frozen DINOv2-small for OpenCV 4.10 CPU; never trains a model.

Export dependencies: torch, transformers, onnx. Runtime: OpenCV + NumPy only.
DINOv2 code/weights: Apache-2.0, https://github.com/facebookresearch/dinov2/blob/main/LICENSE
Use --checkpoint with a downloaded immutable Hugging Face snapshot directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import types

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from primesol.appearance import appearance_blob


def main():
    import onnx
    import torch
    from transformers import AutoModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--input-size', type=int, default=224, choices=[112, 126, 224])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    model = AutoModel.from_pretrained(args.checkpoint, local_files_only=True,
                                     attn_implementation='eager').cpu().float().eval()
    # Static deployment graph: precompute the exact selected-size positional interpolation.
    with torch.inference_mode():
        position = model.embeddings.interpolate_pos_encoding(torch.zeros(1, 1 + (args.input_size // 14)**2, 384), args.input_size, args.input_size).clone()
    model.embeddings.interpolate_pos_encoding = types.MethodType(
        lambda self, embeddings, height, width: position, model.embeddings)

    class CLS(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, pixels):
            return self.encoder(pixels).last_hidden_state[:, 0]

    wrapper = CLS(model).eval()
    rng = np.random.default_rng(20261121)
    images = [rng.integers(0, 256, (240, 320, 3), np.uint8) for _ in range(4)]
    blobs = [appearance_blob(im, [40, 50, 130, 120], args.input_size) for im in images]
    path = args.out / f'dinov2_small_{args.input_size}.onnx'
    with torch.inference_mode():
        torch.onnx.export(wrapper, torch.from_numpy(blobs[0]), str(path), opset_version=14,
                          input_names=['pixels'], output_names=['cls'], dynamo=False)
    onnx.checker.check_model(str(path))
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    errors, times = [], []
    for blob in blobs:
        with torch.inference_mode():
            ref = wrapper(torch.from_numpy(blob)).numpy()
        net.setInput(blob)
        start = time.perf_counter()
        actual = net.forward()
        times.append((time.perf_counter() - start) * 1000)
        errors.append(float(np.max(np.abs(actual - ref))))
    for _ in range(20):
        net.setInput(blobs[0])
        start = time.perf_counter()
        net.forward()
        times.append((time.perf_counter() - start) * 1000)
    torch_times = []
    with torch.inference_mode():
        for i in range(24):
            start = time.perf_counter()
            wrapper(torch.from_numpy(blobs[0]))
            if i >= 4:
                torch_times.append((time.perf_counter() - start) * 1000)
    profile_ticks, layer_ticks = net.getPerfProfile()
    layer_ms = {}
    for name, ticks in zip(net.getLayerNames(), layer_ticks):
        kind = net.getLayer(net.getLayerId(name)).type
        layer_ms[kind] = layer_ms.get(kind, 0.) + float(ticks) * 1000 / cv2.getTickFrequency()
    report = dict(checkpoint_revision=Path(args.checkpoint).name, input=[1,3,args.input_size,args.input_size],
                  opencv=cv2.__version__, torch=torch.__version__, threads=args.threads,
                  license='Apache-2.0', profile_layer_ms=layer_ms, max_abs_errors=errors, tolerance=1e-3,
                  mean_forward_ms=float(np.mean(times[4:])), torch_forward_ms=float(np.mean(torch_times)),
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (args.out / f'export_check_{args.input_size}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if max(errors) > 1e-3:
        raise RuntimeError('OpenCV/torch mismatch exceeds 1e-3')


if __name__ == '__main__':
    main()
