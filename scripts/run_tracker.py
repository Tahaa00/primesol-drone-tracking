"""Track a video or webcam, write Fara detection.txt, and print end-to-end FPS.

python scripts/run_tracker.py --source video.mp4 --weights weights/best.pt --show
"""
import argparse, sys, time
from contextlib import ExitStack
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.track import Tracker
from primesol.reid import ReIDGallery
from primesol.result_format import open_result, result_path, write_result_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0")
    p.add_argument("--weights", default="yolov8s.pt")
    p.add_argument("--tracker", default="configs/botsort_drone.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None)
    p.add_argument("--reid", action="store_true")
    p.add_argument("--out", help="Result path (default: detection.txt beside the source video)")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    out = result_path(a.source, a.out)
    n = 0
    with open_result(out) as f, ExitStack() as resources:
        cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
        resources.callback(cap.release)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {a.source}")
        trk = Tracker(a.weights, a.tracker, a.conf, a.imgsz, a.device, ReIDGallery() if a.reid else None)
        t0 = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            got_frame = time.time()
            tracks = trk.update(frame)
            answer = time.time()
            n += 1
            img_h, img_w = frame.shape[:2]
            visible = [(t, line) for t in tracks if (line := t.to_mot(img_w=img_w, img_h=img_h))]
            write_result_frame(f, n, (line for _, line in visible), got_frame, answer)
            if a.show:
                for t, _ in visible:
                    x1, y1, x2, y2 = map(int, t.xyxy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID {t.track_id}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                fps = n / (time.perf_counter() - t0)
                cv2.putText(frame, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("PrimeSol", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    if not a.source.isdigit():
                        raise SystemExit("Video processing cancelled before EOF. The partial result was discarded.")
                    break
        if not n:
            raise ValueError("Source contained no decoded frames")
    dt = time.perf_counter() - t0
    print(f"frames={n} time={dt:.1f}s end_to_end_fps={n / max(dt, 1e-9):.1f} -> {out}")


if __name__ == "__main__":
    main()
