"""Demo path: video/webcam -> tracks, writes MOT txt, prints end-to-end FPS.

python scripts/run_tracker.py --source video.mp4 --weights weights/best.pt --show
"""
import argparse, sys, time
from pathlib import Path
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.track import Tracker
from primesol.reid import ReIDGallery


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0")
    p.add_argument("--weights", default="yolov8s.pt")
    p.add_argument("--tracker", default="configs/botsort_drone.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default=None)
    p.add_argument("--reid", action="store_true")
    p.add_argument("--out", default="runs/pred/out.txt")
    p.add_argument("--cols", type=int, choices=(6, 7, 9), default=6)
    p.add_argument("--show", action="store_true")
    a = p.parse_args()

    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    trk = Tracker(a.weights, a.tracker, a.conf, a.imgsz, a.device, ReIDGallery() if a.reid else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n, t0 = 0, time.perf_counter()
    with open(a.out, "w") as f:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            tracks = trk.update(frame)
            n += 1
            img_h, img_w = frame.shape[:2]
            for t in tracks:
                line = t.to_mot(img_w=img_w, img_h=img_h, cols=a.cols)
                if line is None:
                    continue
                f.write(line + "\n")
                if a.show:
                    x1, y1, x2, y2 = map(int, t.xyxy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID {t.track_id}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if a.show:
                fps = n / (time.perf_counter() - t0)
                cv2.putText(frame, f"{fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("PrimeSol", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    dt = time.perf_counter() - t0
    print(f"frames={n} time={dt:.1f}s end_to_end_fps={n / max(dt, 1e-9):.1f} -> {a.out}")


if __name__ == "__main__":
    main()
