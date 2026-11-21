"""Draw gt boxes on 4 frames where a drone is partly occluded -> strip.jpg.
usage: python make_strip.py RUN_DIR [frame frame frame frame]"""
import sys, os, csv, cv2, numpy as np
run = sys.argv[1]
gt = {}
for l in open(os.path.join(run, "gt.txt")):
    f, i, x, y, w, h = map(int, l.split(",")[:6]); gt[(f, i)] = (x, y, w, h)
rows = list(csv.DictReader(open(os.path.join(run, "gt_visibility.csv"))))
if len(sys.argv) > 2:
    sel = [(int(a), 1) for a in sys.argv[2:6]]
else:
    part = [(int(r["frame"]), int(r["id"])) for r in rows if .2 <= float(r["visible_frac"]) <= .8 and (int(r["frame"]), int(r["id"])) in gt]
    sel = [part[int(k)] for k in np.linspace(0, len(part) - 1, 4)] if len(part) >= 4 else part
sel = [s for s in sel if s in gt]
if not sel:
    sys.exit("no frames to draw: no gt box with visible_frac 0.2-0.8 (or given frames have no id 1 box)")
top, bot = [], []
for f, i in sel:
    im = cv2.imread(os.path.join(run, "images", "%06d.jpg" % f))
    x, y, w, h = gt[(f, i)]
    cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = max(0, min(1920 - 120, cx - 60)), max(0, min(1080 - 120, cy - 60))
    crop = im[y0:y0 + 120, x0:x0 + 120]
    bot.append(cv2.putText(cv2.resize(crop, (480, 480), interpolation=cv2.INTER_NEAREST), "f%d id%d" % (f, i), (8, 24), 0, .7, (255, 255, 255), 2))
    top.append(cv2.resize(im, (480, 270)))
cv2.imwrite(os.path.join(run, "strip.jpg"), np.vstack([np.hstack(top), np.hstack(bot)]))
print(sel)
