"""check_labels on a fake output dir."""
import cv2
import numpy as np

from synth import check_labels as cl


def _clip(root, name, rows, n=6):
    d = root / "clips" / name
    (d / "preview").mkdir(parents=True)
    vw = cv2.VideoWriter(str(d / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 36))
    for _ in range(n):
        vw.write(np.zeros((36, 64, 3), np.uint8))
    vw.release()
    cv2.imwrite(str(d / "preview" / "00001.jpg"), np.zeros((54, 96, 3), np.uint8))
    (d / "gt.txt").write_text("".join(f"{f},{i},{x},{y},{w},{h},1,1,1\n" for f, i, x, y, w, h in rows))


def test_ok_and_problem(tmp_path):
    _clip(tmp_path, "good", [(f, 1, 100, 100, 50, 40) for f in range(1, 7)])
    _clip(tmp_path, "bad", [(1, 1, 1900, 100, 50, 40)])  # box leaves the frame
    assert cl.check_clip(tmp_path / "clips" / "good")["problems"] == []
    assert cl.check_clip(tmp_path / "clips" / "bad")["problems"]
    assert cl.main([str(tmp_path)]) == 1
    assert (tmp_path / "labels_contact_sheet.jpg").exists()


def test_all_ok_exit_zero(tmp_path):
    _clip(tmp_path, "good", [(f, 1, 100, 100, 50, 40) for f in range(1, 7)])
    assert cl.main([str(tmp_path)]) == 0
