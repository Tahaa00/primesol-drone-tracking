"""synthue.post with a fake Unreal render dir (injected ID reader, no OpenEXR/Unreal)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from synthue import post
from synthue.plan import make_plan
from synthue.post import decode_coverage, finish_clip, murmur3_32, ue_id

SHOT = Path(__file__).resolve().parents[1] / "synth3d" / "shots" / "crossing.yaml"
W, H, N = 320, 180, 4
BOX1 = (40, 30, 20, 12)  # left, top, width, height of drone 1 in the fake ID pass


def render_dir(tmp_path, first=0, exr=True):
    root = tmp_path / "render"
    (root / "rgb").mkdir(parents=True)
    (root / "objectid").mkdir()
    for i in range(N):
        cv2.imwrite(str(root / "rgb" / f"{i + first:04d}.png"), np.full((H, W, 3), 90, np.uint8))
        if exr:
            (root / "objectid" / f"{i + first:04d}.exr").write_bytes(b"fake")
    return root


def fake_reader(path):
    ids = np.zeros((H, W), np.uint32)
    cov = np.zeros((H, W), np.float32)
    left, top, w, h = BOX1
    ids[top:top + h, left:left + w] = ue_id("drone_1")
    cov[top:top + h, left:left + w] = 1.0
    # Drone 2: half-covered pixels only (below the 0.5 threshold) -> no label.
    ids[100:110, 100:110] = ue_id("drone_2")
    cov[100:110, 100:110] = .4
    return [(ids, cov)], {"drone_1": f"{ue_id('drone_1'):08x}", "drone_2": f"{ue_id('drone_2'):08x}"}


@pytest.fixture
def plan(tmp_path):
    return make_plan(SHOT, tmp_path / "plan", frames=N, res=f"{W}x{H}")


def test_murmur_known_vectors():
    assert murmur3_32(b"") == 0
    assert murmur3_32(b"test") == 0xBA6BD213
    assert murmur3_32(b"Hello, world!") == 0xC0363E43


def test_decode_coverage_sums_layers():
    ids = np.full((2, 2), ue_id("drone_1"), np.uint32)
    planes = [(ids, np.full((2, 2), .3, np.float32)), (ids, np.full((2, 2), .4, np.float32))]
    cover = decode_coverage(planes, {}, [1, 2])
    assert cover[1] == pytest.approx(np.full((2, 2), .7)) and 2 not in cover


@pytest.mark.parametrize("first", [0, 1])
def test_finish_clip_boxes_from_ids(tmp_path, plan, first):
    out = tmp_path / "out" / "clips" / "shot"
    cond = finish_clip(render_dir(tmp_path, first), plan, out, reader=fake_reader, encode=False)
    rows = [line.split(",") for line in (out / "gt.txt").read_text().splitlines()]
    assert len(rows) == N and all(r[1] == "1" and r[6:] == ["1", "1", "1"] for r in rows)
    assert [int(v) for v in rows[0][:6]] == [1, 1, *BOX1]
    assert [int(r[0]) for r in rows] == [1, 2, 3, 4]
    assert cond["labels_source"] == "objectid"
    assert (out / "frames" / "000004.jpg").is_file()
    assert (tmp_path / "out" / "yolo" / "data.yaml").is_file()
    yolo = (tmp_path / "out" / "yolo" / "labels" / "shot_00001.txt").read_text().split()
    assert yolo[0] == "0" and float(yolo[3]) == pytest.approx(BOX1[2] / W, abs=1e-5)
    vis = (out / "visibility.csv").read_text().splitlines()
    assert vis[0] == "frame,id,visible_frac,in_frame_frac" and len(vis) == 1 + 2 * N
    assert all(0 <= float(v.split(",")[2]) <= 1 for v in vis[1:])
    assert json.loads((out / "conditions.json").read_text())["labels_source"] == "objectid"


def test_projection_fallback_without_exr(tmp_path, plan):
    out = tmp_path / "clip"
    cond = finish_clip(render_dir(tmp_path, exr=False), plan, out, encode=False)
    assert cond["labels_source"] == "projection"
    boxes = (out / "gt.txt").read_text().splitlines()
    assert boxes and all(0 <= int(b.split(",")[2]) < W for b in boxes)


@pytest.mark.skipif(post.OpenEXR is None, reason="OpenEXR not installed")
def test_real_exr_round_trip(tmp_path):
    ids, cov = fake_reader(None)[0][0]
    zero = np.zeros((H, W), np.float32)
    channels = {"ActorHitProxyMask00.R": ids.view(np.float32), "ActorHitProxyMask00.G": cov,
                "ActorHitProxyMask00.B": zero, "ActorHitProxyMask00.A": zero}
    header = {"compression": post.OpenEXR.ZIP_COMPRESSION, "type": post.OpenEXR.scanlineimage,
              "cryptomatte/abc1234/manifest": json.dumps({"drone_1": f"{ue_id('drone_1'):08x}"})}
    path = tmp_path / "0001.exr"
    with post.OpenEXR.File(header, channels) as exr:
        exr.write(str(path))
    planes, manifest = post.read_id_exr(path)
    assert manifest == {"drone_1": f"{ue_id('drone_1'):08x}"}
    assert (decode_coverage(planes, manifest, [1])[1] >= .5).sum() == BOX1[2] * BOX1[3]
