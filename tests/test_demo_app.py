"""Tests for the PrimeSol Raspberry Pi local web demo app."""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo_app import pi, results, server


def _make_synthetic_video(path: Path, frames: int = 10) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (320, 240),
    )
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.full((240, 320, 3), 90, np.uint8))
    writer.release()
    return path


@pytest.fixture()
def isolated_server(tmp_path, monkeypatch):
    runs_dir = tmp_path / "demo_app_runs"
    monkeypatch.setattr(server, "RUNS_DIR", runs_dir)
    monkeypatch.delenv("PRIMESOL_DEMO_RUNS_DIR", raising=False)
    with server._jobs_lock:
        server._jobs.clear()
        server._active_job_id = None
    yield runs_dir
    with server._jobs_lock:
        server._jobs.clear()
        server._active_job_id = None


def test_parse_and_stats_with_empty_frames(tmp_path):
    det_path = tmp_path / "detection.txt"
    det_path.write_text(
        "\n"
        "1,1,100.0,80.0,30.0,20.0,1000.000,1000.020\n"
        "\n"
        "2,-1,0,0,0,0,1000.050,1000.080\n"
        "3,2,150.0,90.0,28.0,18.0,1000.100,1000.140\n"
        "4,1,110.0,82.0,30.0,20.0,1000.150,1000.200\n"
        "4,2,155.0,92.0,28.0,18.0,1000.150,1000.200\n",
        encoding="utf-8",
    )

    rows = results.parse_detection_file(det_path)
    assert len(rows) == 5
    assert rows[1]["id"] == -1

    stats = results.compute_stats(rows)
    assert stats["frames"] == 4
    assert stats["rows_with_drones"] == 4
    assert stats["total_rows"] == 5
    assert stats["unique_ids"] == [1, 2]
    assert stats["unique_id_count"] == 2

    # Per-frame latencies (frame 4 counted once): [20, 30, 40, 50] ms
    expected = np.array([20.0, 30.0, 40.0, 50.0])
    assert stats["latency_ms"]["p50"] == pytest.approx(np.percentile(expected, 50))
    assert stats["latency_ms"]["p95"] == pytest.approx(np.percentile(expected, 95))
    assert stats["latency_ms"]["max"] == pytest.approx(50.0)
    assert stats["latency_ms"]["mean"] == pytest.approx(35.0)

    # FPS = frames / (max(time_answer) - min(time_got_frame)) = 4 / 0.200 = 20.0
    assert stats["fps"] == pytest.approx(20.0)


def test_full_job_via_testclient(tmp_path, isolated_server, monkeypatch):
    src_video = _make_synthetic_video(tmp_path / "clip.mp4", frames=10)
    fixture_det = tmp_path / "fixture_detection.txt"
    lines = []
    for frame in range(1, 11):
        t0 = 2000.0 + (frame - 1) * 0.05
        t1 = t0 + 0.03
        if frame % 3 == 0:
            lines.append(f"{frame},-1,0,0,0,0,{t0:.3f},{t1:.3f}")
        elif frame % 2 == 0:
            lines.append(f"{frame},2,120.0,90.0,40.0,30.0,{t0:.3f},{t1:.3f}")
        else:
            lines.append(f"{frame},1,60.0,50.0,36.0,24.0,{t0:.3f},{t1:.3f}")
    fixture_det.write_text("\n".join(lines) + "\n", encoding="utf-8")

    monkeypatch.setattr(pi, "ensure_remote_dir", lambda job_id, host=None, log_cb=None: None)
    monkeypatch.setattr(
        pi,
        "copy_video_to_pi",
        lambda local_video, job_id, host=None, log_cb=None: local_video.name,
    )

    def fake_run(job_id, video_name, host=None, log_cb=None):
        if log_cb:
            log_cb("Processing 10 frames on Hailo-8...")
            log_cb("Wrote detection.txt")

    def fake_fetch(job_id, local_dest, host=None, log_cb=None):
        shutil.copyfile(fixture_det, local_dest)

    monkeypatch.setattr(pi, "run_video_on_pi", fake_run)
    monkeypatch.setattr(pi, "fetch_detection_txt", fake_fetch)

    client = TestClient(server.app)
    home = client.get("/")
    assert home.status_code == 200
    assert "PrimeSol: drone tracking on Raspberry Pi 5 + Hailo-8" in home.text

    with src_video.open("rb") as stream:
        resp = client.post(
            "/api/jobs",
            files={"file": ("clip.mp4", stream, "video/mp4")},
        )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    job_data = None
    deadline = time.time() + 10.0
    while time.time() < deadline:
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        job_data = poll.json()
        if job_data["status"] in ("done", "error"):
            break
        time.sleep(0.05)

    assert job_data is not None
    assert job_data["status"] == "done", job_data
    assert job_data["has_video"] is True
    assert job_data["has_detection"] is True
    assert (isolated_server / job_id / "annotated.mp4").is_file()
    assert job_data["stats"]["frames"] == 10
    assert job_data["stats"]["unique_ids"] == [1, 2]
    assert len(job_data["rows"]) == 10
    assert "Wrote detection.txt" in job_data["log_tail"]

    video_resp = client.get(f"/api/jobs/{job_id}/video")
    assert video_resp.status_code == 200
    assert video_resp.headers["content-type"].startswith("video/mp4")

    det_resp = client.get(f"/api/jobs/{job_id}/detection.txt")
    assert det_resp.status_code == 200
    assert "1,1,60.0,50.0,36.0,24.0" in det_resp.text

    # Simulate restart by clearing in-memory dict and checking disk reload.
    with server._jobs_lock:
        server._jobs.clear()
    jobs_list = client.get("/api/jobs").json()["jobs"]
    assert any(item["job_id"] == job_id and item["status"] == "done" for item in jobs_list)
    reloaded = client.get(f"/api/jobs/{job_id}").json()
    assert reloaded["status"] == "done"
    assert reloaded["stats"]["frames"] == 10


def test_exit_code_75_sets_busy_error(tmp_path, isolated_server, monkeypatch):
    seen_cmd = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            seen_cmd["cmd"] = cmd
            seen_cmd["shell"] = kwargs.get("shell", False)
            self.stdout = iter(["Lock busy on Pi\n"])
            self.returncode = 75

        def wait(self):
            return self.returncode

    # Provide close() on stdout iterator via simple wrapper
    class FakeStdout:
        def __init__(self, lines):
            self._lines = iter(lines)

        def __iter__(self):
            return self._lines

        def close(self):
            pass

    class FakePopenWithClose(FakePopen):
        def __init__(self, cmd, **kwargs):
            super().__init__(cmd, **kwargs)
            self.stdout = FakeStdout(["Lock busy on Pi\n"])

    monkeypatch.setattr(subprocess, "Popen", FakePopenWithClose)

    logs = []
    with pytest.raises(pi.PiBusyError, match="Pi is busy with another run, try again in a minute"):
        pi.run_video_on_pi("job123", "video.mp4", log_cb=logs.append)

    assert seen_cmd["shell"] is False
    assert seen_cmd["cmd"][:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    assert logs == ["Lock busy on Pi"]

    # Also verify full API flow handles PiBusyError cleanly.
    src_video = _make_synthetic_video(tmp_path / "busy.mp4", frames=4)
    monkeypatch.setattr(pi, "ensure_remote_dir", lambda job_id, host=None, log_cb=None: None)
    monkeypatch.setattr(
        pi,
        "copy_video_to_pi",
        lambda local_video, job_id, host=None, log_cb=None: local_video.name,
    )

    client = TestClient(server.app)
    with src_video.open("rb") as stream:
        resp = client.post(
            "/api/jobs",
            files={"file": ("busy.mp4", stream, "video/mp4")},
        )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    job_data = None
    deadline = time.time() + 5.0
    while time.time() < deadline:
        job_data = client.get(f"/api/jobs/{job_id}").json()
        if job_data["status"] in ("done", "error"):
            break
        time.sleep(0.05)

    assert job_data is not None
    assert job_data["status"] == "error"
    assert job_data["error"] == "Pi is busy with another run, try again in a minute"
    assert any("Pi is busy with another run" in line for line in job_data["log_tail"])


def test_pi_status_endpoint(isolated_server, monkeypatch):
    client = TestClient(server.app)

    def fake_run_ok(cmd, **kwargs):
        assert cmd[:5] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
        assert kwargs.get("timeout") == 10.0
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="/home/hacker2/primesol-v2\ntemp=46.8'C\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run_ok)
    ok_resp = client.get("/api/pi")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["reachable"] is True
    assert ok_resp.json()["release"] == "/home/hacker2/primesol-v2"
    assert ok_resp.json()["temp"] == "46.8°C"

    def fake_run_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 10.0)

    monkeypatch.setattr(subprocess, "run", fake_run_timeout)
    err_resp = client.get("/api/pi")
    assert err_resp.status_code == 200
    assert err_resp.json()["reachable"] is False
