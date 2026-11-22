"""FastAPI server for the PrimeSol local Raspberry Pi demo app."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from . import pi, results

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = REPO_ROOT / "demo_app_runs"

ACTIVE_STATUSES = {"uploading", "copying", "running", "fetching", "rendering"}
MAX_LOG_TAIL = 30
MAX_PREVIEW_ROWS = 500
_EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")


def _load_renderer():
    script_path = REPO_ROOT / "scripts" / "render_mot_video.py"
    spec = importlib.util.spec_from_file_location("render_mot_video", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load renderer from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render


render_mot_video = _load_renderer()

app = FastAPI(title="PrimeSol Pi 5 Demo")

_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_active_job_id: str | None = None


def get_runs_dir() -> Path:
    override = os.environ.get("PRIMESOL_DEMO_RUNS_DIR")
    return Path(override) if override else RUNS_DIR


def _job_dir(job_id: str) -> Path:
    pi.validate_job_id(job_id)
    return get_runs_dir() / job_id


def _find_video_file(job_dir: Path) -> Path | None:
    for candidate in sorted(job_dir.glob("video.*")):
        if candidate.is_file():
            return candidate
    return None


def _save_job_meta_locked(job_dir: Path, job: dict[str, Any]) -> None:
    meta = {
        "job_id": job["job_id"],
        "status": job["status"],
        "error": job["error"],
        "filename": job["filename"],
        "video_name": job["video_name"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "stats": job.get("stats"),
        "total_rows": job.get("total_rows", 0),
    }
    tmp_path = job_dir / "job.json.tmp"
    meta_path = job_dir / "job.json"
    tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_path.replace(meta_path)


def _append_log(job_id: str, line: str) -> None:
    job_dir = _job_dir(job_id)
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["logs"].append(line)
        log_path = job_dir / "run.log"
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def _set_status(
    job_id: str,
    status: str,
    error: str | None = None,
    stats: dict[str, Any] | None = None,
    total_rows: int | None = None,
) -> None:
    job_dir = _job_dir(job_id)
    with _jobs_lock:
        job = _jobs[job_id]
        job["status"] = status
        job["error"] = error
        job["updated_at"] = time.time()
        if stats is not None:
            job["stats"] = stats
        if total_rows is not None:
            job["total_rows"] = total_rows
        _save_job_meta_locked(job_dir, job)


def _load_job_from_disk(job_dir: Path) -> dict[str, Any] | None:
    job_id = job_dir.name
    try:
        pi.validate_job_id(job_id)
    except ValueError:
        return None
    if not job_dir.is_dir():
        return None

    meta_path = job_dir / "job.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    else:
        meta = {}

    video_file = _find_video_file(job_dir)
    detection_file = job_dir / "detection.txt"
    annotated_file = job_dir / "annotated.mp4"
    log_path = job_dir / "run.log"
    logs = (
        log_path.read_text(encoding="utf-8").splitlines()
        if log_path.is_file()
        else []
    )

    status = meta.get("status")
    error = meta.get("error")
    if status in ACTIVE_STATUSES:
        if detection_file.is_file() and annotated_file.is_file():
            status = "done"
            error = None
        else:
            status = "error"
            error = error or "Interrupted before completion"
    elif not status:
        if detection_file.is_file() and annotated_file.is_file():
            status = "done"
        elif video_file is not None or logs:
            status = "error"
            error = "Incomplete job folder"
        else:
            return None

    stats = meta.get("stats")
    total_rows = meta.get("total_rows", 0)
    if stats is None and detection_file.is_file():
        try:
            parsed = results.load_results(detection_file, max_rows=MAX_PREVIEW_ROWS)
            stats = parsed["stats"]
            total_rows = parsed["total_rows"]
        except ValueError:
            stats = None

    return {
        "job_id": job_id,
        "status": status,
        "error": error,
        "filename": meta.get("filename") or (video_file.name if video_file else "video.mp4"),
        "video_name": meta.get("video_name") or (video_file.name if video_file else "video.mp4"),
        "created_at": float(meta.get("created_at") or job_dir.stat().st_mtime),
        "updated_at": float(meta.get("updated_at") or job_dir.stat().st_mtime),
        "stats": stats,
        "total_rows": total_rows,
        "logs": logs,
    }


def _get_job_snapshot(job_id: str) -> dict[str, Any]:
    try:
        job_dir = _job_dir(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc

    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is not None:
            snapshot = {
                **job,
                "logs": list(job["logs"]),
            }
        else:
            snapshot = None

    if snapshot is None:
        snapshot = _load_job_from_disk(job_dir)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="Job not found")
        with _jobs_lock:
            if job_id not in _jobs:
                _jobs[job_id] = snapshot
            snapshot = {**_jobs[job_id], "logs": list(_jobs[job_id]["logs"])}

    return snapshot


def _run_job(job_id: str) -> None:
    global _active_job_id
    job_dir = _job_dir(job_id)
    with _jobs_lock:
        video_name = _jobs[job_id]["video_name"]
    video_path = job_dir / video_name
    detection_path = job_dir / "detection.txt"
    annotated_path = job_dir / "annotated.mp4"

    def log_cb(line: str) -> None:
        _append_log(job_id, line)

    try:
        _set_status(job_id, "copying")
        log_cb(f"Preparing remote directory on {pi.get_pi_host()}...")
        pi.ensure_remote_dir(job_id, log_cb=log_cb)
        log_cb(f"Copying {video_name} to Raspberry Pi...")
        remote_name = pi.copy_video_to_pi(video_path, job_id, log_cb=log_cb)

        _set_status(job_id, "running")
        log_cb(f"Running ~/primesol/run-video ~/primesol_demo/{job_id}/{remote_name}...")
        pi.run_video_on_pi(job_id, remote_name, log_cb=log_cb)

        _set_status(job_id, "fetching")
        log_cb("Fetching detection.txt from Raspberry Pi...")
        pi.fetch_detection_txt(job_id, detection_path, log_cb=log_cb)

        _set_status(job_id, "rendering")
        log_cb("Parsing detection.txt and rendering annotated MP4...")
        parsed = results.load_results(detection_path, max_rows=MAX_PREVIEW_ROWS)
        summary = render_mot_video(
            video_path,
            detection_path,
            annotated_path,
            title="Pi 5 + Hailo-8",
        )
        log_cb(
            f"Rendered {summary.get('frames', 0)} frames "
            f"({summary.get('boxes', 0)} boxes)"
        )
        _set_status(
            job_id,
            "done",
            stats=parsed["stats"],
            total_rows=parsed["total_rows"],
        )
    except pi.PiBusyError as exc:
        log_cb(f"ERROR: {exc}")
        _set_status(job_id, "error", error=str(exc))
    except Exception as exc:
        log_cb(f"ERROR: {exc}")
        _set_status(job_id, "error", error=str(exc))
    finally:
        with _jobs_lock:
            if _active_job_id == job_id:
                _active_job_id = None


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/api/pi")
def pi_status() -> dict[str, Any]:
    return pi.check_pi_status()


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    runs_dir = get_runs_dir()
    items_by_id: dict[str, dict[str, Any]] = {}

    if runs_dir.is_dir():
        for entry in runs_dir.iterdir():
            loaded = _load_job_from_disk(entry)
            if loaded is not None:
                items_by_id[loaded["job_id"]] = loaded

    with _jobs_lock:
        for job_id, job in _jobs.items():
            items_by_id[job_id] = {**job, "logs": list(job["logs"])}

    ordered = sorted(
        items_by_id.values(),
        key=lambda item: item["created_at"],
        reverse=True,
    )
    return {
        "active_job_id": _active_job_id,
        "jobs": [
            {
                "job_id": item["job_id"],
                "status": item["status"],
                "error": item["error"],
                "filename": item["filename"],
                "created_at": item["created_at"],
                "stats": item.get("stats"),
            }
            for item in ordered
        ],
    }


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...)) -> dict[str, Any]:
    global _active_job_id

    orig_name = Path(file.filename or "video.mp4").name
    suffix = Path(orig_name).suffix.lower()
    ext = suffix if _EXT_RE.fullmatch(suffix) else ".mp4"
    video_name = f"video{ext}"
    job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    with _jobs_lock:
        if _active_job_id is not None:
            raise HTTPException(
                status_code=409,
                detail="A job is already running",
            )
        _active_job_id = job_id

    job_dir = _job_dir(job_id)
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        now = time.time()
        job_record = {
            "job_id": job_id,
            "status": "uploading",
            "error": None,
            "filename": orig_name,
            "video_name": video_name,
            "created_at": now,
            "updated_at": now,
            "stats": None,
            "total_rows": 0,
            "logs": [f"Saving uploaded video ({orig_name})..."],
        }
        with _jobs_lock:
            _jobs[job_id] = job_record
            _save_job_meta_locked(job_dir, job_record)
        (job_dir / "run.log").write_text(
            job_record["logs"][0] + "\n", encoding="utf-8"
        )

        video_path = job_dir / video_name
        with video_path.open("wb") as out_stream:
            shutil.copyfileobj(file.file, out_stream)
        if video_path.stat().st_size == 0:
            raise ValueError("Uploaded video file is empty")
    except Exception as exc:
        with _jobs_lock:
            if _active_job_id == job_id:
                _active_job_id = None
            if job_id in _jobs:
                _jobs[job_id]["status"] = "error"
                _jobs[job_id]["error"] = str(exc)
                _save_job_meta_locked(job_dir, _jobs[job_id])
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        file.file.close()

    worker = threading.Thread(target=_run_job, args=(job_id,), daemon=True)
    worker.start()
    return {"job_id": job_id, "status": "uploading"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    snapshot = _get_job_snapshot(job_id)
    job_dir = _job_dir(job_id)
    detection_path = job_dir / "detection.txt"
    annotated_path = job_dir / "annotated.mp4"

    rows: list[dict[str, Any]] = []
    stats = snapshot.get("stats")
    total_rows = snapshot.get("total_rows", 0)
    if detection_path.is_file():
        try:
            parsed = results.load_results(detection_path, max_rows=MAX_PREVIEW_ROWS)
            rows = parsed["rows"]
            stats = parsed["stats"]
            total_rows = parsed["total_rows"]
        except ValueError:
            pass

    return {
        "job_id": snapshot["job_id"],
        "status": snapshot["status"],
        "error": snapshot["error"],
        "filename": snapshot["filename"],
        "created_at": snapshot["created_at"],
        "log_tail": snapshot["logs"][-MAX_LOG_TAIL:],
        "stats": stats,
        "rows": rows,
        "total_rows": total_rows,
        "has_video": annotated_path.is_file(),
        "has_detection": detection_path.is_file(),
    }


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str) -> FileResponse:
    _get_job_snapshot(job_id)
    video_path = _job_dir(job_id) / "annotated.mp4"
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Annotated video not available")
    return FileResponse(video_path, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/detection.txt")
def get_job_detection(job_id: str) -> FileResponse:
    _get_job_snapshot(job_id)
    detection_path = _job_dir(job_id) / "detection.txt"
    if not detection_path.is_file():
        raise HTTPException(status_code=404, detail="detection.txt not available")
    return FileResponse(
        detection_path,
        media_type="text/plain",
        filename="detection.txt",
    )
