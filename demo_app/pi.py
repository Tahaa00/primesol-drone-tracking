"""SSH and SCP runner for executing PrimeSol tracking on the Raspberry Pi."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

DEFAULT_PI_HOST = "hacker2@hacker2.local"
SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
BUSY_EXIT_CODE = 75
BUSY_MESSAGE = "Pi is busy with another run, try again in a minute"
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_VIDEO_NAME_RE = re.compile(r"^video(\.[A-Za-z0-9]{1,8})?$")

LogCallback = Callable[[str], None]


class PiError(RuntimeError):
    """Raised when an SSH or SCP operation against the Pi fails."""


class PiBusyError(PiError):
    """Raised when the Pi benchmark lock returns exit code 75."""


def get_pi_host() -> str:
    """Return the configured SSH target for the Raspberry Pi."""
    return os.environ.get("PRIMESOL_PI_HOST") or DEFAULT_PI_HOST


def validate_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return job_id


def _validate_remote_video_name(video_name: str) -> str:
    if not _VIDEO_NAME_RE.fullmatch(video_name):
        raise ValueError(f"Invalid remote video name: {video_name!r}")
    return video_name


def _emit_lines(text: str, log_cb: LogCallback | None) -> None:
    if not log_cb or not text:
        return
    for line in text.splitlines():
        log_cb(line)


def _run_simple(
    cmd: list[str],
    log_cb: LogCallback | None = None,
    timeout: float | None = None,
) -> None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PiError(f"Command timed out: {cmd[0]}") from exc
    except OSError as exc:
        raise PiError(f"Failed to run {cmd[0]}: {exc}") from exc

    _emit_lines(proc.stdout, log_cb)
    _emit_lines(proc.stderr, log_cb)

    if proc.returncode == BUSY_EXIT_CODE:
        raise PiBusyError(BUSY_MESSAGE)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        suffix = f": {detail}" if detail else ""
        raise PiError(f"{cmd[0]} failed with exit code {proc.returncode}{suffix}")


def ensure_remote_dir(
    job_id: str,
    host: str | None = None,
    log_cb: LogCallback | None = None,
) -> None:
    """Create ~/primesol_demo/<job_id> on the Pi."""
    validate_job_id(job_id)
    target = host or get_pi_host()
    cmd = ["ssh", *SSH_OPTIONS, target, f"mkdir -p ~/primesol_demo/{job_id}"]
    _run_simple(cmd, log_cb=log_cb)


def copy_video_to_pi(
    local_video: Path,
    job_id: str,
    host: str | None = None,
    log_cb: LogCallback | None = None,
) -> str:
    """Copy local video to ~/primesol_demo/<job_id>/video.<ext> and return remote name."""
    validate_job_id(job_id)
    target = host or get_pi_host()
    remote_name = f"video{Path(local_video).suffix}"
    _validate_remote_video_name(remote_name)
    cmd = [
        "scp",
        *SSH_OPTIONS,
        str(local_video),
        f"{target}:~/primesol_demo/{job_id}/{remote_name}",
    ]
    _run_simple(cmd, log_cb=log_cb)
    return remote_name


def run_video_on_pi(
    job_id: str,
    video_name: str,
    host: str | None = None,
    log_cb: LogCallback | None = None,
) -> None:
    """Run ~/primesol/run-video on the uploaded video and stream output lines."""
    validate_job_id(job_id)
    _validate_remote_video_name(video_name)
    target = host or get_pi_host()
    cmd = [
        "ssh",
        *SSH_OPTIONS,
        target,
        f"~/primesol/run-video ~/primesol_demo/{job_id}/{video_name}",
    ]
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        raise PiError(f"Failed to start ssh: {exc}") from exc

    last_lines: list[str] = []
    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                last_lines.append(line)
                if len(last_lines) > 10:
                    last_lines.pop(0)
                if log_cb:
                    log_cb(line)
    finally:
        if proc.stdout is not None:
            proc.stdout.close()

    returncode = proc.wait()
    if returncode == BUSY_EXIT_CODE:
        raise PiBusyError(BUSY_MESSAGE)
    if returncode != 0:
        tail = last_lines[-1] if last_lines else ""
        suffix = f": {tail}" if tail else ""
        raise PiError(f"Pi run failed with exit code {returncode}{suffix}")


def fetch_detection_txt(
    job_id: str,
    local_dest: Path,
    host: str | None = None,
    log_cb: LogCallback | None = None,
) -> None:
    """Copy ~/primesol_demo/<job_id>/detection.txt back to the Mac."""
    validate_job_id(job_id)
    target = host or get_pi_host()
    cmd = [
        "scp",
        *SSH_OPTIONS,
        f"{target}:~/primesol_demo/{job_id}/detection.txt",
        str(local_dest),
    ]
    _run_simple(cmd, log_cb=log_cb)


def check_pi_status(host: str | None = None, timeout: float = 10.0) -> dict[str, Any]:
    """Check Pi reachability, active ~/primesol symlink target, and SoC temperature."""
    target = host or get_pi_host()
    cmd = [
        "ssh",
        *SSH_OPTIONS,
        target,
        "readlink ~/primesol; vcgencmd measure_temp",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "reachable": False,
            "host": target,
            "release": None,
            "temp": None,
            "error": "SSH timed out",
        }
    except OSError as exc:
        return {
            "reachable": False,
            "host": target,
            "release": None,
            "temp": None,
            "error": str(exc),
        }

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"SSH exited with code {proc.returncode}").strip()
        return {
            "reachable": False,
            "host": target,
            "release": None,
            "temp": None,
            "error": err,
        }

    release = None
    temp = None
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("temp="):
            temp = line.removeprefix("temp=").replace("'C", "°C")
        elif release is None:
            release = line

    return {
        "reachable": True,
        "host": target,
        "release": release,
        "temp": temp,
        "error": None,
    }
