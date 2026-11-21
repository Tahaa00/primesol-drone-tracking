"""Read Fara results and historical MOT tables in source-image coordinates."""
import math
from pathlib import Path


def prediction_path(directory, sequence):
    """Find the official result before falling back to an archived flat prediction."""
    directory = Path(directory)
    official = directory / sequence / "detection.txt"
    legacy = directory / f"{sequence}.txt"
    return legacy if not official.is_file() and legacy.is_file() else official


def mot_rows(lines):
    """Yield numeric rows. Eight fields denote Fara frame timing, never confidence."""
    for number, line in enumerate(lines, 1):
        if isinstance(line, bytes):
            line = line.decode()
        line = line.strip()
        if not line:
            continue
        fields = line.split(",") if "," in line else line.split()
        if len(fields) not in (6, 7, 8, 9):
            raise ValueError(f"MOT line {number} must have 6, 7, 8 or 9 columns")
        row = tuple(map(float, fields))
        if len(row) == 8:
            frame, identity, *box = row[:6]
            got, answer = row[6:]
            if not frame.is_integer() or frame < 1 or not identity.is_integer() or (identity != -1 and identity < 1):
                raise ValueError(f"Invalid frame or ID in Fara result on line {number}")
            if identity == -1 and any(box):
                raise ValueError(f"Empty frame on line {number} must have a zero box")
            if not math.isfinite(got) or not math.isfinite(answer) or answer < got:
                raise ValueError(f"Invalid frame timing on line {number}")
        yield row


def is_empty_frame(row):
    return len(row) == 8 and row[1] == -1


def replay_matches(reference, replay):
    """Keep byte checks for six-column archives. Compare boxes for richer formats."""
    saved = Path(reference).read_bytes()
    if saved == replay:
        return True
    try:
        rows = list(mot_rows(saved.splitlines()))
    except ValueError:
        return False
    if all(len(row) == 6 for row in rows):
        return False
    boxes = sorted(row[:6] for row in rows if not is_empty_frame(row))
    return boxes == sorted(row[:6] for row in mot_rows(replay.splitlines()) if not is_empty_frame(row))
