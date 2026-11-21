"""Write one Fara result per video, including the timing of empty frames."""
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO


def result_path(source, out=None) -> Path:
    """Default to detection.txt next to the input video (cwd for a camera index)."""
    video = Path(str(source))
    destination = Path(out) if out is not None else video.with_name("detection.txt")
    if destination.resolve() == video.resolve():
        raise ValueError("Source and result output must have different paths")
    return destination


@contextmanager
def staged_path(path: Path) -> Iterator[Path]:
    """Give each run a private sibling file and publish it on successful exit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                            suffix=".partial", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        temporary.replace(path)
    except BaseException as error:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"Could not remove {temporary.name}: {cleanup_error}")
        raise


@contextmanager
def open_result(path: Path) -> Iterator[TextIO]:
    """Publish a result only after its complete contents have been flushed and closed."""
    with staged_path(path) as temporary, temporary.open("w", encoding="utf-8", newline="\n") as stream:
        yield stream


def write_result_frame(stream: TextIO, frame_no: int, mot_lines: Iterable[str],
                       time_got_frame: float, time_answer: float) -> None:
    """Append one completed frame. Each MOT prefix is a clipped box for that frame."""
    if frame_no < 1:
        raise ValueError("Result frames start at 1")
    if not (math.isfinite(time_got_frame) and math.isfinite(time_answer)
            and 0 <= time_got_frame <= time_answer):
        raise ValueError("Frame receipt and answer must be ordered, finite Unix timestamps")
    times = f",{time_got_frame:.6f},{time_answer:.6f}\n"
    has_box = False
    for line in mot_lines:
        stream.write(line + times)
        has_box = True
    if not has_box:
        stream.write(f"{frame_no},-1,0,0,0,0" + times)
