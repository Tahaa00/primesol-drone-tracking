"""Offline MOT renderer: boxes land on their own frame; bad MOT never publishes a video."""
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from render_mot_video import color, main, render


def grey_video(tmp_path, frames=8):
    path = tmp_path / 'source.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (320, 240))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.full((240, 320, 3), 100, np.uint8))
    writer.release()
    return path


def read_frames(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def test_each_box_is_drawn_only_on_its_own_frame(tmp_path):
    video, mot, out = grey_video(tmp_path), tmp_path / 'tracks.txt', tmp_path / 'tracked.mp4'
    # Rows deliberately out of order, as a delayed release could leave them.
    mot.write_text('5,2,200,150,60,40\n3,1,100,100,60,40\n')
    summary = render(video, mot, out)
    assert summary == {'frames': 8, 'boxes': 2, 'width': 320, 'height': 240, 'fps': 20.0}
    frames = read_frames(out)
    assert len(frames) == 8
    # Left edge of each box (below the label, away from the HUD).
    edge1, edge2 = (125, 100), (175, 200)
    for index, frame in enumerate(frames, 1):
        drawn1 = np.abs(frame[edge1].astype(int) - 100).sum() > 60
        drawn2 = np.abs(frame[edge2].astype(int) - 100).sum() > 60
        assert drawn1 == (index == 3) and drawn2 == (index == 5)
    assert not list(tmp_path.glob('*.partial*'))


def test_rows_past_the_video_end_fail_without_output(tmp_path):
    video, mot, out = grey_video(tmp_path), tmp_path / 'tracks.txt', tmp_path / 'tracked.mp4'
    mot.write_text('9,1,10,10,20,20\n')
    with pytest.raises(ValueError, match='only 0 fall inside the 8'):
        render(video, mot, out)
    assert not out.exists() and not list(tmp_path.glob('*.partial*'))


def test_rejects_invalid_width_and_overwriting_inputs(tmp_path):
    video, mot = grey_video(tmp_path), tmp_path / 'tracks.txt'
    mot.write_text('1,1,10,10,20\n')
    with pytest.raises(ValueError, match='columns'):
        render(video, mot, tmp_path / 'tracked.mp4')
    mot.write_text('1,1,10,10,20,20\n')
    with pytest.raises(ValueError, match='differ'):
        render(video, mot, mot)
    with pytest.raises(SystemExit):
        main(['--video', str(video), '--mot', str(mot), '--out', str(video)])


def test_id_colours_are_stable_and_distinct():
    assert color(1) == color(1)
    assert len({color(i) for i in range(1, 11)}) == 10


def test_render_default_timed_results_do_not_draw_empty_frames(tmp_path):
    video = grey_video(tmp_path, frames=2)
    mot, out = tmp_path / 'detection.txt', tmp_path / 'tracked.mp4'
    mot.write_text('1,-1,0,0,0,0,1000.100,1000.200\n2,7,100,100,60,40,1000.300,1000.400\n')
    assert render(video, mot, out)['boxes'] == 1
    main(['--video', str(video), '--out', str(out)])
    assert len(read_frames(out)) == 2
