from dataclasses import asdict, replace

import numpy as np
import pytest

from synth.distractors import Aircraft, BalloonKite, Bird, Debris, Insect, spawn_distractor
from synth.path3d import Camera


KINDS = (Bird, Aircraft, Insect, Debris, BalloonKite)


@pytest.fixture
def scene():
    camera = Camera(550, 320, 180, 1.6, 240, np.rad2deg(np.arctan2(-60, 550)))
    return {"size": (640, 360), "camera": asdict(camera), "dusk": True}


def _frame(scene):
    w, h = scene["size"]
    return np.full((h, w, 3), 220, np.float32)


def _single_bird(scene, depth, n_frames, fps):
    prototype = Bird.spawn(np.random.default_rng(0), scene, n_frames, fps).members[0]
    position = prototype.camera.unproject(290, 120, depth)
    bird = replace(prototype, path=np.repeat(position[None, :], n_frames, axis=0),
                   width_m=1.0, species="crow", heading=0, phase=0, beat_hz=5,
                   glide_offset=.20, glide_period=2)
    return Bird((bird,))


def test_bird_flaps_then_glides(scene):
    fps = 40
    bird = _single_bird(scene, 14, 81, fps)
    areas = []
    for t in range(81):
        frame = _frame(scene)
        bird.draw(frame, t)
        # With a flat background and fixed color, summed darkness measures alpha area.
        areas.append((220 - frame[..., 0]).sum())
    active = np.asarray(areas[:24]).reshape(3, 8)
    assert np.all(np.ptp(active, axis=1) > .15 * active.max(axis=1))
    assert np.ptp(areas[49:63]) < .08 * max(areas[49:63])


@pytest.mark.parametrize("depth", [14, 28, 55])
def test_projected_bird_extent_follows_f_times_width_over_depth(scene, depth):
    birds = _single_bird(scene, depth, 1, 30)
    bird = birds.members[0]
    frame = _frame(scene)
    birds.draw(frame, 0)
    ys, xs = np.nonzero(frame[..., 0] < 200)
    expected = bird.camera.f_px * bird.width_m / depth
    assert np.ptp(xs) + 1 == pytest.approx(expected, abs=2)
    assert (xs.min() + xs.max()) / 2 == pytest.approx(290, abs=1)
    assert ys.min() < 120 < ys.max()


@pytest.mark.parametrize("kind", KINDS)
def test_fully_occluded_distractors_leave_frame_unchanged(scene, kind):
    subject = kind.spawn(np.random.default_rng(12), scene, 60, 30)
    original = _frame(scene)
    visible = original.copy()
    assert subject.draw(visible, 30) is None
    assert np.any(visible != original)

    depths = []

    def occluder(x, y, z):
        assert 0 <= x < original.shape[1] and 0 <= y < original.shape[0]
        depths.append(z)
        return 1

    hidden = original.copy()
    subject.draw(hidden, 30, occluder)
    tracks = subject.members if isinstance(subject, Bird) else (subject,)
    assert depths and set(depths) <= {float(track.path[30, 2]) for track in tracks}
    np.testing.assert_array_equal(hidden, original)


def test_occlusion_weights_individual_pixels(scene):
    bird = _single_bird(scene, 14, 1, 30)
    original = _frame(scene)
    visible, covered = original.copy(), original.copy()
    bird.draw(visible, 0)
    bird.draw(covered, 0, lambda x, y, z: 1.0 if x < 290 else .25)
    assert np.any(visible[:, :290] != original[:, :290])
    np.testing.assert_array_equal(covered[:, :290], original[:, :290])
    np.testing.assert_allclose(covered[:, 290:] - original[:, 290:],
                               .75 * (visible[:, 290:] - original[:, 290:]), atol=2e-5)


@pytest.mark.parametrize("kind", KINDS + (None,))
def test_seed_controls_spawn_and_render_order(scene, kind):
    spawn = spawn_distractor if kind is None else kind.spawn
    first = spawn(np.random.default_rng(7), scene, 25, 30)
    replay = spawn(np.random.default_rng(7), scene, 25, 30)
    different = spawn(np.random.default_rng(8), scene, 25, 30)
    for t in (19, 2, 19):
        a, b, c = (_frame(scene) for _ in range(3))
        first.draw(a, t)
        replay.draw(b, t)
        different.draw(c, t)
        np.testing.assert_array_equal(a, b)
        assert np.any(a != c)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("scale", [(1, 1, -1), (0, 0, 0), (np.nan,) * 3])
def test_behind_camera_or_degenerate_paths_draw_nothing(scene, kind, scale):
    subject = kind.spawn(np.random.default_rng(3), scene, 4, 30)
    if isinstance(subject, Bird):
        subject = Bird(tuple(replace(m, path=m.path * scale) for m in subject.members))
    else:
        subject = replace(subject, path=subject.path * scale)
    frame = _frame(scene)
    subject.draw(frame, 1)
    np.testing.assert_array_equal(frame, _frame(scene))


def test_default_camera_and_flock_ranges():
    rng = np.random.default_rng(11)
    flocks = [Bird.spawn(rng, None, 2, 30).members for _ in range(40)]
    assert all(1 <= len(flock) <= 8 for flock in flocks)
    assert any(len(flock) > 1 for flock in flocks)
    assert {bird.species for flock in flocks for bird in flock} == {"crow", "gull", "swift"}
    for flock in flocks:
        for bird in flock:
            assert .2 <= bird.width_m <= 1.5 and 3 <= bird.beat_hz <= 8
            assert bird.path.shape == (2, 3) and bird.camera.cx == 960
