import csv
import os
from dataclasses import replace
from pathlib import Path

import pytest

from synth import stills


BASELINE = Path(__file__).resolve().parents[1] / "synth" / "presets" / "stills_baseline.csv"


@pytest.fixture
def forest_record():
    with BASELINE.open(newline="", encoding="utf-8-sig") as sheet:
        return next(csv.DictReader(sheet))


def test_read_baseline_sheet():
    forest, city, dusk = stills.read_sheet(BASELINE)
    assert (forest.name, city.name, dusk.name) == ("base_forest", "city_busy", "dusk_far")
    assert forest.size_px == (40, 80)
    assert forest.distance_m is None
    assert city.paths == ("free", "crossing")


def test_parse_row_with_distance(forest_record):
    row = stills.parse_row({**forest_record, "size_px": "30-60m"})

    assert row.size_px is None
    assert row.distance_m == (30, 60)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("environment", "ocean", "environment 'ocean'"),
        ("path", "free+zigzag", "path.*zigzag"),
        ("hazards", "birds;hail", "unknown hazard 'hail'"),
    ],
)
def test_parse_row_rejects_invalid_values(forest_record, column, value, message):
    with pytest.raises(ValueError, match=message):
        stills.parse_row({**forest_record, column: value})


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("birds", stills.Hazards(distractors={"bird": 1.0})),
        ("plane", stills.Hazards(distractors={"aircraft": 1.0})),
        ("insects", stills.Hazards(distractors={"insect": 1.0})),
        ("haze", stills.Hazards(cond={"haze_beta": 0.012, "air_light": 0.25}, veil=0.22)),
        ("dusk", stills.Hazards(cond={"brightness": 0.62}, dusk=True)),
        ("rain", stills.Hazards(weather="rain")),
        ("shake", stills.Hazards(cond={"shake_px": 16.0, "pan_events_per_min": 6.0, "pan_px": 160.0})),
        ("motion_blur", stills.Hazards(cond={"motion_blur": 0.4})),
        ("compression", stills.Hazards(cond={"jpeg_quality": 18})),
        ("noise", stills.Hazards(noise=14.0)),
        ("none", stills.Hazards()),
    ],
)
def test_map_hazard(name, expected):
    assert stills.map_hazards((name,)) == expected


def test_map_hazards_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown hazard 'hail'"):
        stills.map_hazards(("hail",))


def render_row(row, out):
    for task in stills.plan_tasks(stills._ASSETS, row, out, 50.0):
        stills.render_group(task)
    return out / row.name


@pytest.mark.skipif(not os.environ.get("SYNTH_ASSETS"), reason="SYNTH_ASSETS is required to render stills")
def test_render_stills(tmp_path, monkeypatch):
    forest = stills.read_sheet(BASELINE, only=["base_forest"])[0]
    row = replace(forest, pictures=3)
    monkeypatch.setattr(stills, "_ASSETS", None)
    stills._init_worker(os.environ["SYNTH_ASSETS"])

    first = render_row(row, tmp_path / "first")
    repeat = render_row(row, tmp_path / "repeat")
    different = render_row(replace(row, seed=row.seed + 1), tmp_path / "different")

    expected_stems = [f"{row.name}_{index:03d}" for index in range(1, 4)]
    label_lines = []
    for folder, suffix in (("images", ".jpg"), ("labels", ".txt"), ("meta", ".json")):
        files = sorted((first / folder).glob(f"*{suffix}"))
        assert [path.stem for path in files] == expected_stems
        if folder == "meta":
            continue
        first_bytes = [path.read_bytes() for path in files]
        repeat_bytes = [(repeat / folder / path.name).read_bytes() for path in files]
        different_bytes = [(different / folder / path.name).read_bytes() for path in files]
        assert first_bytes == repeat_bytes, folder
        assert first_bytes != different_bytes, folder
        if folder == "labels":
            label_lines = [line for path in files for line in path.read_text().splitlines()]

    assert label_lines, "The rendered sample must contain at least one drone label"
    for line in label_lines:
        class_id, cx, cy, width, height = line.split()
        assert class_id == "0"
        x, y, w, h = map(float, (cx, cy, width, height))
        assert w > 0 and h > 0, line
        assert 0 <= x - w / 2 < x + w / 2 <= 1, line
        assert 0 <= y - h / 2 < y + h / 2 <= 1, line
