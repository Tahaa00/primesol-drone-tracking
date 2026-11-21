from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from latency_report import read_frames, report, main


def put(tmp_path, text, name='detection.txt'):
    path = tmp_path/name
    path.write_text(text)
    return path


def test_latency_counts_frames_once_and_pools_intervals(tmp_path, capsys):
    a = put(tmp_path, '1,1,0,0,10,10,100,100.01\n1,2,1,1,10,10,100,100.01\n2,-1,0,0,0,0,100.1,100.13\n')
    b = put(tmp_path, '1,-1,0,0,0,0,200,200.05\n2,-1,0,0,0,0,200.2,200.27\n', 'other.txt')
    rows = report([a,b])
    assert rows[0][1] == pytest.approx(dict(frames=2,p50_ms=20,p95_ms=29,max_ms=30,fps=10))
    assert rows[-1][1] == pytest.approx(dict(frames=4,p50_ms=40,p95_ms=67,max_ms=70,fps=2/.3))
    main([str(a),str(b)])
    assert 'POOLED | 4 | 40.000/67.000/70.000 | 6.667' in capsys.readouterr().out


@pytest.mark.parametrize('text,match', [
    ('','empty result'),
    ('1,-1,0,0,0,0,100\n','eight finite'),
    ('1,-1,0,0,0,0,nan,100\n','eight finite'),
    ('2,-1,0,0,0,0,100,100\n','contiguous'),
    ('1,-1,0,0,0,0,100,101\n3,-1,0,0,0,0,101,102\n','contiguous'),
    ('1,-1,0,0,0,0,100,99\n','timestamp order'),
    ('1.5,-1,0,0,0,0,100,101\n','invalid frame'),
    ('1,1,0,0,1,1,100,101\n1,2,0,0,1,1,100,102\n','multiple timestamp'),
    ('1,-1,0,0,0,0,100,101\n2,-1,0,0,0,0,99,102\n','decreased'),
    ('1,-1,0,0,1,0,100,101\n','invalid box'),
    ('not,a,row\n','nonnumeric'),
])
def test_rejects_invalid_results(tmp_path, text, match):
    with pytest.raises(ValueError,match=match):
        read_frames(put(tmp_path,text))


def test_single_frame_fps_is_unavailable(tmp_path):
    row = report([put(tmp_path,'1,-1,0,0,0,0,100,100.1\n')])[-1][1]
    assert row['fps'] is None
    assert row['p95_ms'] == pytest.approx(100)


def test_cli_rejects_invalid_file(tmp_path):
    with pytest.raises(SystemExit) as err:
        main([str(put(tmp_path,''))])
    assert err.value.code == 2
