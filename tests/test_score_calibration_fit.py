"""Train-only prediction matching and monotone score fitting."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('fit_scores',Path(__file__).parents[1]/'scripts/hailo/fit_score_calibration.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_known_curve_box_matching_and_missing_predictions():
    a,b=1.2,1.8
    x=np.linspace(.06,.9,30)
    y=1/(1+np.exp(-(a*np.log(x/(1-x))+b)))
    hef=[{'image':str(i),'detections':[[1,2,10,12,float(s),0],[50,50,60,60,.8,0]]} for i,s in enumerate(x)]
    onnx=[{'image':str(i),'detections':[[1,2,10,12,float(s)]]} for i,s in enumerate(y)]
    cfg,pairs=module.fit(hef,onnx)
    assert cfg['matched_pairs']==len(x)
    assert cfg['a']==pytest.approx(a,abs=1e-5)
    assert cfg['b']==pytest.approx(b,abs=1e-5)
    np.testing.assert_allclose(pairs[:,0],x)
    with pytest.raises(ValueError,match='sets differ'):
        module.fit(hef,onnx[:-1])
