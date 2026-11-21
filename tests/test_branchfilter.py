"""Synthetic runtime, alignment, export and pipeline contract regressions."""
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primesol.branchfilter import BranchFilter, FrameBuffer, _crop, make_patches, window_side


def load_script(name):
    spec = importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[1]/"scripts"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("boxes", [[[40,50,60,80]], [[-20,-30,8,12],[90,80,120,150],[500,500,520,530]], []])
def test_patch_contract_and_edges(boxes):
    gray = np.random.default_rng(1).integers(0,256,(100,100),np.uint8)
    output = make_patches([gray]*3, boxes)
    assert output.shape == (len(boxes),64,64,3)
    assert output.dtype == np.uint8
    np.testing.assert_array_equal(output[:,:,:,0], output[:,:,:,2])
    np.testing.assert_array_equal(output[:,:,:,1], output[:,:,:,2])


def test_single_pixel_image_and_single_frame():
    output = make_patches([np.full((1,1),73,np.uint8)], [[-1,-1,1,1]])
    assert np.all(output == 73)


@pytest.mark.parametrize("center,side", [((50, 50), 32), ((50.5, 49.25), 33),
                                        ((50, 50), 100), ((16, 16), 32)])
def test_interior_crop_matches_reflect_indices(center, side):
    gray = np.random.default_rng(9).integers(0, 256, (100, 100), np.uint8)
    x0, y0 = np.floor(np.asarray(center) - side / 2).astype(int)
    def reflect(start, length):
        values = np.arange(start, start + side) % (2 * (length - 1))
        return np.minimum(values, 2 * (length - 1) - values)
    expected = gray[np.ix_(reflect(y0, gray.shape[0]), reflect(x0, gray.shape[1]))]
    actual = _crop(gray, center, side)
    np.testing.assert_array_equal(actual, expected)
    assert np.shares_memory(actual, gray)


def test_buffer_start_and_ownership():
    buf = FrameBuffer()
    with pytest.raises(ValueError):
        buf.stack()
    for value in (1,2,3,4):
        gray = np.full((32,32),value,np.uint8)
        buf.push(gray)
        gray[:] = 99
        assert [int(x[0,0]) for x in buf.stack()] == {
            1:[1,1,1],2:[1,1,2],3:[1,2,3],4:[2,3,4]}[value]
    buf.push(np.zeros((20,20),np.uint8))
    assert all(f.shape == (20,20) for f in buf.stack())


@pytest.mark.parametrize("dx,dy", [(7,-4),(-7,4),(0,0)])
def test_camera_shift_alignment(dx,dy):
    gray = np.random.default_rng(7).integers(0,256,(256,256),np.uint8)
    old = cv2.warpAffine(gray,np.float32([[1,0,dx],[0,1,dy]]),(256,256),borderMode=cv2.BORDER_REFLECT_101)
    output = make_patches([old,old,gray],[[100,100,132,132]])
    error = np.abs(output[0,:,:,0].astype(float)-output[0,:,:,2]).mean()
    assert error < 2


def test_weak_correlation_uses_camera_fallback(monkeypatch):
    gray = np.random.default_rng(3).integers(0,256,(200,200),np.uint8)
    previous = cv2.warpAffine(gray,np.float32([[1,0,7],[0,1,-4]]),(200,200),borderMode=cv2.BORDER_REFLECT_101)
    oldest = cv2.warpAffine(gray,np.float32([[1,0,14],[0,1,-8]]),(200,200),borderMode=cv2.BORDER_REFLECT_101)
    monkeypatch.setattr(cv2,"phaseCorrelate",lambda *args: ((50,50),0.0))
    output = make_patches([oldest,previous,gray],[[80,80,112,112]],prev_shift=(-7,4))
    np.testing.assert_array_equal(output[:,:,:,0],output[:,:,:,2])
    np.testing.assert_array_equal(output[:,:,:,1],output[:,:,:,2])


def test_low_resolution_shift_is_scaled_to_full_resolution(monkeypatch):
    gray = np.random.default_rng(4).integers(0, 256, (512, 512), np.uint8)
    older = cv2.warpAffine(gray, np.float32([[1, 0, 7], [0, 1, -4]]),
                           (512, 512), borderMode=cv2.BORDER_REFLECT_101)
    references = []
    def correlate(reference, candidate, window):
        assert reference.shape == candidate.shape == window.shape == (96, 96)
        references.append(reference.copy())
        reference[:] = 0  # phaseCorrelate may window its input in place.
        return (3.5, -2), 1.0
    monkeypatch.setattr(cv2, "phaseCorrelate", correlate)
    output = make_patches([older, older, gray], [[200, 200, 264, 264]])
    np.testing.assert_array_equal(references[0], references[1])
    np.testing.assert_array_equal(output[0, :, :, 0], output[0, :, :, 2])
    np.testing.assert_array_equal(output[0, :, :, 1], output[0, :, :, 2])


@pytest.mark.parametrize("shift,response", [((17, 0), 1.0), ((np.nan, 0), 1.0),
                                           ((0, 0), np.nan), ((0, 0), 0.0)])
def test_alignment_rejects_invalid_low_resolution_shifts(monkeypatch, shift, response):
    gray = np.random.default_rng(5).integers(0, 256, (512, 512), np.uint8)
    monkeypatch.setattr(cv2, "phaseCorrelate", lambda *args: (shift, response))
    # A 17-pixel low-resolution shift scales to 34, outside the 32-pixel search margin.
    output = make_patches([gray.copy(), gray.copy(), gray], [[200, 200, 264, 264]])
    np.testing.assert_array_equal(output[0, :, :, 0], output[0, :, :, 2])
    np.testing.assert_array_equal(output[0, :, :, 1], output[0, :, :, 2])


@pytest.mark.parametrize("export_batch", [1,16])
def test_branchfilter_random_onnx(tmp_path,export_batch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from primesol.cnn_model import DroneCNN
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = DroneCNN().eval()
    path = tmp_path/"tiny.onnx"
    torch.onnx.export(model,torch.zeros(export_batch,3,64,64),str(path),opset_version=11,
                      input_names=["patches"],output_names=["logit"],dynamo=False)
    runner = BranchFilter(path)
    training = load_script("cnn_train")
    gray = np.random.default_rng(2).integers(0,256,(100,100),np.uint8)
    for boxes in ([[25,25,40,40]],[[25,25,40,40],[50,50,60,60]],
                  [[25,25,40,40]]*17,[]):
        scores = runner.score([gray]*3,boxes)
        assert scores.shape == (len(boxes),)
        assert scores.dtype == np.float32
        assert np.all((scores >= 0) & (scores <= 1))
        assert runner.last_ms >= 0
        if len(boxes):
            blob = make_patches([gray]*3,boxes).transpose(0,3,1,2).astype(np.float32)
            with torch.no_grad():
                expected = model(torch.from_numpy(blob)).sigmoid().numpy().reshape(-1)
            np.testing.assert_allclose(scores,expected,atol=2e-6)
            # Reproduce training-device rounding drift without training a model:
            # a correct CPU export must pass, while a truly corrupt export fails.
            loader = [(torch.from_numpy(blob), None)]
            error, drift = training.validate_export_scores(model, loader, scores, expected + .0008434)
            assert error < 1e-4
            assert drift > .0008
            with pytest.raises(ValueError, match="CPU reference"):
                training.validate_export_scores(model, loader, scores + .01, expected + .01)
    # Exercise the Pi fallback even when ORT is installed on the test machine.
    runner.session = None
    actual = runner.score([gray]*3,[[25,25,40,40]])
    assert runner.backend == "opencv CPU"
    assert actual.shape == (1,)


def test_sequence_groups_and_gap_limit():
    mining = load_script("cnn_make_patches")
    paths = [Path(f"record_frame_{n:06d}.jpg") for n in (1,2,5,9)]
    mapping = {p.stem:("record","train","video") for p in paths}
    stacks = mining.sequence_index(paths,mapping)
    assert stacks[paths[1]] == [paths[0],paths[0],paths[1]]
    assert stacks[paths[2]] == [paths[0],paths[1],paths[2]]
    assert paths[3] not in stacks


def test_manifest_actual_recording_groups(tmp_path):
    import json
    mining = load_script("cnn_make_patches")
    (tmp_path/"split_report.json").write_text(json.dumps({"groups":{
        "record":{"split":"train","family":"video","members":[{"output_stem":"r_frame_1"}]}}}))
    assert mining.group_manifest(tmp_path) == {"r_frame_1":("record","train","video")}


def test_small_box_jitters_scale_window():
    mining = load_script("cnn_make_patches")
    rng = np.random.default_rng(0)
    box = np.array([50,50,54,54],float)
    jitters = [mining.jitter_box(box,rng) for _ in range(100)]
    sides = [window_side(b) for b in jitters]
    assert set(sides) == {32}  # Jitter is applied before the new 48-pixel cutoff.
    for b in jitters:
        assert np.max(np.abs((b[:2]+b[2:])/2 - 52)) <= .15*32


def test_threshold_recall_ties_and_small_sets():
    pytest.importorskip("torch")
    training = load_script("cnn_train")
    for n in (1,9,49,50,100,101):
        scores = np.linspace(.1,.9,n,dtype=np.float32)
        threshold = training.recall_threshold(np.ones(n),scores)
        assert (scores >= threshold).mean() >= .98
    y = np.array([0,0,1,1])
    assert training.auc_score(y,np.array([.1,.1,.8,.8])) == 1
    assert training.auc_score(y,np.ones(4)) == .5


def test_eval_matching_duplicates_and_empty():
    evaluation = load_script("eval_branchfilter")
    boxes = np.array([[0,0,20,20],[0,0,20,20],[40,40,50,50]],float)
    truth = np.array([[0,0,20,20]],float)
    assert evaluation.matched_predictions(boxes,truth).sum() == 1
    assert not evaluation.matched_predictions(boxes,np.empty((0,4))).any()
    assert evaluation.matched_predictions(np.empty((0,4)),truth).shape == (0,)


def test_eval_cache_extension_no_gt_and_baseline_box_removal(tmp_path):
    from types import SimpleNamespace
    evaluation = load_script("eval_branchfilter")
    video = tmp_path/"synthetic.avi"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),30,(32,32))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.full((32,32,3),100,np.uint8))
    writer.release()
    gt = tmp_path/"gt.txt"
    gt.write_text("\n".join(f"{f},1,1,1,10,10,1,1,1" for f in range(1,4)))
    out = tmp_path/"out"
    out.mkdir()
    args = SimpleNamespace(out=out,no_gt=False,max_frames=2,device="cpu")
    calls = []
    class Tensor:
        def __init__(self,value):
            self.value = np.asarray(value,np.float32)
        def cpu(self):
            return self
        def numpy(self):
            return self.value
    class Detector:
        def predict(self,*a,**kw):
            calls.append(1)
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=Tensor([[0,0,10,10],[20,20,30,30]]),conf=Tensor([.9,.2])))]
    class Filter:
        last_ms = .25
        last_capped = False
        def score(self,frames,boxes,**kwargs):
            return np.where(boxes[:,0] < 10,.9,.1).astype(np.float32)
    filters = {"B":(Filter(),.5)}
    rows,_,_ = evaluation.evaluate("seq",video,gt,args,filters,Detector,"weight-hash")
    assert len(calls) == 2
    assert rows[0]["tp"] == 2 and rows[0]["fp"] == 2
    assert rows[1]["tp"] == 2 and rows[1]["fp"] == 0
    assert rows[1]["fp_removed_pct"] == 100
    assert rows[1]["tp_lost_pct"] == 0
    args.max_frames = 3
    evaluation.evaluate("seq",video,gt,args,filters,Detector,"weight-hash")
    assert len(calls) == 3  # Only the uncached third frame ran the detector.
    args.max_frames, args.no_gt = 1, True
    rows,durations,_ = evaluation.evaluate("seq",video,None,args,filters,Detector,"weight-hash")
    assert len(calls) == 3
    assert rows[0]["tp"] is None and rows[0]["recall"] is None
    assert rows[1]["fp_removed"] is None and rows[1]["tp_lost"] is None
    overall = evaluation.aggregate_rows(rows,durations,filters)
    assert overall[1]["fp_removed"] is None and overall[1]["tp_lost"] is None
    with np.load(out/"dets_seq.npz") as cached:
        assert cached["frames"] == 3 and len(cached["dets"]) == 6


@pytest.mark.parametrize("s,expected", [(0,32),(47.9,32),(48,64),(95.9,64),
                                          (96,128),(160,128),(200,192),(360,384),(1025,512)])
def test_quantized_window_resize_factors(monkeypatch,s,expected):
    assert window_side([0,0,s/2,s/2]) == expected
    gray = np.random.default_rng(42).integers(0,256,(768,768),np.uint8)
    resize = cv2.resize
    seen = []
    def checked_resize(image, size, *, interpolation):
        source = image.shape[0]
        assert image.shape[1] == source
        target = size[0]
        if source < target:
            assert source*2 == target and interpolation == cv2.INTER_LINEAR
        else:
            assert source % target == 0 and interpolation == cv2.INTER_AREA
        seen.append(source)
        return resize(image,size,interpolation=interpolation)
    monkeypatch.setattr(cv2,"resize",checked_resize)
    make_patches([gray.copy(),gray.copy(),gray],[[350,350,350+s/2,350+s/2]])
    assert seen == [expected,int(expected*1.5),expected,int(expected*1.5),expected]


@pytest.mark.parametrize("motion", [(-7,4),[[-14,8],[-7,4]],None])
def test_global_alignment_skips_correlation(monkeypatch,motion):
    gray = np.random.default_rng(71).integers(0,256,(256,256),np.uint8)
    previous = cv2.warpAffine(gray,np.float32([[1,0,7],[0,1,-4]]),(256,256))
    oldest = cv2.warpAffine(gray,np.float32([[1,0,14],[0,1,-8]]),(256,256))
    def forbidden(*args):
        pytest.fail("global alignment called phaseCorrelate")
    monkeypatch.setattr(cv2,"phaseCorrelate",forbidden)
    boxes = [[80,80,112,112],[100,100,132,132]]
    output = make_patches([oldest,previous,gray],boxes,prev_shift=motion,align="global")
    for index in range(2):
        if motion is not None:
            np.testing.assert_array_equal(output[index,:,:,0],output[index,:,:,2])
            np.testing.assert_array_equal(output[index,:,:,1],output[index,:,:,2])
        else:
            np.testing.assert_array_equal(output[index,:,:,0],_crop(oldest,(96+20*index,96+20*index),64))
    with pytest.raises(ValueError,match="align"):
        make_patches([gray],boxes,align="unknown")


def fake_runner():
    class Net:
        def setInput(self,blob):
            self.blob = blob
        def forward(self):
            return self.blob.mean(axis=(1,2,3))/255
    runner = BranchFilter.__new__(BranchFilter)
    runner.net, runner.session = Net(), None
    runner.calls, runner.total_ms = 0, 0.0
    return runner


def test_score_confidence_cap_and_alignment_passthrough(monkeypatch):
    import primesol.branchfilter as runtime
    runner = fake_runner()
    gray = np.random.default_rng(9).integers(0,256,(256,256),np.uint8)
    boxes = np.array([[30+5*i,30,50+5*i,50] for i in range(5)])
    uncapped = runner.score([gray],boxes)
    original = runtime.make_patches
    calls = []
    def capture(frames,boxes,prev_shift=None,align="local"):
        calls.append((boxes.copy(),prev_shift,align))
        return original(frames,boxes,prev_shift,align)
    monkeypatch.setattr(runtime,"make_patches",capture)
    actual = runner.score([gray],boxes,conf=[.1,.9,.8,.9,.2],max_boxes=2,
                          align="global",prev_shift=(2,3))
    assert runner.last_capped is True
    assert np.flatnonzero(np.isfinite(actual)).tolist() == [1,3]
    np.testing.assert_array_equal(actual[[1,3]],uncapped[[1,3]])
    np.testing.assert_array_equal(calls[-1][0],boxes[[1,3]])
    assert calls[-1][1:] == ((2,3),"global")
    first = runner.score([gray],boxes,max_boxes=2)
    assert np.flatnonzero(np.isfinite(first)).tolist() == [0,1]
    assert np.isnan(runner.score([gray],boxes,max_boxes=0)).all()
    runner.score([gray],boxes,max_boxes=5)
    assert runner.last_capped is False
    assert runner.score([gray],[],max_boxes=0).shape == (0,)
    assert runner.last_capped is False
    for invalid in (-1,1.5,True):
        with pytest.raises(ValueError,match="max_boxes"):
            runner.score([gray],boxes,max_boxes=invalid)
    with pytest.raises(ValueError,match="conf"):
        runner.score([gray],boxes,conf=[1,2])


def test_jitter_before_quantization():
    mining = load_script("cnn_make_patches")
    class RNG:
        def uniform(self,low,high,size=None):
            return np.array([low,high]) if size else 1.3
    box = np.array([100,100,120,120],float)  # raw window 40; 1.3x -> 52 -> 64.
    jitter = mining.jitter_box(box,RNG())
    np.testing.assert_allclose((jitter[:2]+jitter[2:])/2,[104,116])
    np.testing.assert_allclose(2*(jitter[2:]-jitter[:2]),[52,52])
    assert window_side(jitter) == 64


def test_mining_provenance_and_recrop_exact_selection(tmp_path,monkeypatch):
    from types import SimpleNamespace
    mining = load_script("cnn_make_patches")
    data, old, new = (tmp_path/name for name in ("data","old","new"))
    paths = []
    for n in (1,2,3):
        path = data/"images/train"/f"rec_frame_{n}.png"
        path.parent.mkdir(parents=True,exist_ok=True)
        assert cv2.imwrite(str(path),np.full((128,128),n*30,np.uint8))
        label = data/"labels/train"/(path.stem+".txt")
        label.parent.mkdir(parents=True,exist_ok=True)
        label.write_text("0 .5 .5 .2 .2\n")
        paths.append(path)
    old.mkdir()
    new.mkdir()
    mapping = {p.stem:("rec","train","video") for p in paths}
    # Exercise mining selection and saving without a detector dependency.
    monkeypatch.setattr(mining,"prediction_cache",lambda *a: {p.name:[] for p in paths})
    args = SimpleNamespace(data=data,out=old,limit=0,jitters=2,recrop_from=old)
    mining.build_split("train",paths,mapping,args,np.random.default_rng(1))
    (old/"yolo_preds_train.json").write_text('{"cached":true}')
    with np.load(old/"train.npz",allow_pickle=False) as saved:
        original = {key:saved[key] for key in saved.files}
    assert original["box"].dtype == np.float32
    assert original["box"].shape == (len(original["y"]),4)
    assert set(original["src"]) == {p.relative_to(data).as_posix() for p in paths}
    def forbidden(*args):
        pytest.fail("recrop ran mining/YOLO")
    monkeypatch.setattr(mining,"prediction_cache",forbidden)
    monkeypatch.setattr(mining,"jitter_box",forbidden)
    def changed_crops(frames,boxes):
        return np.full((len(boxes),64,64,3),177,np.uint8)
    monkeypatch.setattr(mining,"make_patches",changed_crops)
    args.out = new
    mining.recrop_split("train",paths,mapping,args)
    with np.load(new/"train.npz",allow_pickle=False) as saved:
        assert np.all(saved["X"] == 177)
        for key in original.keys()-{"X"}:
            np.testing.assert_array_equal(saved[key],original[key])
    assert (new/"yolo_preds_train.json").read_bytes() == (old/"yolo_preds_train.json").read_bytes()
    # Re-crop uses the entire split for temporal context even when selected sources are sparse.
    observed = []
    def capture(frames,boxes):
        observed.append([int(f[0,0]) for f in frames])
        return changed_crops(frames,boxes)
    monkeypatch.setattr(mining,"make_patches",capture)
    mining.recrop_split("train",paths,mapping,args)
    assert [30,60,90] in observed


def test_eval_gating_cap_nan_and_per_rule_timing(tmp_path):
    from types import SimpleNamespace
    evaluation = load_script("eval_branchfilter")
    video = tmp_path/"synthetic.avi"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),30,(64,64))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.full((64,64,3),100,np.uint8))
    writer.release()
    class Tensor:
        def __init__(self,value):
            self.value = np.asarray(value,np.float32)
        def cpu(self):
            return self
        def numpy(self):
            return self.value
    conf = np.r_[.9,.5,np.linspace(.05,.49,22)].astype(np.float32)
    class Detector:
        calls = 0
        def predict(self,*args,**kwargs):
            n = 24 if self.calls == 0 else 0
            self.calls += 1
            return [SimpleNamespace(boxes=SimpleNamespace(
                xyxy=Tensor(np.full((n,4),[10,10,20,20])),conf=Tensor(conf[:n])))]
    detector = Detector()
    class Filter:
        last_ms = .25
        def __init__(self):
            self.calls = []
        def score(self,frames,boxes,conf,max_boxes,align,prev_shift):
            self.calls.append((conf.copy(),max_boxes,align,prev_shift))
            self.last_capped = len(boxes) > max_boxes
            scores = np.full(len(boxes),np.nan,np.float32)
            scores[np.argsort(-conf,kind="stable")[:max_boxes]] = .8
            return scores
    runner, one = Filter(), Filter()
    filters = {"B":(runner,.7),"G":(runner,.7),"GG":(runner,.7),"B1":(one,.7)}
    args = SimpleNamespace(out=tmp_path,no_gt=True,max_frames=2,device="cpu")
    rows,durations,patches = evaluation.evaluate("seq",video,None,args,filters,lambda:detector,"hash")
    by_rule = {r["rule"]:r for r in rows}
    for rule,count in (("B",20),("G",22),("GG",22),("B1",20)):
        assert by_rule[rule]["boxes"] == count
        assert by_rule[rule]["cap_hit_pct"] == 50
        assert by_rule[rule]["timing_patch_count"] == patches[rule] == 20
        assert by_rule[rule]["cnn_ms_patch"] == .025
        assert by_rule[rule]["fp_removed"] is None
    assert [c[2] for c in runner.calls] == ["local","local","global"]*2
    assert len(runner.calls[0][0]) == 24
    assert len(runner.calls[1][0]) == len(runner.calls[2][0]) == 22
    assert all(np.all(c[0] < .5) for c in (runner.calls[1],runner.calls[2]))
    with np.load(tmp_path/"scored_seq.npz") as scored:
        assert np.isfinite(scored["boxes"][:,6]).sum() == 20
        np.testing.assert_array_equal(scored["boxes"][:,5],conf)
    with np.load(tmp_path/"scored_G_seq.npz") as scored:
        assert np.isnan(scored["boxes"][:4,6]).all()  # 2 bypassed + 2 capped low-conf boxes.
        assert np.isfinite(scored["boxes"][:,6]).sum() == 20
    overall = evaluation.aggregate_rows(rows,durations,filters)
    assert all(r["fp_removed"] is None and r["tp_lost"] is None for r in overall[1:])
    assert all(r["cap_hit_pct"] == 50 for r in overall[1:])


def test_recrop_cli_preserves_metadata_and_stats_without_weights(tmp_path,monkeypatch):
    import hashlib
    import json
    mining = load_script("cnn_make_patches")
    data, old, out = (tmp_path/name for name in ("data","old","out"))
    data.mkdir()
    old.mkdir()
    groups = {}
    for split in ("train","val"):
        path = data/f"images/{split}/{split}.png"
        path.parent.mkdir(parents=True)
        assert cv2.imwrite(str(path),np.full((128,128),50,np.uint8))
        groups[split] = dict(split=split,members=[dict(output_stem=split)])
        np.savez_compressed(old/f"{split}.npz",X=np.zeros((1,64,64,3),np.uint8),
                            box=np.array([[30,30,70,70]],np.float32),
                            src=np.array([f"images/{split}/{split}.png"]),y=np.array([1],np.uint8),
                            is_seq=np.array([False]),group=np.array([split]),
                            size=np.array([40],np.float32),neg_type=np.array(["positive"]),
                            meta=np.array('{"custom":"retained"}'))
    (data/"split_report.json").write_text(json.dumps(dict(groups=groups)))
    manifest_hash = hashlib.sha256((data/"split_report.json").read_bytes()).hexdigest()
    stats = dict(train=dict(patches=1),val=dict(patches=1),seed=123,jitters=4,
                 split_report_sha256=manifest_hash)
    (old/"stats.json").write_text(json.dumps(stats))
    monkeypatch.setattr(sys,"argv",["cnn_make_patches.py","--data",str(data),"--out",str(out),
                                    "--recrop-from",str(old),"--weights",str(tmp_path/"missing.pt")])
    mining.main()
    for split in ("train","val"):
        with np.load(old/f"{split}.npz") as before, np.load(out/f"{split}.npz") as after:
            assert np.all(after["X"] == 50)
            for key in before.files:
                if key != "X":
                    np.testing.assert_array_equal(after[key],before[key])
    actual = json.loads((out/"stats.json").read_text())
    assert actual["recropped"] is True
    for key,value in stats.items():
        assert actual[key] == value


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_export_guard_rejects_nonfinite_scores(monkeypatch, bad):
    training = load_script("cnn_train")
    class SelectedCheckpoint:
        def to(self, device):
            assert device == "cpu"
            return self
    monkeypatch.setattr(training, "predict", lambda model, loader, device: np.array([.5], np.float32))
    with pytest.raises(ValueError, match="finite scores"):
        training.validate_export_scores(SelectedCheckpoint(), [], np.array([bad]), np.array([.5]))
    with pytest.raises(ValueError, match="finite scores"):
        training.validate_export_scores(SelectedCheckpoint(), [], np.array([.5]), np.array([bad]))
