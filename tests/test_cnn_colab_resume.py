"""Fresh-runtime notebook resume must not re-mine completed model sets."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/train_cnn_colab.ipynb'


def notebook_parts():
    cells = json.loads(NOTEBOOK.read_text())['cells']
    mining = next(''.join(c['source']) for c in cells if 'SAVED_PATCHES =' in ''.join(c.get('source', [])))
    training = next(''.join(c['source']) for c in cells if 'def valid_model(' in ''.join(c.get('source', [])))
    validator = next(node for node in ast.parse(training).body if isinstance(node, ast.FunctionDef) and node.name == 'valid_model')
    return mining, compile(ast.Module(body=[validator], type_ignores=[]), 'notebook_validator', 'exec')


def saved_model(root, frames):
    directory = root / 'cnn/runs' / f'f{frames}'
    directory.mkdir(parents=True)
    names = ['model.onnx', 'model_batch16.onnx', 'calib_500.npy', 'best.pt', 'train.log']
    hashes = {}
    for name in names:
        payload = f'verified artifact {frames} {name}'.encode()
        (directory / name).write_bytes(payload)
        if name.endswith('.onnx'):
            hashes[name] = hashlib.sha256(payload).hexdigest()
    (directory / 'model_card.json').write_text(json.dumps({'frames': frames, 'threshold_source': 'Fara val only',
                                                          'threshold': .2, 'metrics': {'recall': .98}, 'onnx_sha256': hashes}))
    return directory


def run_mining_cell(tmp_path, corrupt=None):
    root = tmp_path / 'drive/primesol'
    saved_model(root, 3)
    one = saved_model(root, 1)
    if corrupt == 'missing_card':
        (one / 'model_card.json').unlink()
    elif corrupt == 'wrong_hash':
        (one / 'model.onnx').write_bytes(b'changed artifact')
    elif corrupt == 'missing_artifact':
        (one / 'best.pt').unlink()
    mining, validator = notebook_parts()
    artifacts = ['model.onnx', 'model_batch16.onnx', 'calib_500.npy', 'best.pt', 'train.log']
    environment = {'json': json, 'hashlib': hashlib, 'ARTIFACTS': artifacts}
    exec(validator, environment)
    valid_model = environment['valid_model']
    sync = SimpleNamespace(completed_models_ready=lambda: all(valid_model(root / 'cnn/runs' / f'f{f}', f) for f in (3, 1)))
    calls = []

    class MiningRequested(Exception):
        pass

    def request_mining(command, **kwargs):
        calls.append(command)
        raise MiningRequested  # Never launch training/detection in this test.

    environment.update(ROOT=root, CONTENT=tmp_path / 'content', CODE=tmp_path / 'code',
                       DATASET=tmp_path / 'fara_train_val', WEIGHTS=tmp_path / 'detector.pt',
                       sys=SimpleNamespace(executable='python'), zipfile=zipfile, cnn_drive_sync=sync,
                       subprocess=SimpleNamespace(run=request_mining))
    if corrupt is None:
        exec(compile(mining, 'notebook_mining', 'exec'), environment)
        assert not calls
        assert not (tmp_path / 'content/cnn_out').exists()
    else:
        with pytest.raises(MiningRequested):
            exec(compile(mining, 'notebook_mining', 'exec'), environment)
        assert len(calls) == 1
        command = calls[0]
        assert command[command.index('--data') + 1] == str(tmp_path / 'fara_train_val')
        assert command[command.index('--det-conf') + 1] == '0.001'


def test_both_completed_models_skip_mining_without_local_patches(tmp_path):
    run_mining_cell(tmp_path)


@pytest.mark.parametrize('corrupt', ['missing_card', 'wrong_hash', 'missing_artifact'])
def test_partial_or_corrupt_model_preserves_full_train_val_mining(tmp_path, corrupt):
    run_mining_cell(tmp_path, corrupt)
