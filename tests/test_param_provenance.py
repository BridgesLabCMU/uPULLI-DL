import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest


def test_resolveProcessedPath_handles_windows_backslashes_and_keeps_confinement(tmp_path):
    from biofilm_embeddings.embeddings.extractor import resolveProcessedPath

    target = tmp_path / 'A10_02_processed.tif'
    target.write_bytes(b'dummy')

    winStored = r'B:/Drew_Kleb/Initial Transposon Screening/Plate 41\250903_Plate 1\processedImages\A10_02_processed.tif'
    resolved = resolveProcessedPath(str(tmp_path), winStored)
    assert os.path.samefile(resolved, str(target))

    # Traversal / symlink escape still blocked
    outside = tmp_path.parent / 'secret_outside.tif'
    outside.write_bytes(b'secret')
    link = tmp_path / 'escape_processed.tif'
    link.symlink_to(outside)
    assert resolveProcessedPath(str(tmp_path), r'C:\foo\escape_processed.tif') == ''
    assert resolveProcessedPath(str(tmp_path), r'C:\foo\..') == ''


def test_state_save_stamps_version_and_preserves_outputDir_and_reports_dropped(tmp_path):
    from biofilm_embeddings.gui.state import AppState

    s1 = AppState()
    s1.set('outputDir', '/mnt/phenotyper/run1')
    s1.set('lastBrowseDir', '/mnt/bridgeslab/plates')
    s1.set('blockDiam', 201)

    cfg = tmp_path / 'experiment_config.json'
    s1.save(str(cfg))

    saved = json.loads(cfg.read_text())
    assert '_pipelineVersion' in saved
    assert saved['_pipelineVersion']['version']
    assert saved['outputDir'] == '/mnt/phenotyper/run1'
    assert saved['lastBrowseDir'] == '/mnt/bridgeslab/plates'

    s2 = AppState()
    dropped = s2.load(str(cfg))
    assert dropped == []
    assert s2.get('outputDir') == '/mnt/phenotyper/run1'
    assert s2.get('lastBrowseDir') == '/mnt/bridgeslab/plates'
    assert s2.get('blockDiam') == 201

    badCfg = tmp_path / 'bad.json'
    badCfg.write_text(json.dumps({'blockDiam': 151, 'fixed_thresh': 0.03}))
    dropped2 = s2.load(str(badCfg))
    assert dropped2 == ['fixed_thresh']


def test_parameters_tab_load_mag_override_syncs_state_and_commits_pending():
    from PySide6.QtWidgets import QApplication
    from biofilm_embeddings.gui.state import AppState
    from biofilm_embeddings.gui.tabs.parameters import ParametersTab

    app = QApplication.instance() or QApplication([])
    assert app is not None
    state = AppState()
    state.set('magParams', {
        '_02': {'blockDiam': 201, 'fixedThresh': 0.025, 'dustCorrection': False}
    })
    tab = ParametersTab(state)

    assert tab.blockDiam.keyboardTracking() is False

    idx = tab.magOverrideCombo.findData('_02')
    assert idx >= 0
    tab.magOverrideCombo.setCurrentIndex(idx)
    tab._loadMagOverride()

    assert state.get('blockDiam') == 201
    assert state.get('fixedThresh') == pytest.approx(0.025)
    assert state.get('dustCorrection') is False

    tab.nasMirrorDir.setText('  /mnt/phenotyper/mirror  ')
    tab.commitPendingEdits()
    assert state.get('nasMirrorDir') == '/mnt/phenotyper/mirror'


def test_atomicTorchSave_roundtrips_cleanly(tmp_path):
    torch = pytest.importorskip('torch')
    from biofilm_embeddings.embeddings.extractor import _atomicTorchSave, loadCache

    dest = tmp_path / 'batch_0000.pt'
    _atomicTorchSave({'cls': torch.ones((2, 3, 4)), 'wells': ['A1', 'A2']}, dest)
    assert dest.exists()
    assert not (tmp_path / 'batch_0000.pt.tmp').exists()
    loaded = loadCache(dest)
    assert loaded['wells'] == ['A1', 'A2']
    assert tuple(loaded['cls'].shape) == (2, 3, 4)
