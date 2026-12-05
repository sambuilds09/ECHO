"""Tests for the real-data pipeline: recorder -> labelling -> training gates.

Uses a stub detector (standard frames() contract) so no camera is needed,
and tmp_path dirs so the real data/training/raw/ is never touched.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "edge"))

from common import Detection                     # noqa: E402
from record_sequences import record, MIN_OBS     # noqa: E402
import dataset as ds                             # noqa: E402


class _Frame:
    width, height = 640, 480


class StubDetector:
    """Emits two episodes separated by a quiet gap > GAP_S."""

    def __init__(self, episodes):
        self.episodes = episodes  # list of (t_start, t_end, n_obs_per_tick)

    def frames(self):
        for (t0, t1, cls) in self.episodes:
            t = t0
            while t <= t1:
                det = Detection(cls=cls, conf=0.9, bbox=(300, 280, 60, 80))
                yield t, _Frame(), [(1, det)]
                t += 0.5
        # trailing quiet frames so the last episode flushes via gap
        yield t1 + 10, _Frame(), []


def _record(tmp_path, episodes, session="t_sess"):
    det = StubDetector(episodes)
    n = record(det, session_id=session, camera_id="cam_t",
               source_kind="real_camera", notes="unit test",
               out_dir=tmp_path)
    return n, sorted(tmp_path.glob("*.json"))


def test_recorder_schema_and_episode_cut(tmp_path):
    n, files = _record(tmp_path, [(0, 12, "backpack"), (30, 42, "backpack")])
    assert n == 2 and len(files) == 2
    seq = json.loads(files[0].read_text())
    # required metadata per spec
    assert seq["sequence_id"].startswith("real_t_sess_")
    assert seq["source"] == "real_camera"
    assert seq["camera_id"] == "cam_t"
    assert seq["session_id"] == "t_sess"
    assert seq["resolution"] == "640x480"
    assert seq["label"] is None                       # unlabelled until human
    assert seq["metadata"]["synthetic"] is False
    assert "recorded_at_unix" in seq
    assert len(seq["frames"]) >= MIN_OBS
    # relative timestamps starting near 0
    assert seq["frames"][0]["timestamp"] < 1.0


def test_recorder_discards_tiny_episodes(tmp_path):
    # 3 obs << MIN_OBS -> discarded
    n, files = _record(tmp_path, [(0, 1.0, "backpack")])
    assert n == 0 and files == []


def test_real_loader_excludes_unlabelled_and_synthetic(tmp_path):
    _record(tmp_path, [(0, 12, "backpack")])
    # unlabelled -> excluded
    assert list(ds.load_real_sequences(tmp_path)) == []
    path = next(tmp_path.glob("*.json"))
    seq = json.loads(path.read_text())
    # model-labelled (not human) -> still excluded
    seq["label"] = "OBJECT_STATIONARY"
    seq["metadata"]["labeled_by"] = "model"
    path.write_text(json.dumps(seq))
    assert list(ds.load_real_sequences(tmp_path)) == []
    # human label -> included
    seq["metadata"]["labeled_by"] = "human"
    path.write_text(json.dumps(seq))
    got = list(ds.load_real_sequences(tmp_path))
    assert len(got) == 1 and got[0]["label"] == "OBJECT_STATIONARY"
    # synthetic-marked record in raw/ -> never loaded as real
    seq["metadata"]["synthetic"] = True
    path.write_text(json.dumps(seq))
    assert list(ds.load_real_sequences(tmp_path)) == []


def test_label_cli_rejects_invalid_class(tmp_path, monkeypatch):
    _record(tmp_path, [(0, 12, "backpack")])
    import label as label_mod
    monkeypatch.setattr(label_mod, "RAW_DIR", tmp_path)
    monkeypatch.setattr(label_mod, "LABELS_CSV", tmp_path / "labels_real.csv")
    seq_id = next(tmp_path.glob("*.json")).stem
    with pytest.raises(SystemExit):
        label_mod.cmd_label(seq_id, "NOT_A_CLASS", "")


def test_label_cli_writes_human_label(tmp_path, monkeypatch):
    _record(tmp_path, [(0, 12, "backpack")])
    import label as label_mod
    monkeypatch.setattr(label_mod, "RAW_DIR", tmp_path)
    monkeypatch.setattr(label_mod, "LABELS_CSV", tmp_path / "labels_real.csv")
    seq_id = next(tmp_path.glob("*.json")).stem
    label_mod.cmd_label(seq_id, "UNKNOWN", "test note")
    seq = json.loads((tmp_path / f"{seq_id}.json").read_text())
    assert seq["label"] == "UNKNOWN"
    assert seq["metadata"]["labeled_by"] == "human"
    assert (tmp_path / "labels_real.csv").exists()


def test_real_training_refuses_insufficient_data(tmp_path):
    ok, why = ds.real_data_sufficient(
        {"n_labelled": 1, "n_sessions": 1, "per_class": {"UNKNOWN": 1}})
    assert not ok and "1" in why
    with pytest.raises(RuntimeError, match="insufficient"):
        ds.build_real_arrays(tmp_path)
