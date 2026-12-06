"""Phase 17 tests: CameraSource (video file, invalid source, status reporting)
and MODEL-mode configuration parsing. No physical camera required."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from camera_source import CameraSource

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def test_video(tmp_path_factory):
    """Tiny synthetic mp4: 30 frames, 320x240, moving rectangle."""
    path = str(tmp_path_factory.mktemp("vid") / "test.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(30):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (10 + i * 5, 60), (80 + i * 5, 160), (0, 255, 0), -1)
        vw.write(frame)
    vw.release()
    return path


def test_video_file_source_reads_and_reports(test_video):
    cam = CameraSource(test_video)
    assert cam.state.connected
    assert cam.state.status == "connected"
    assert (cam.state.width, cam.state.height) == (320, 240)
    assert cam.state.capture_fps == pytest.approx(10, abs=1)
    frames = 0
    while (f := cam.read()) is not None:
        assert f.shape == (240, 320, 3)
        frames += 1
    assert frames == 30
    assert cam.state.status == "ended"          # EOF reported, not crashed
    cam.release()


def test_video_file_loops_when_requested(test_video):
    cam = CameraSource(test_video, loop_file=True)
    for _ in range(45):                          # longer than the file
        assert cam.read() is not None
    assert cam.state.frames_read == 45
    cam.release()


def test_invalid_source_does_not_crash():
    cam = CameraSource("/nonexistent/nope.mp4", max_reconnects=1)
    assert cam.state.connected is False
    assert cam.state.status == "disconnected"
    assert cam.state.last_error
    assert cam.read() is None                    # still no exception
    sd = cam.status_dict()
    assert sd["connected"] is False and sd["source"].endswith("nope.mp4")


def test_integer_string_source_parsed():
    cam = CameraSource("0", max_reconnects=0)    # device may not exist in CI:
    assert cam.source == 0                       # parsing is what we assert
    cam.release()


def test_detector_env_configuration(monkeypatch, test_video):
    """MODEL-mode config comes from env without code changes (Phase 13)."""
    monkeypatch.setenv("YOLO_CONFIDENCE", "0.5")
    monkeypatch.setenv("YOLO_PERSON_CONFIDENCE", "0.45")
    monkeypatch.setenv("YOLO_IMGSZ", "960")
    monkeypatch.setenv("PROCESS_FPS", "2")
    monkeypatch.setenv("COMPUTE_DEVICE", "cpu")
    try:
        from detector import YoloByteTrackDetector
        det = YoloByteTrackDetector(source=test_video)
    except ImportError:
        pytest.skip("ultralytics not installed")
    assert det.conf == 0.5
    assert det.person_conf == 0.45
    assert det.imgsz == 960
    assert det.process_fps == 2
    assert det.device == "cpu"
    det.camera.release()
