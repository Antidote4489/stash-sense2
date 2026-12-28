"""The face models and the performer database are loaded and unloaded separately."""
import threading
from unittest.mock import MagicMock

import pytest

pytest.importorskip("usearch")
pytest.importorskip("cv2")

import identification_router as router
import main
from resource_manager import ResourceManager


def test_unloading_the_models_keeps_the_database_and_frees_the_sessions(monkeypatch):
    mgr = ResourceManager()
    detector, recognizer = MagicMock(), MagicMock()
    monkeypatch.setattr(main, "get_resource_manager", lambda: mgr)
    monkeypatch.setattr(main, "_face_models_dir", lambda: None)
    monkeypatch.setattr(main, "FaceDetector", lambda models_dir: detector)
    monkeypatch.setattr(router, "_recognizer", recognizer)
    monkeypatch.setattr(router, "_detector", None)
    mgr.register(main.FACE_MODELS_RESOURCE, main._load_face_models, main._unload_face_models)

    mgr.require(main.FACE_MODELS_RESOURCE)
    detector.load.assert_called_once()
    recognizer.use_detector.assert_called_once_with(detector)

    # In a thread: the unloader runs under the manager's lock, so calling the manager again would hang
    thread = threading.Thread(target=mgr.unload, args=(main.FACE_MODELS_RESOURCE,), daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    detector.unload.assert_called_once()
    assert router._detector is None and router._recognizer is recognizer
