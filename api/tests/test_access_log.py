"""Successful polling requests don't fill the log; everything else is still logged."""
import logging

import pytest

pytest.importorskip("usearch")
pytest.importorskip("cv2")

import main  # noqa: F401 -- installs the filter


@pytest.mark.parametrize("method,path,status,shown", [
    ("GET", "/health?plugin_version=1", 200, False),
    ("GET", "/identify/gallery/32/status", 200, False),
    ("GET", "/identify/gallery/32/status", 503, True),
    ("POST", "/identify/gallery/32/start", 200, True),
    ("GET", "/queue", 200, True),
])
def test_polling_is_hidden(method, path, status, shown):
    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d', ("127.0.0.1:1", method, path, "1.1", status), None)
    assert bool(logging.getLogger("uvicorn.access").filter(record)) is shown
