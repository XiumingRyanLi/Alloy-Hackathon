"""Alloy Storage upload wrapper (the SDK client is injected; no network)."""

import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from framesafe.alloy_upload import AlloyConfigError, storage_path, upload_run


class FakeStore:
    def __init__(self):
        self.calls = []

    def upload_folder(self, folder, path, overwrite):
        self.calls.append((folder, path, overwrite))
        return SimpleNamespace(prefix=f"uploads/sdk-uploads/{path}/",
                               files=[SimpleNamespace(key=f"uploads/sdk-uploads/{path}/metadata.json")])


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "tidybot_corner-camera-123"
        self.folder.mkdir()
        (self.folder / "metadata.json").write_text("{}")

    def tearDown(self):
        self.tmp.cleanup()

    def test_storage_path(self):
        self.assertEqual(storage_path(self.folder), "framesafe/runs/tidybot_corner-camera-123")

    def test_upload_uses_folder_and_never_overwrites(self):
        store = FakeStore()

        @contextmanager
        def connect():
            yield store

        with mock.patch.dict(os.environ, {"ALLOY_API_KEY": "k", "ALLOY_DATA_URL": "https://x"}):
            result = upload_run(self.folder, connect=connect)
        self.assertEqual(store.calls, [(str(self.folder), "framesafe/runs/tidybot_corner-camera-123", False)])
        self.assertEqual(result["prefix"], "uploads/sdk-uploads/framesafe/runs/tidybot_corner-camera-123/")
        self.assertEqual(len(result["keys"]), 1)

    def test_missing_credentials(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(AlloyConfigError) as raised:
                upload_run(self.folder, connect=lambda: None)
        self.assertIn("ALLOY_API_KEY", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
