"""Offline regression tests for weight downloads."""
import hashlib
import io
import json
from email.message import Message
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import download_weights as dw


class Response(io.BytesIO):
    def __init__(self, data, content_range=None):
        super().__init__(data)
        self.status = 206 if content_range else 200
        self.headers = Message()
        self.headers["Content-Type"] = "application/octet-stream"
        if content_range:
            self.headers["Content-Range"] = content_range


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sample.zip"
        self.part = self.path.with_suffix(".zip.part")
        self.spec = {"bytes": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest()}

    def test_selection(self):
        manifest = json.loads((dw.STEPS / "weights.json").read_text())
        ids = json.loads((dw.STEPS / "drive_ids.json").read_text())
        self.assertEqual(set(ids), set(manifest))
        self.assertEqual(len(set(ids.values())), 10)
        with patch.object(dw, "fetch") as fetch:
            dw.download(self.path.parent, minimal=True)
            self.assertEqual([c.args[0].name for c in fetch.call_args_list],
                             ["07_fusion.zip", "10_matcher.npz"])

    def test_resume_and_skip(self):
        self.part.write_bytes(b"abc")
        with patch.object(dw, "urlopen", return_value=Response(b"def", "bytes 3-5/6")) as get:
            dw.fetch(self.path, self.spec, "id")
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
            dw.fetch(self.path, self.spec, "id")
            self.assertEqual(get.call_count, 1)
        self.assertFalse(self.part.exists())
        self.assertEqual(self.path.read_bytes(), b"abcdef")

    def test_range_ignored(self):
        self.part.write_bytes(b"abc")
        with patch.object(dw, "urlopen", return_value=Response(b"abcdef")):
            dw.fetch(self.path, self.spec, "id")
        self.assertEqual(self.path.read_bytes(), b"abcdef")

    def test_refuse_wrong_range(self):
        self.part.write_bytes(b"abc")
        with patch.object(dw, "urlopen", return_value=Response(b"def", "bytes 0-2/6")):
            with self.assertRaises(ValueError):
                dw.fetch(self.path, self.spec, "id")
        self.assertEqual(self.part.read_bytes(), b"abc")

    def test_corruption(self):
        with patch.object(dw, "urlopen", return_value=Response(b"broken")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dw.fetch(self.path, self.spec, "id")
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "Existing file"):
            dw.fetch(self.path, self.spec, "id")
        self.assertEqual(self.path.read_bytes(), b"broken")

    def test_interrupted_stream_retries(self):
        responses = [Response(b"abc"), Response(b"def", "bytes 3-5/6")]
        with patch.object(dw, "urlopen", side_effect=responses) as get, patch.object(dw.time, "sleep"):
            dw.fetch(self.path, self.spec, "id")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.path.read_bytes(), b"abcdef")

    def test_html_is_not_saved(self):
        page = Response(b"<html>")
        page.headers.replace_header("Content-Type", "text/html")
        with patch.object(dw, "urlopen", return_value=page):
            with self.assertRaisesRegex(ValueError, "web page"):
                dw.fetch(self.path, self.spec, "id")
        self.assertFalse(self.part.exists())
        self.assertFalse(self.path.exists())
