import unittest
from unittest.mock import MagicMock, patch
import sys
import os
import json
import tempfile
import time
import datetime
import re

# Mock external deps before fstt import (same pattern as test_vad_segmentation.py)
gi = MagicMock()
sys.modules["gi"] = gi
sys.modules["gi.repository"] = MagicMock()
sys.modules["gi.repository.Gtk"] = MagicMock()
sys.modules["gi.repository.GtkLayerShell"] = MagicMock()
sys.modules["gi.repository.Gdk"] = MagicMock()
sys.modules["gi.repository.GLib"] = MagicMock()
sys.modules["onnx_asr"] = MagicMock()
sys.modules["sounddevice"] = MagicMock()
sys.modules["optimum"] = MagicMock()
sys.modules["optimum.onnxruntime"] = MagicMock()
sys.modules["transformers"] = MagicMock()
sys.modules["httpx"] = MagicMock()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import fstt as _fstt_module
from fstt import StreamingSession, TranscriptAssembler, AppSettings


class TestStreamingSession(unittest.TestCase):
    """Unit tests for StreamingSession (Phase 2 Plan 1)."""

    def test_make_session_id_format(self):
        """ID matches r"^\\d{8}-\\d{6}-[0-9a-f]{4}$" and uses UTC timestamp."""
        fixed_dt = datetime.datetime(2026, 5, 7, 14, 30, 22)
        with patch("fstt.datetime.datetime") as mock_dt:
            mock_dt.utcnow.return_value = fixed_dt
            # strftime is a real method on a real datetime; use side_effect
            mock_dt.utcnow.return_value = fixed_dt
            sid = StreamingSession.make_session_id()
        self.assertRegex(sid, r"^\d{8}-\d{6}-[0-9a-f]{4}$")
        self.assertTrue(sid.startswith("20260507-143022-"))

    def test_make_session_id_uniqueness(self):
        """100 successive calls produce at least 95 distinct ids."""
        ids = {StreamingSession.make_session_id() for _ in range(100)}
        self.assertGreaterEqual(len(ids), 95)

    def test_init_sets_paths(self):
        """__init__ sets session_id, session_dir, jsonl_path, final_path correctly."""
        session = StreamingSession("/tmp/x", "20260507-143022-a3f7")
        self.assertEqual(session.session_id, "20260507-143022-a3f7")
        self.assertEqual(session.session_dir, "/tmp/x/20260507-143022-a3f7")
        self.assertEqual(
            session.jsonl_path, "/tmp/x/20260507-143022-a3f7/transcript.jsonl"
        )
        self.assertEqual(session.final_path, "/tmp/x/20260507-143022-a3f7/final.txt")

    def test_create_dirs_makes_session_dir(self):
        """create_dirs creates session_dir; second call does not raise."""
        with tempfile.TemporaryDirectory() as base:
            session = StreamingSession(base, "abc")
            session.create_dirs()
            self.assertTrue(os.path.isdir(os.path.join(base, "abc")))
            # Second call must not raise (exist_ok=True)
            session.create_dirs()
            self.assertTrue(os.path.isdir(os.path.join(base, "abc")))

    def test_seg_wav_path_zero_padded(self):
        """seg_wav_path zero-pads index to 3 digits."""
        session = StreamingSession("/tmp/x", "sid")
        self.assertTrue(session.seg_wav_path(0).endswith("/seg-000.wav"))
        self.assertTrue(session.seg_wav_path(7).endswith("/seg-007.wav"))
        self.assertTrue(session.seg_wav_path(123).endswith("/seg-123.wav"))

    def test_cleanup_keeps_last_n_by_mtime(self):
        """cleanup keeps the N most recently mtime-modified subdirectories."""
        with tempfile.TemporaryDirectory() as base:
            names = ["s1", "s2", "s3", "s4", "s5"]
            for n in names:
                os.makedirs(os.path.join(base, n))
            # Force mtimes ascending: s1 oldest, s5 newest
            for i, n in enumerate(names):
                ts = 1_000_000_000 + i * 100
                os.utime(os.path.join(base, n), (ts, ts))
            StreamingSession.cleanup_old_sessions(base, keep_last=2)
            self.assertFalse(os.path.exists(os.path.join(base, "s1")))
            self.assertFalse(os.path.exists(os.path.join(base, "s2")))
            self.assertFalse(os.path.exists(os.path.join(base, "s3")))
            self.assertTrue(os.path.isdir(os.path.join(base, "s4")))
            self.assertTrue(os.path.isdir(os.path.join(base, "s5")))

    def test_cleanup_skips_when_fewer_than_n(self):
        """With 3 subdirs and keep_last=10, all 3 remain."""
        with tempfile.TemporaryDirectory() as base:
            for n in ("a", "b", "c"):
                os.makedirs(os.path.join(base, n))
            StreamingSession.cleanup_old_sessions(base, keep_last=10)
            self.assertTrue(os.path.isdir(os.path.join(base, "a")))
            self.assertTrue(os.path.isdir(os.path.join(base, "b")))
            self.assertTrue(os.path.isdir(os.path.join(base, "c")))

    def test_cleanup_ignores_non_directories(self):
        """Cleanup operates only on directories; regular files are untouched."""
        with tempfile.TemporaryDirectory() as base:
            os.makedirs(os.path.join(base, "subdir"))
            file_path = os.path.join(base, "regular.txt")
            with open(file_path, "w") as f:
                f.write("hello")
            StreamingSession.cleanup_old_sessions(base, keep_last=0)
            self.assertFalse(os.path.exists(os.path.join(base, "subdir")))
            self.assertTrue(os.path.isfile(file_path))

    def test_cleanup_logs_failure_does_not_raise(self):
        """If shutil.rmtree raises on one dir, subsequent dirs continue and log() is called."""
        with tempfile.TemporaryDirectory() as base:
            for n in ("a", "b", "c"):
                os.makedirs(os.path.join(base, n))
            # Force ascending mtimes
            for i, n in enumerate(("a", "b", "c")):
                ts = 1_000_000_000 + i * 100
                os.utime(os.path.join(base, n), (ts, ts))
            # First call raises, second and third succeed
            real_rmtree = _fstt_module.shutil.rmtree
            calls = {"n": 0}

            def flaky_rmtree(path, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("fake permission denied")
                return real_rmtree(path, *args, **kwargs)

            with patch("fstt.shutil.rmtree", side_effect=flaky_rmtree) as mock_rm:
                with patch("fstt.log") as mock_log:
                    # keep_last=0 -> all three dirs are deletion candidates
                    StreamingSession.cleanup_old_sessions(base, keep_last=0)
            # Must not raise; first dir survives (rmtree raised), other two are gone
            self.assertEqual(mock_rm.call_count, 3)
            self.assertTrue(os.path.exists(os.path.join(base, "a")))
            self.assertFalse(os.path.exists(os.path.join(base, "b")))
            self.assertFalse(os.path.exists(os.path.join(base, "c")))
            # log() called with a message containing "Failed" or similar
            log_msgs = " ".join(str(c.args[0]) for c in mock_log.call_args_list if c.args)
            self.assertTrue(
                "Failed" in log_msgs or "failed" in log_msgs,
                f"Expected log to mention failure; got: {log_msgs}",
            )

    def test_cleanup_recordings_dir_missing(self):
        """cleanup_old_sessions on a non-existent dir does NOT raise."""
        # Should not raise
        StreamingSession.cleanup_old_sessions(
            "/nonexistent/path/xyz_phase2_test", keep_last=10
        )


class TestTranscriptAssembler(unittest.TestCase):
    """Unit tests for TranscriptAssembler (Phase 2 Plan 1)."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_jsonl(self, records):
        path = os.path.join(self.tmpdir.name, "transcript.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return path

    def _seg(self, index, text, duration_s=10.0, close_reason="silence"):
        return {
            "type": "segment",
            "index": index,
            "text": text,
            "close_reason": close_reason,
            "duration_s": duration_s,
            "samples": int(duration_s * 16000),
            "wav": f"seg-{index:03d}.wav",
            "attempts": 1,
            "timestamp": "2026-05-07T14:30:22Z",
        }

    def _err(self, index, duration_s=12.3, close_reason="silence",
             exception_type="RuntimeError", reason="x"):
        return {
            "type": "error",
            "index": index,
            "close_reason": close_reason,
            "duration_s": duration_s,
            "samples": int(duration_s * 16000),
            "wav": f"seg-{index:03d}.wav",
            "attempts": 2,
            "exception_type": exception_type,
            "reason": reason,
            "timestamp": "2026-05-07T14:30:22Z",
        }

    def test_assemble_empty_jsonl(self):
        """0 records -> empty string."""
        path = self._write_jsonl([])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "")

    def test_assemble_single_segment(self):
        """One segment record -> its text."""
        path = self._write_jsonl([self._seg(0, "hello world")])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "hello world")

    def test_assemble_two_segments_no_overlap(self):
        """Two non-overlapping segments are space-joined."""
        path = self._write_jsonl([
            self._seg(0, "alpha beta gamma"),
            self._seg(1, "delta epsilon zeta"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "alpha beta gamma delta epsilon zeta")

    def test_dedup_simple_overlap(self):
        """Suffix/prefix overlap is removed from segment N+1."""
        path = self._write_jsonl([
            self._seg(0, "one two three four"),
            self._seg(1, "three four five six"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "one two three four five six")

    def test_dedup_normalization_lowercase(self):
        """Case difference does not prevent dedup; original tokens preserved."""
        path = self._write_jsonl([
            self._seg(0, "Hello World"),
            self._seg(1, "world today"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "Hello World today")

    def test_dedup_normalization_punctuation(self):
        """Trailing punctuation stripped during matching; original tokens preserved."""
        path = self._write_jsonl([
            self._seg(0, "это был день,"),
            self._seg(1, "День прошёл"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "это был день, прошёл")

    def test_dedup_preserves_original_casing_of_kept_tokens(self):
        """Kept tail of segment N+1 retains original capitalization."""
        path = self._write_jsonl([
            self._seg(0, "we said HELLO"),
            self._seg(1, "HELLO friend Bob"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "we said HELLO friend Bob")

    def test_dedup_window_limit(self):
        """Window cap: matches outside the window do NOT trigger dedup."""
        prev_words = [f"p{i}" for i in range(30)]
        next_words = [f"p{i}" for i in range(30)]
        # The last 5 words of prev are p25..p29; first 5 of next are p0..p4.
        # No 5-word match -> no dedup.
        path = self._write_jsonl([
            self._seg(0, " ".join(prev_words)),
            self._seg(1, " ".join(next_words)),
        ])
        result = TranscriptAssembler(dedup_window_words=5).assemble(path)
        self.assertEqual(result, " ".join(prev_words) + " " + " ".join(next_words))

    def test_dedup_no_match(self):
        """Disjoint segments are concatenated without removal."""
        path = self._write_jsonl([
            self._seg(0, "alpha beta"),
            self._seg(1, "gamma delta"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "alpha beta gamma delta")

    def test_assemble_sorts_by_index(self):
        """Records out of file order are sorted by index before assembly."""
        path = self._write_jsonl([
            self._seg(2, "third"),
            self._seg(0, "first"),
            self._seg(1, "second"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "first second third")

    def test_assemble_error_marker_format(self):
        """Error record produces the expected Russian marker."""
        path = self._write_jsonl([self._err(3, duration_s=12.3)])
        result = TranscriptAssembler().assemble(path)
        self.assertIn("[!! сегмент 3 не распознан, ~12с утрачено]", result)
        self.assertEqual(result, "[!! сегмент 3 не распознан, ~12с утрачено]")

    def test_assemble_error_breaks_dedup_chain(self):
        """Dedup is NOT applied across an error record."""
        path = self._write_jsonl([
            self._seg(0, "one two three"),
            self._err(1, duration_s=5.0),
            self._seg(2, "three four five"),
        ])
        result = TranscriptAssembler().assemble(path)
        # "three" must appear in both segments — no dedup across the gap.
        self.assertEqual(
            result,
            "one two three [!! сегмент 1 не распознан, ~5с утрачено] three four five",
        )

    def test_assemble_error_at_end(self):
        """Error record at the tail position is appended."""
        path = self._write_jsonl([
            self._seg(0, "alpha"),
            self._err(1, duration_s=7.0),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "alpha [!! сегмент 1 не распознан, ~7с утрачено]")

    def test_assemble_error_at_start(self):
        """Error record as the first record is prepended."""
        path = self._write_jsonl([
            self._err(0, duration_s=4.0),
            self._seg(1, "beta"),
        ])
        result = TranscriptAssembler().assemble(path)
        self.assertEqual(result, "[!! сегмент 0 не распознан, ~4с утрачено] beta")


if __name__ == "__main__":
    unittest.main()
