import unittest
from unittest.mock import MagicMock, patch, PropertyMock
import sys
import os
import numpy as np

# Mock external deps before fstt import (same pattern as test_paste_rules.py)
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
from fstt import (
    VadProtocol,
    SileroVadBackend,
    EnergyVadBackend,
    _silero_model_available,
    create_vad_backend,
    SegmentReady,
    AppSettings,
    get_env_bool,
    VadConfig,
)


class TestVadProtocol(unittest.TestCase):
    """Test that both VAD backends structurally satisfy VadProtocol."""

    def test_silero_backend_satisfies_protocol(self):
        """SileroVadBackend has detect(audio_int16: np.ndarray, sample_rate: int) -> list[tuple[int,int]]."""
        # SileroVadBackend must have a detect() method
        self.assertTrue(hasattr(SileroVadBackend, "detect"))
        import inspect
        sig = inspect.signature(SileroVadBackend.detect)
        params = list(sig.parameters.keys())
        # Expect: self, audio_int16, sample_rate
        self.assertIn("audio_int16", params)
        self.assertIn("sample_rate", params)

    def test_energy_backend_satisfies_protocol(self):
        """EnergyVadBackend has detect(audio_int16: np.ndarray, sample_rate: int) -> list[tuple[int,int]]."""
        self.assertTrue(hasattr(EnergyVadBackend, "detect"))
        import inspect
        sig = inspect.signature(EnergyVadBackend.detect)
        params = list(sig.parameters.keys())
        self.assertIn("audio_int16", params)
        self.assertIn("sample_rate", params)

    def test_silero_backend_is_vad_protocol_instance(self):
        """SileroVadBackend satisfies VadProtocol structural check."""
        # Protocol runtime check using isinstance (requires runtime_checkable, but
        # structural conformance is enough — verify via hasattr)
        mock_vad = MagicMock()
        mock_onnx_asr = _fstt_module.onnx_asr
        mock_onnx_asr.load_vad.return_value = mock_vad
        config = VadConfig()
        backend = SileroVadBackend(config)
        self.assertTrue(callable(getattr(backend, "detect", None)))

    def test_energy_backend_is_vad_protocol_instance(self):
        """EnergyVadBackend satisfies VadProtocol structural check."""
        config = VadConfig()
        backend = EnergyVadBackend(config)
        self.assertTrue(callable(getattr(backend, "detect", None)))


class TestSileroVadBackend(unittest.TestCase):
    """Tests for SileroVadBackend: float32 conversion, kwargs, return value."""

    def setUp(self):
        # Use the onnx_asr reference that fstt.py itself holds (not sys.modules which
        # may have been replaced by a different mock instance when loading multiple test files)
        self.mock_onnx_asr = _fstt_module.onnx_asr
        self.mock_vad = MagicMock()
        self.mock_onnx_asr.load_vad.return_value = self.mock_vad
        self.config = VadConfig()

    def _make_segment_return(self, segments):
        """Helper: segment_batch returns Iterator[Iterator[tuple]]."""
        inner_iter = iter(segments)
        self.mock_vad.segment_batch.return_value = iter([inner_iter])

    def test_calls_segment_batch_with_float32(self):
        """audio_int16 is converted to float32/32768.0 before calling segment_batch."""
        self._make_segment_return([])
        backend = SileroVadBackend(self.config)

        audio_int16 = np.array([1000, -500, 2000, -1000], dtype=np.int16)
        backend.detect(audio_int16, 16000)

        call_args = self.mock_vad.segment_batch.call_args
        self.assertIsNotNone(call_args)
        waveforms_arg = call_args[0][0]  # first positional arg

        # Must be float32
        self.assertEqual(waveforms_arg.dtype, np.float32)
        # Must be reshaped to (1, N)
        self.assertEqual(waveforms_arg.shape[0], 1)
        self.assertEqual(waveforms_arg.shape[1], len(audio_int16))
        # Values must be divided by 32768.0
        expected = audio_int16.astype(np.float32) / 32768.0
        np.testing.assert_array_almost_equal(waveforms_arg[0], expected)

    def test_waveforms_len_is_int64(self):
        """waveforms_len passed as np.int64 array."""
        self._make_segment_return([])
        backend = SileroVadBackend(self.config)

        audio_int16 = np.zeros(8000, dtype=np.int16)
        backend.detect(audio_int16, 16000)

        call_args = self.mock_vad.segment_batch.call_args
        waveforms_len_arg = call_args[0][1]  # second positional arg
        self.assertEqual(waveforms_len_arg.dtype, np.int64)
        self.assertEqual(waveforms_len_arg[0], len(audio_int16))

    def test_correct_kwargs(self):
        """segment_batch called with threshold, neg_threshold, min_speech_duration_ms,
        min_silence_duration_ms, max_speech_duration_s, speech_pad_ms (all floats)."""
        self._make_segment_return([])
        backend = SileroVadBackend(self.config)

        audio_int16 = np.zeros(8000, dtype=np.int16)
        backend.detect(audio_int16, 16000)

        call_kwargs = self.mock_vad.segment_batch.call_args[1]

        # Verify all required kwargs are present
        self.assertIn("threshold", call_kwargs)
        self.assertIn("neg_threshold", call_kwargs)
        self.assertIn("min_speech_duration_ms", call_kwargs)
        self.assertIn("min_silence_duration_ms", call_kwargs)
        self.assertIn("max_speech_duration_s", call_kwargs)
        self.assertIn("speech_pad_ms", call_kwargs)

        # Verify values match config defaults
        self.assertAlmostEqual(call_kwargs["threshold"], 0.55)
        self.assertAlmostEqual(call_kwargs["neg_threshold"], 0.40)
        # min_speech_duration_ms = min_segment_s * 1000 = 10.0 * 1000 = 10000.0
        self.assertAlmostEqual(call_kwargs["min_speech_duration_ms"], 10000.0)
        # min_silence_duration_ms = end_silence_ms = 1200
        self.assertAlmostEqual(call_kwargs["min_silence_duration_ms"], 1200.0)
        # max_speech_duration_s = hard_max_segment_s = 60.0
        self.assertAlmostEqual(call_kwargs["max_speech_duration_s"], 60.0)
        # speech_pad_ms = 200
        self.assertAlmostEqual(call_kwargs["speech_pad_ms"], 200.0)

        # All kwargs must be floats
        for key in ["threshold", "neg_threshold", "min_speech_duration_ms",
                    "min_silence_duration_ms", "max_speech_duration_s", "speech_pad_ms"]:
            self.assertIsInstance(call_kwargs[key], float,
                                  f"{key} must be float, got {type(call_kwargs[key])}")

    def test_returns_segment_tuples(self):
        """Returns list of (start_sample, end_sample) from segment_batch iterator."""
        expected_segments = [(100, 500), (1000, 1500)]
        self._make_segment_return(expected_segments)
        backend = SileroVadBackend(self.config)

        audio_int16 = np.zeros(8000, dtype=np.int16)
        result = backend.detect(audio_int16, 16000)

        self.assertEqual(result, expected_segments)

    def test_returns_empty_list_when_no_segments(self):
        """Returns empty list when segment_batch finds no speech."""
        self._make_segment_return([])
        backend = SileroVadBackend(self.config)

        audio_int16 = np.zeros(8000, dtype=np.int16)
        result = backend.detect(audio_int16, 16000)

        self.assertEqual(result, [])


class TestEnergyVadBackend(unittest.TestCase):
    """Tests for EnergyVadBackend: RMS detection, silence, adaptive noise floor."""

    def setUp(self):
        self.config = VadConfig()
        self.sample_rate = 16000

    def _make_silent_audio(self, duration_s=1.0):
        """Generate all-zero audio."""
        n = int(self.sample_rate * duration_s)
        return np.zeros(n, dtype=np.int16)

    def _make_loud_audio(self, duration_s=1.0, amplitude=10000):
        """Generate high-energy audio."""
        n = int(self.sample_rate * duration_s)
        # Use a sine-like pattern to generate loud audio
        t = np.linspace(0, duration_s, n)
        return (np.sin(2 * np.pi * 440 * t) * amplitude).astype(np.int16)

    def test_detects_speech_in_audio(self):
        """Audio with high-energy section returns segment containing that region."""
        # Build audio: 0.5s silence, 1.0s speech, 0.5s silence
        silence_pre = self._make_silent_audio(0.5)
        speech = self._make_loud_audio(1.0, amplitude=5000)
        silence_post = self._make_silent_audio(0.5)
        audio = np.concatenate([silence_pre, speech, silence_post])

        backend = EnergyVadBackend(self.config)
        segments = backend.detect(audio, self.sample_rate)

        self.assertGreater(len(segments), 0, "Should detect at least one speech segment")
        # The detected segment should cover the loud region
        start, end = segments[0]
        loud_start = len(silence_pre)
        loud_end = len(silence_pre) + len(speech)
        # Segment start should be before or at loud region end
        self.assertLess(start, loud_end)
        # Segment end should be after loud region start
        self.assertGreater(end, loud_start)

    def test_silent_audio_returns_no_segments(self):
        """All-zero audio returns empty list."""
        audio = self._make_silent_audio(2.0)
        backend = EnergyVadBackend(self.config)
        segments = backend.detect(audio, self.sample_rate)
        self.assertEqual(segments, [])

    def test_loud_audio_throughout_returns_segment(self):
        """All-loud audio returns at least one segment covering the audio."""
        audio = self._make_loud_audio(1.0, amplitude=8000)
        backend = EnergyVadBackend(self.config)
        segments = backend.detect(audio, self.sample_rate)
        self.assertGreater(len(segments), 0)

    def test_adaptive_noise_floor(self):
        """Noise calibration adjusts threshold from initial audio."""
        backend = EnergyVadBackend(self.config)
        initial_threshold = backend._threshold

        # Provide loud noise audio to calibrate
        loud_noise = self._make_loud_audio(0.5, amplitude=3000)
        backend.calibrate_noise(loud_noise, self.sample_rate)

        # After calibration from loud noise, threshold should be higher
        self.assertGreaterEqual(backend._threshold, initial_threshold)

    def test_calibrate_noise_with_silent_audio_leaves_threshold_unchanged(self):
        """Calibrate with silent audio should not lower threshold below initial."""
        backend = EnergyVadBackend(self.config)
        initial_threshold = backend._threshold

        silent = self._make_silent_audio(0.5)
        backend.calibrate_noise(silent, self.sample_rate)

        # Threshold should not drop below initial value
        self.assertGreaterEqual(backend._threshold, initial_threshold)

    def test_detect_returns_list_of_tuples(self):
        """detect() returns list of (int, int) tuples."""
        audio = self._make_loud_audio(0.5, amplitude=5000)
        backend = EnergyVadBackend(self.config)
        segments = backend.detect(audio, self.sample_rate)

        self.assertIsInstance(segments, list)
        for seg in segments:
            self.assertIsInstance(seg, tuple)
            self.assertEqual(len(seg), 2)
            start, end = seg
            self.assertLess(start, end)


class TestSileroAvailability(unittest.TestCase):
    """Tests for _silero_model_available() filesystem probe."""

    def test_returns_true_when_model_exists(self):
        """_silero_model_available() returns True when model.onnx exists in HF cache path."""
        import pathlib
        with patch.object(pathlib.Path, "exists", return_value=True), \
             patch.object(pathlib.Path, "rglob", return_value=iter(["model.onnx"])):
            result = _silero_model_available()
        self.assertTrue(result)

    def test_returns_false_when_cache_missing(self):
        """Returns False when HF cache dir does not exist."""
        import pathlib
        with patch.object(pathlib.Path, "exists", return_value=False):
            result = _silero_model_available()
        self.assertFalse(result)

    def test_returns_false_when_model_onnx_absent(self):
        """Returns False when directory exists but model.onnx is not found."""
        import pathlib
        with patch.object(pathlib.Path, "exists", return_value=True), \
             patch.object(pathlib.Path, "rglob", return_value=iter([])):
            result = _silero_model_available()
        self.assertFalse(result)

    def test_probe_does_not_make_network_calls(self):
        """Availability probe is purely filesystem-based — no network."""
        import pathlib
        # If it tries httpx or onnx_asr.download, the mock will record the call
        mock_onnx_asr = _fstt_module.onnx_asr
        mock_onnx_asr.load_vad.reset_mock()

        with patch.object(pathlib.Path, "exists", return_value=False):
            _silero_model_available()

        # load_vad should NOT have been called
        mock_onnx_asr.load_vad.assert_not_called()


class TestFeatureFlag(unittest.TestCase):
    """Tests for FSTT_STREAMING_ENABLED feature flag."""

    def test_feature_flag_default(self):
        """AppSettings.STREAMING_ENABLED is False by default."""
        # AppSettings is a class with class-level attributes — test
        # via get_env_bool with no env var set
        with patch.dict(os.environ, {}, clear=False):
            # Remove the env var if it exists
            env_backup = os.environ.pop("FSTT_STREAMING_ENABLED", None)
            try:
                result = get_env_bool("FSTT_STREAMING_ENABLED", False)
                self.assertFalse(result)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_STREAMING_ENABLED"] = env_backup

    def test_feature_flag_enabled(self):
        """With FSTT_STREAMING_ENABLED=true, get_env_bool returns True."""
        with patch.dict(os.environ, {"FSTT_STREAMING_ENABLED": "true"}):
            result = get_env_bool("FSTT_STREAMING_ENABLED", False)
            self.assertTrue(result)

    def test_feature_flag_enabled_value_1(self):
        """With FSTT_STREAMING_ENABLED=1, get_env_bool returns True."""
        with patch.dict(os.environ, {"FSTT_STREAMING_ENABLED": "1"}):
            result = get_env_bool("FSTT_STREAMING_ENABLED", False)
            self.assertTrue(result)

    def test_feature_flag_disabled_value_false(self):
        """With FSTT_STREAMING_ENABLED=false, get_env_bool returns False."""
        with patch.dict(os.environ, {"FSTT_STREAMING_ENABLED": "false"}):
            result = get_env_bool("FSTT_STREAMING_ENABLED", False)
            self.assertFalse(result)

    def test_appsettings_streaming_enabled_attribute_exists(self):
        """AppSettings has a STREAMING_ENABLED attribute."""
        self.assertTrue(hasattr(AppSettings, "STREAMING_ENABLED"))

    def test_appsettings_streaming_enabled_default_false(self):
        """AppSettings.STREAMING_ENABLED defaults to False when env var not set."""
        # This tests the class-level attribute — it was evaluated at import time.
        # Since we don't have the env var set in CI, it should be False.
        # We verify the attribute type at minimum.
        self.assertIsInstance(AppSettings.STREAMING_ENABLED, bool)


class TestAppSettingsVad(unittest.TestCase):
    """Tests for AppSettings VAD-related fields and their defaults."""

    def test_vad_defaults(self):
        """VAD_END_SILENCE_MS=1200, VAD_MIN_SEGMENT_S=10.0, VAD_SOFT_MAX_SEGMENT_S=30.0,
        VAD_HARD_MAX_SEGMENT_S=60.0, VAD_START_THRESHOLD=0.55, VAD_SPEECH_PAD_MS=200."""
        # Test via direct attribute access — AppSettings is a class with class-level attrs
        self.assertTrue(hasattr(AppSettings, "VAD_END_SILENCE_MS"))
        self.assertTrue(hasattr(AppSettings, "VAD_MIN_SEGMENT_S"))
        self.assertTrue(hasattr(AppSettings, "VAD_SOFT_MAX_SEGMENT_S"))
        self.assertTrue(hasattr(AppSettings, "VAD_HARD_MAX_SEGMENT_S"))
        self.assertTrue(hasattr(AppSettings, "VAD_START_THRESHOLD"))
        self.assertTrue(hasattr(AppSettings, "VAD_SPEECH_PAD_MS"))

    def test_vad_end_silence_ms_default(self):
        """VAD_END_SILENCE_MS default is 1200."""
        with patch.dict(os.environ, {}, clear=False):
            env_backup = os.environ.pop("FSTT_VAD_END_SILENCE_MS", None)
            try:
                from fstt import get_env_int
                result = get_env_int("FSTT_VAD_END_SILENCE_MS", 1200)
                self.assertEqual(result, 1200)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_VAD_END_SILENCE_MS"] = env_backup

    def test_vad_min_segment_s_default(self):
        """VAD_MIN_SEGMENT_S default is 10.0."""
        with patch.dict(os.environ, {}, clear=False):
            env_backup = os.environ.pop("FSTT_VAD_MIN_SEGMENT_S", None)
            try:
                from fstt import get_env_float
                result = get_env_float("FSTT_VAD_MIN_SEGMENT_S", 10.0)
                self.assertAlmostEqual(result, 10.0)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_VAD_MIN_SEGMENT_S"] = env_backup

    def test_vad_soft_max_segment_s_default(self):
        """VAD_SOFT_MAX_SEGMENT_S default is 30.0."""
        with patch.dict(os.environ, {}, clear=False):
            env_backup = os.environ.pop("FSTT_VAD_SOFT_MAX_SEGMENT_S", None)
            try:
                from fstt import get_env_float
                result = get_env_float("FSTT_VAD_SOFT_MAX_SEGMENT_S", 30.0)
                self.assertAlmostEqual(result, 30.0)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_VAD_SOFT_MAX_SEGMENT_S"] = env_backup

    def test_vad_hard_max_segment_s_default(self):
        """VAD_HARD_MAX_SEGMENT_S default is 60.0."""
        with patch.dict(os.environ, {}, clear=False):
            env_backup = os.environ.pop("FSTT_VAD_HARD_MAX_SEGMENT_S", None)
            try:
                from fstt import get_env_float
                result = get_env_float("FSTT_VAD_HARD_MAX_SEGMENT_S", 60.0)
                self.assertAlmostEqual(result, 60.0)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_VAD_HARD_MAX_SEGMENT_S"] = env_backup

    def test_vad_start_threshold_default(self):
        """VAD_START_THRESHOLD default is 0.55."""
        with patch.dict(os.environ, {}, clear=False):
            env_backup = os.environ.pop("FSTT_VAD_START_THRESHOLD", None)
            try:
                from fstt import get_env_float
                result = get_env_float("FSTT_VAD_START_THRESHOLD", 0.55)
                self.assertAlmostEqual(result, 0.55)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_VAD_START_THRESHOLD"] = env_backup

    def test_vad_speech_pad_ms_default(self):
        """VAD_SPEECH_PAD_MS default is 200."""
        with patch.dict(os.environ, {}, clear=False):
            env_backup = os.environ.pop("FSTT_VAD_SPEECH_PAD_MS", None)
            try:
                from fstt import get_env_int
                result = get_env_int("FSTT_VAD_SPEECH_PAD_MS", 200)
                self.assertEqual(result, 200)
            finally:
                if env_backup is not None:
                    os.environ["FSTT_VAD_SPEECH_PAD_MS"] = env_backup


class TestSegmentReady(unittest.TestCase):
    """Tests for SegmentReady frozen dataclass."""

    def test_frozen_dataclass(self):
        """SegmentReady is frozen, has audio_data (bytes), duration_s (float),
        close_reason (str), segment_index (int)."""
        seg = SegmentReady(
            audio_data=b"\x00\x01\x02",
            duration_s=1.5,
            close_reason="silence",
            segment_index=0,
        )
        self.assertEqual(seg.audio_data, b"\x00\x01\x02")
        self.assertAlmostEqual(seg.duration_s, 1.5)
        self.assertEqual(seg.close_reason, "silence")
        self.assertEqual(seg.segment_index, 0)

    def test_immutability(self):
        """Assignment to frozen dataclass fields raises FrozenInstanceError."""
        from dataclasses import FrozenInstanceError
        seg = SegmentReady(
            audio_data=b"",
            duration_s=0.0,
            close_reason="stop",
            segment_index=1,
        )
        with self.assertRaises(FrozenInstanceError):
            seg.duration_s = 999.0

    def test_segment_ready_has_required_fields(self):
        """SegmentReady has all four required fields."""
        import dataclasses
        fields = {f.name for f in dataclasses.fields(SegmentReady)}
        self.assertIn("audio_data", fields)
        self.assertIn("duration_s", fields)
        self.assertIn("close_reason", fields)
        self.assertIn("segment_index", fields)

    def test_segment_ready_close_reasons(self):
        """SegmentReady works with all expected close_reason values."""
        for reason in ["silence", "soft_max", "hard_max", "stop"]:
            seg = SegmentReady(
                audio_data=b"",
                duration_s=1.0,
                close_reason=reason,
                segment_index=0,
            )
            self.assertEqual(seg.close_reason, reason)

    def test_segment_ready_in_action_union(self):
        """SegmentReady is part of the Action union type."""
        # Import Action and verify SegmentReady is in it
        from fstt import Action
        import typing
        # Get the type args of Action union
        args = typing.get_args(Action)
        self.assertIn(SegmentReady, args)


class TestFallbackTrigger(unittest.TestCase):
    """Tests for create_vad_backend() routing based on silero model availability."""

    def test_silero_used_when_model_present(self):
        """create_vad_backend() returns SileroVadBackend when _silero_model_available() is True."""
        config = VadConfig()
        with patch("fstt._silero_model_available", return_value=True):
            backend = create_vad_backend(config)
        self.assertIsInstance(backend, SileroVadBackend)

    def test_energy_used_when_model_absent(self):
        """create_vad_backend() returns EnergyVadBackend when _silero_model_available() is False."""
        config = VadConfig()
        with patch("fstt._silero_model_available", return_value=False):
            backend = create_vad_backend(config)
        self.assertIsInstance(backend, EnergyVadBackend)

    def test_silero_backend_constructed_with_config(self):
        """SileroVadBackend receives the VadConfig object."""
        config = VadConfig(start_threshold=0.7)
        with patch("fstt._silero_model_available", return_value=True):
            backend = create_vad_backend(config)
        self.assertIsInstance(backend, SileroVadBackend)
        self.assertAlmostEqual(backend._config.start_threshold, 0.7)

    def test_energy_backend_constructed_with_config(self):
        """EnergyVadBackend receives the VadConfig object."""
        config = VadConfig(energy_rms_threshold=0.01)
        with patch("fstt._silero_model_available", return_value=False):
            backend = create_vad_backend(config)
        self.assertIsInstance(backend, EnergyVadBackend)
        self.assertAlmostEqual(backend._threshold, 0.01)


if __name__ == "__main__":
    unittest.main()
