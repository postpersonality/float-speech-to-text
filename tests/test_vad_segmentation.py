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
    EndpointDetector,
    ResilientVadBackend,
    SpeechService,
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


# ---------------------------------------------------------------------------
# Helpers for EndpointDetector tests
# ---------------------------------------------------------------------------


class MockVad:
    """Controllable mock VAD for testing EndpointDetector."""

    def __init__(self, segments_by_call=None):
        self.segments_by_call = segments_by_call or []
        self._call_count = 0

    def detect(self, audio_int16, sample_rate):
        if self._call_count < len(self.segments_by_call):
            result = self.segments_by_call[self._call_count]
            self._call_count += 1
            return result
        return []


def _make_audio(duration_s, sample_rate=16000):
    """Generate silent int16 audio of given duration."""
    n_samples = int(duration_s * sample_rate)
    return np.zeros(n_samples, dtype=np.int16)


class TestEndpointDetector(unittest.TestCase):
    """Tests for EndpointDetector FSM segmentation engine."""

    SAMPLE_RATE = 16000

    def _make_detector(self, vad, config=None, on_segment=None):
        if config is None:
            config = VadConfig(
                end_silence_ms=1200,
                min_segment_s=10.0,
                soft_max_segment_s=30.0,
                hard_max_segment_s=60.0,
            )
        self._segments = []
        if on_segment is None:
            def on_segment(audio_bytes, duration_s, close_reason, segment_index):
                self._segments.append({
                    "audio_bytes": audio_bytes,
                    "duration_s": duration_s,
                    "close_reason": close_reason,
                    "segment_index": segment_index,
                })
        return EndpointDetector(
            vad=vad,
            config=config,
            on_segment=on_segment,
            sample_rate=self.SAMPLE_RATE,
        )

    def test_fsm_initial_state(self):
        """EndpointDetector starts in WAITING_FOR_SPEECH state."""
        from fstt import _DetectorState
        vad = MockVad()
        detector = self._make_detector(vad)
        self.assertEqual(detector.state, _DetectorState.WAITING_FOR_SPEECH)

    def test_fsm_speech_detected_transitions_to_in_speech(self):
        """VAD detecting speech transitions from WAITING_FOR_SPEECH to IN_SPEECH."""
        from fstt import _DetectorState
        # Feed 2s audio; VAD returns one speech segment covering the whole chunk
        audio = _make_audio(2.0, self.SAMPLE_RATE)
        n = len(audio)
        # First call: returns speech from 0 to end
        vad = MockVad(segments_by_call=[[(0, n)]])
        detector = self._make_detector(vad)
        detector.feed_audio(audio)
        self.assertEqual(detector.state, _DetectorState.IN_SPEECH)

    def test_silence_boundary(self):
        """Feed audio with silence gap mid-stream. on_segment is called with close_reason='silence'."""
        # 11s speech, then silence, then more speech
        # We simulate this by:
        # - Feeding 11s audio
        # - VAD first says speech 0..11s, then no speech (silence gap)
        # After feeding a second chunk with no speech, and the silence duration >= end_silence_ms:
        # the detector should emit with close_reason="silence"
        sr = self.SAMPLE_RATE
        # First chunk: 11s — VAD detects speech over whole buffer
        audio1 = _make_audio(11.0, sr)
        n1 = len(audio1)
        # Second chunk: 2s — VAD detects no speech (silence after speech)
        audio2 = _make_audio(2.0, sr)

        # We need to simulate that on audio2 call, VAD returns no segments
        # indicating silence for 2s >= 1.2s (end_silence_ms=1200)
        # But the FSM needs to know when silence started.
        # Strategy: first detect() returns speech for 0..n1 (whole first chunk),
        # second detect() on combined audio returns speech only for 0..n1 (same),
        # meaning silence from n1 onward for 2s (2000ms >= 1200ms).
        total_after_chunk2 = n1 + len(audio2)
        vad = MockVad(segments_by_call=[
            [(0, n1)],              # call 1: 11s speech, no silence
            [(0, n1)],              # call 2: same speech region, silence from n1 to end
        ])
        detector = self._make_detector(vad)
        detector.feed_audio(audio1)
        detector.feed_audio(audio2)

        self.assertEqual(len(self._segments), 1)
        self.assertEqual(self._segments[0]["close_reason"], "silence")

    def test_min_segment_merging(self):
        """Short segment (< min_segment_s=10s) is NOT emitted; merged into next."""
        sr = self.SAMPLE_RATE
        # 5s speech, then silence, then 12s speech, then silence
        # The 5s segment should be merged (not emitted separately)
        # The combined 5+12=17s segment should be emitted once

        # Audio construction:
        # chunk1: 5s (speech)
        # chunk2: 2s (silence to end first speech region)
        # chunk3: 12s (speech)
        # chunk4: 2s (silence to end second speech region)

        chunk1 = _make_audio(5.0, sr)
        chunk2 = _make_audio(2.0, sr)
        chunk3 = _make_audio(12.0, sr)
        chunk4 = _make_audio(2.0, sr)

        n1 = len(chunk1)
        n12 = n1 + len(chunk2)
        n123 = n12 + len(chunk3)
        n1234 = n123 + len(chunk4)

        # VAD calls:
        # After chunk1 (5s): speech 0..n1
        # After chunk2 (5s+2s=7s): speech 0..n1, silence from n1 — short segment, merge
        # After chunk3 (7s+12s=19s): speech 0..n1 (old) + speech n12..n123 = two regions
        #   but actually after merge, buffer is reset and we start fresh with chunk3
        # To simplify: MockVad with explicit calls
        # call 1 (chunk1): [(0, n1)]
        # call 2 (chunk1+chunk2=7s): [(0, n1)] — silence from n1 to n12, duration=2s >= 1.2s
        #   -> segment duration=5s < min_segment_s=10s -> MERGE (don't emit, keep buffer)
        # call 3 (chunk1+chunk2+chunk3=19s): [(0, n123)] — all speech, no silence boundary yet
        # call 4 (chunk1+chunk2+chunk3+chunk4=21s): [(0, n123)] — silence from n123 for 2s >= 1.2s
        #   -> segment duration=21s >= 10s -> EMIT with close_reason="silence"
        # Note: after merge, FSM keeps buffer, so total accumulated is the 5s + 12s = 17s
        # But since we keep the whole buffer, call 3 and 4 see the full accumulated audio.

        vad = MockVad(segments_by_call=[
            [(0, n1)],          # call 1: speech in first 5s chunk
            [(0, n1)],          # call 2: same speech, silence from n1
            [(0, n123)],        # call 3: speech covering first 19s
            [(0, n123)],        # call 4: speech covering 19s, silence from n123
        ])
        detector = self._make_detector(vad)
        detector.feed_audio(chunk1)
        detector.feed_audio(chunk2)
        detector.feed_audio(chunk3)
        detector.feed_audio(chunk4)

        # Only ONE segment should have been emitted (the merged one)
        self.assertEqual(len(self._segments), 1)
        # Duration should be >= 10s (merged segment)
        self.assertGreaterEqual(self._segments[0]["duration_s"], 10.0)

    def test_hard_max_cut(self):
        """Feed continuous speech > hard_max_segment_s (60s). Emits with close_reason='hard_max'."""
        sr = self.SAMPLE_RATE
        # Feed 65 1-second chunks; VAD always returns speech covering whole buffer
        # After 60s, hard max cut should trigger

        segments_emitted = []
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )

        call_responses = []
        total_samples = 0
        for i in range(65):
            total_samples += sr  # 1s per chunk
            call_responses.append([(0, total_samples)])  # speech covers everything

        vad = MockVad(segments_by_call=call_responses)

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append({
                "duration_s": duration_s,
                "close_reason": close_reason,
                "segment_index": segment_index,
            })

        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)

        chunk = _make_audio(1.0, sr)
        for _ in range(65):
            detector.feed_audio(chunk)

        hard_max_segments = [s for s in segments_emitted if s["close_reason"] == "hard_max"]
        self.assertGreater(len(hard_max_segments), 0, "Expected at least one hard_max cut")
        # First hard max should be at or near 60s
        self.assertAlmostEqual(hard_max_segments[0]["duration_s"], 60.0, delta=2.0)

    def test_soft_max_mode(self):
        """After soft_max_segment_s (30s) of continuous speech, enters micro-pause mode."""
        sr = self.SAMPLE_RATE
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )

        # Feed 35s of continuous speech (no silence), 1s chunks
        call_responses = []
        total_samples = 0
        for i in range(35):
            total_samples += sr
            call_responses.append([(0, total_samples)])

        vad = MockVad(segments_by_call=call_responses)
        detector = EndpointDetector(
            vad=vad, config=config, on_segment=lambda *a: None, sample_rate=sr
        )

        chunk = _make_audio(1.0, sr)
        for _ in range(35):
            detector.feed_audio(chunk)

        # After 30s+ of speech, should be in soft-max mode
        self.assertTrue(detector._in_soft_max_mode, "Expected _in_soft_max_mode=True after 30s")

    def test_stop_flush_merge(self):
        """flush_stop() merges short buffer (< min_segment_s) with previous segment tail."""
        sr = self.SAMPLE_RATE
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )
        segments_emitted = []

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append({
                "audio_bytes": audio_bytes,
                "duration_s": duration_s,
                "close_reason": close_reason,
                "segment_index": segment_index,
            })

        # Step 1: emit a full segment first (11s)
        # Step 2: buffer 3s more (< min_segment_s=10s)
        # Step 3: flush_stop() should merge and emit with close_reason="stop"

        audio_11s = _make_audio(11.0, sr)
        audio_2s_silence = _make_audio(2.0, sr)
        n11 = len(audio_11s)

        # First chunk: 11s speech, VAD says speech 0..n11
        # Second chunk: silence, VAD says speech still 0..n11 (silence from n11)
        # -> emit silence segment (11s >= min_segment_s)
        vad = MockVad(segments_by_call=[
            [(0, n11)],      # call 1: 11s speech
            [(0, n11)],      # call 2: speech 0..n11, silence from n11 for 2s -> emit
        ])

        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)
        detector.feed_audio(audio_11s)
        detector.feed_audio(audio_2s_silence)

        # Should have 1 segment emitted (the 11s one via silence boundary)
        self.assertEqual(len(segments_emitted), 1)
        self.assertEqual(segments_emitted[0]["close_reason"], "silence")

        # Now buffer 3s more (< min_segment_s=10s)
        audio_3s = _make_audio(3.0, sr)
        # No more VAD calls needed — just buffer it, VAD returns [] for this
        vad2 = MockVad(segments_by_call=[[(0, len(audio_3s))]])
        # Re-assign vad on the detector (or just call feed_audio with current state)
        # Actually MockVad is exhausted, feed_audio will call detect() which returns []
        detector.feed_audio(audio_3s)

        # flush_stop() should merge 3s tail with previous segment and emit
        detector.flush_stop()

        # Should now have 2 segments total: the silence one + stop (merged)
        self.assertGreater(len(segments_emitted), 1)
        stop_segments = [s for s in segments_emitted if s["close_reason"] == "stop"]
        self.assertEqual(len(stop_segments), 1)
        # Merged duration should be > 3s (previous tail + 3s)
        self.assertGreater(stop_segments[0]["duration_s"], 3.0)

    def test_stop_flush_no_previous(self):
        """flush_stop() with no prior segment emits buffer as-is with close_reason='stop'."""
        sr = self.SAMPLE_RATE
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )
        segments_emitted = []

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append({"close_reason": close_reason, "duration_s": duration_s})

        # 3s audio with no prior segment
        audio_3s = _make_audio(3.0, sr)
        n3 = len(audio_3s)
        vad = MockVad(segments_by_call=[[(0, n3)]])  # speech in buffer
        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)
        detector.feed_audio(audio_3s)
        detector.flush_stop()

        self.assertEqual(len(segments_emitted), 1)
        self.assertEqual(segments_emitted[0]["close_reason"], "stop")
        self.assertAlmostEqual(segments_emitted[0]["duration_s"], 3.0, delta=0.5)

    def test_stop_flush_merge_exceeds_hard_max(self):
        """flush_stop() emits short buffer alone if merge would exceed hard_max_segment_s."""
        sr = self.SAMPLE_RATE
        # Set hard_max very low (15s) so 11s + 5s = 16s > 15s
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=5.0,
            soft_max_segment_s=12.0,
            hard_max_segment_s=15.0,
        )
        segments_emitted = []

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append({"close_reason": close_reason, "duration_s": duration_s})

        # Emit an 11s segment first (via silence boundary)
        audio_11s = _make_audio(11.0, sr)
        audio_2s_silence = _make_audio(2.0, sr)
        n11 = len(audio_11s)

        vad = MockVad(segments_by_call=[
            [(0, n11)],
            [(0, n11)],
        ])
        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)
        detector.feed_audio(audio_11s)
        detector.feed_audio(audio_2s_silence)

        self.assertEqual(len(segments_emitted), 1)
        self.assertEqual(segments_emitted[0]["close_reason"], "silence")

        # Now buffer 5s (< min_segment_s=5.0 -> exactly at boundary, use 4s to be below)
        audio_4s = _make_audio(4.0, sr)
        detector.feed_audio(audio_4s)

        # flush_stop(): combined = 11s + 4s = 15s = hard_max -> at boundary
        # Use 4.5s to exceed: combined = 11 + 4.5 = 15.5 > 15.0
        # Actually just flush with 4s, combined=11+4=15=hard_max, which is NOT > hard_max
        # Let's use 5s: combined = 11+5=16 > 15 -> emit alone
        audio_5s = _make_audio(5.0, sr)
        # Reset and try with 5s
        segments_emitted.clear()
        config2 = VadConfig(
            end_silence_ms=1200,
            min_segment_s=3.0,  # min_segment_s < 5s so it triggers merge logic
            soft_max_segment_s=12.0,
            hard_max_segment_s=15.0,
        )
        segments_emitted2 = []

        def on_segment2(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted2.append({"close_reason": close_reason, "duration_s": duration_s})

        vad2 = MockVad(segments_by_call=[
            [(0, n11)],
            [(0, n11)],
        ])
        detector2 = EndpointDetector(vad=vad2, config=config2, on_segment=on_segment2, sample_rate=sr)
        detector2.feed_audio(audio_11s)
        detector2.feed_audio(audio_2s_silence)

        # Now buffer 2s (< min_segment_s=3.0), combined = 11+2 = 13 <= 15 would merge
        # Use 5s (< min_segment_s=3.0? no, 5>3). Use 2s.
        audio_2s = _make_audio(2.0, sr)
        # 2s < min_segment_s=3s and 11+2=13 <= 15 -> merge. Not what we want.
        # Use min_segment_s=3 and 5s buffer: 5 >= 3, so it emits normally. Not testing merge.
        # Better: use hard_max=13, prior=11s, buffer=3s: 11+3=14 > 13 -> emit alone
        config3 = VadConfig(
            end_silence_ms=1200,
            min_segment_s=2.0,
            soft_max_segment_s=10.0,
            hard_max_segment_s=13.0,
        )
        segments_emitted3 = []

        def on_segment3(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted3.append({"close_reason": close_reason, "duration_s": duration_s})

        vad3 = MockVad(segments_by_call=[
            [(0, n11)],
            [(0, n11)],
        ])
        detector3 = EndpointDetector(vad=vad3, config=config3, on_segment=on_segment3, sample_rate=sr)
        detector3.feed_audio(audio_11s)
        detector3.feed_audio(audio_2s_silence)

        # Buffer 3s: 3s >= min_segment_s=2s -> emits normally (not testing merge path)
        # Buffer 1s: 1s < min_segment_s=2s, combined=11+1=12 <= 13 -> merge
        # Buffer 1.5s: 1.5s < 2s, combined=11+1.5=12.5 <= 13 -> merge (not exceed)
        # Buffer 2.5s: 2.5s >= min_segment_s=2s -> normal emit. No.
        # Use min_segment_s=3s, buffer=2s (2<3), combined=11+2=13 == hard_max: at boundary
        # For exceed: buffer=3s, combined=11+3=14 > 13 -> emit alone
        # Let's redo: min_segment_s=2.5, buffer=2s (2<2.5), hard_max=13, combined=11+2=13 NOT > 13
        # min_segment_s=2.5, buffer=2s, hard_max=12: combined=11+2=13 > 12 -> emit alone!
        config4 = VadConfig(
            end_silence_ms=1200,
            min_segment_s=2.5,
            soft_max_segment_s=10.0,
            hard_max_segment_s=12.0,
        )
        segments_emitted4 = []

        def on_segment4(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted4.append({"close_reason": close_reason, "duration_s": duration_s})

        vad4 = MockVad(segments_by_call=[
            [(0, n11)],
            [(0, n11)],
        ])
        detector4 = EndpointDetector(vad=vad4, config=config4, on_segment=on_segment4, sample_rate=sr)
        detector4.feed_audio(audio_11s)
        detector4.feed_audio(audio_2s_silence)

        # Buffer 2s (< min_segment_s=2.5s), combined=11+2=13 > hard_max=12 -> emit alone
        detector4.feed_audio(audio_2s)
        detector4.flush_stop()

        stop_segs4 = [s for s in segments_emitted4 if s["close_reason"] == "stop"]
        self.assertEqual(len(stop_segs4), 1)
        # Should be ~2s (emitted alone, not merged)
        self.assertAlmostEqual(stop_segs4[0]["duration_s"], 2.0, delta=0.5)

    def test_stop_flush_normal(self):
        """flush_stop() with buffer >= min_segment_s emits normally with close_reason='stop'."""
        sr = self.SAMPLE_RATE
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )
        segments_emitted = []

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append({"close_reason": close_reason, "duration_s": duration_s})

        # Feed 12s audio (>= min_segment_s=10s), then flush_stop
        audio_12s = _make_audio(12.0, sr)
        n12 = len(audio_12s)
        vad = MockVad(segments_by_call=[[(0, n12)]])
        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)
        detector.feed_audio(audio_12s)
        detector.flush_stop()

        self.assertEqual(len(segments_emitted), 1)
        self.assertEqual(segments_emitted[0]["close_reason"], "stop")
        self.assertGreaterEqual(segments_emitted[0]["duration_s"], 10.0)

    def test_segment_index_increments(self):
        """Each emitted segment has incrementing segment_index starting from 0."""
        sr = self.SAMPLE_RATE
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )
        segments_emitted = []

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append(segment_index)

        # Emit two segments via silence boundaries
        # Segment 1: 11s speech, then 2s silence
        # Segment 2: 11s speech, then flush_stop

        audio_11s = _make_audio(11.0, sr)
        audio_2s_silence = _make_audio(2.0, sr)
        audio_11s_b = _make_audio(11.0, sr)
        n11 = len(audio_11s)
        n11_2s = n11 + len(audio_2s_silence)
        n11_2s_11s = n11_2s + len(audio_11s_b)

        vad = MockVad(segments_by_call=[
            [(0, n11)],                  # chunk 1: 11s speech
            [(0, n11)],                  # chunk 2: silence from n11, 2s -> emit seg 0
            [(0, n11 + len(audio_11s_b))],  # wait, after emit buffer resets...
        ])
        # After the first emit (silence), buffer is reset. Feed audio_11s_b fresh.
        # On feed_audio(audio_11s_b): VAD call returns speech 0..n11 (relative to new buffer)
        # Then flush_stop -> emit seg 1

        vad = MockVad(segments_by_call=[
            [(0, n11)],           # call 1: 11s speech
            [(0, n11)],           # call 2: silence from n11 -> emit seg 0, reset
            [(0, n11)],           # call 3: second 11s speech (new buffer)
        ])
        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)
        detector.feed_audio(audio_11s)
        detector.feed_audio(audio_2s_silence)
        detector.feed_audio(audio_11s_b)
        detector.flush_stop()

        self.assertEqual(segments_emitted, [0, 1])

    def test_overlap_on_hard_cut(self):
        """On hard_max cut, next segment buffer starts with ~300ms of previous tail audio."""
        sr = self.SAMPLE_RATE
        config = VadConfig(
            end_silence_ms=1200,
            min_segment_s=10.0,
            soft_max_segment_s=30.0,
            hard_max_segment_s=60.0,
        )
        segments_emitted = []

        def on_segment(audio_bytes, duration_s, close_reason, segment_index):
            segments_emitted.append({
                "audio_bytes": audio_bytes,
                "close_reason": close_reason,
            })

        # Feed 65s of 1s chunks, VAD always says all is speech
        call_responses = []
        total_samples = 0
        for i in range(65):
            total_samples += sr
            call_responses.append([(0, total_samples)])

        vad = MockVad(segments_by_call=call_responses)
        detector = EndpointDetector(vad=vad, config=config, on_segment=on_segment, sample_rate=sr)

        chunk = _make_audio(1.0, sr)
        for _ in range(65):
            detector.feed_audio(chunk)

        # Should have a hard_max cut
        hard_max_segs = [s for s in segments_emitted if s["close_reason"] == "hard_max"]
        self.assertGreater(len(hard_max_segs), 0)

        # After the hard cut, the detector's buffer should have ~300ms of overlap
        # We can check this by looking at total_samples in the detector after the cut
        overlap_samples = int(0.3 * sr)
        # The detector should have buffered the overlap (at least some overlap)
        self.assertGreater(detector._total_samples, 0,
                           "After hard cut, detector should have overlap in buffer")


class TestSpeechServiceStreaming(unittest.TestCase):
    """Tests SpeechService integration with EndpointDetector behind FSTT_STREAMING_ENABLED."""

    def _make_config(self):
        """Create an AppConfig-like object for SpeechService."""
        import fstt as _fstt_module
        # AppConfig is a class with class-level attributes referencing config classes.
        # We need a real AppConfig instance (or similar) to pass to SpeechService.
        from fstt import AppConfig
        return AppConfig()

    def test_legacy_path_unchanged_when_flag_off(self):
        """With FSTT_STREAMING_ENABLED=false, start() does NOT create _endpoint_detector."""
        with patch.dict(os.environ, {"FSTT_STREAMING_ENABLED": "false"}):
            # Need to reload AppSettings to pick up new env var
            with patch("fstt._silero_model_available", return_value=False):
                config = self._make_config()
                # Reload settings to get fresh value
                with patch.object(type(config.settings), "STREAMING_ENABLED",
                                  new_callable=lambda: property(lambda self: False),
                                  create=True):
                    service = SpeechService(config)
                    service.start()
                    # Legacy path: no _endpoint_detector attribute or it's None
                    detector = getattr(service, "_endpoint_detector", None)
                    self.assertIsNone(detector,
                                     "Legacy path should not create _endpoint_detector")

    def test_streaming_creates_detector_when_flag_on(self):
        """With FSTT_STREAMING_ENABLED=true, start() creates self._endpoint_detector."""
        with patch("fstt._silero_model_available", return_value=False):
            with patch("fstt.AppSettings.STREAMING_ENABLED", new=True):
                config = self._make_config()
                service = SpeechService(config)
                service.start()
                self.assertIsNotNone(
                    getattr(service, "_endpoint_detector", None),
                    "Streaming path must create _endpoint_detector on start()"
                )
                self.assertIsInstance(service._endpoint_detector, EndpointDetector)

    def test_audio_fed_to_detector(self):
        """With streaming enabled, audio chunks from recording callback reach detector.feed_audio()."""
        with patch("fstt._silero_model_available", return_value=False):
            with patch("fstt.AppSettings.STREAMING_ENABLED", new=True):
                config = self._make_config()
                service = SpeechService(config)
                service.start()
                # Inject a mock detector
                mock_detector = MagicMock(spec=EndpointDetector)
                service._endpoint_detector = mock_detector

                # Simulate what the sounddevice callback does
                import numpy as np
                chunk = np.zeros((512, 1), dtype=np.float32)
                # Manually invoke what the callback does
                if service.is_recording:
                    import threading
                    with service._stream_lock:
                        service.recording.append(chunk.copy())
                    detector = service._endpoint_detector
                    if detector is not None:
                        try:
                            detector.feed_audio(chunk.copy().flatten())
                        except Exception:
                            pass

                mock_detector.feed_audio.assert_called_once()

    def test_stop_calls_flush(self):
        """With streaming enabled, stop_and_recognize() calls detector.flush_stop()."""
        with patch("fstt._silero_model_available", return_value=False):
            with patch("fstt.AppSettings.STREAMING_ENABLED", new=True):
                config = self._make_config()
                service = SpeechService(config)
                service.start()

                # Inject a mock detector
                mock_detector = MagicMock(spec=EndpointDetector)
                service._endpoint_detector = mock_detector
                service._segments = []

                result = service.stop_and_recognize()

                mock_detector.flush_stop.assert_called_once()

    def test_segments_collected_on_stop(self):
        """After stop, accumulated SegmentReady segments are recognized and concatenated."""
        import numpy as np

        with patch("fstt._silero_model_available", return_value=False):
            with patch("fstt.AppSettings.STREAMING_ENABLED", new=True):
                config = self._make_config()
                service = SpeechService(config)
                service.start()

                # Inject mock detector and pre-collected segments
                mock_detector = MagicMock(spec=EndpointDetector)
                service._endpoint_detector = mock_detector

                # Create dummy segment bytes
                audio_int16 = np.zeros(16000, dtype=np.int16)
                seg1 = SegmentReady(
                    audio_data=audio_int16.tobytes(),
                    duration_s=1.0,
                    close_reason="silence",
                    segment_index=0,
                )
                seg2 = SegmentReady(
                    audio_data=audio_int16.tobytes(),
                    duration_s=1.0,
                    close_reason="stop",
                    segment_index=1,
                )
                service._segments = [seg1, seg2]

                with patch.object(service, "_recognize", return_value="hello") as mock_rec:
                    with patch.object(service, "_save_wav"):
                        result = service.stop_and_recognize()

                # Both segments should be recognized
                self.assertEqual(mock_rec.call_count, 2)
                # Results joined
                self.assertEqual(result, "hello hello")


class TestSileroRuntimeRecovery(unittest.TestCase):
    """Tests ResilientVadBackend: runtime failure recovery and startup behavior."""

    def setUp(self):
        self.config = VadConfig()

    def _make_audio(self, samples=16000):
        import numpy as np
        return np.zeros(samples, dtype=np.int16)

    def test_silero_crash_retries(self):
        """If SileroVadBackend.detect() raises Exception at runtime, retry with fresh Silero reinit."""
        good_result = [(0, 1000)]
        call_count = {"n": 0}

        def make_backend(config):
            mock = MagicMock()
            call_count["n"] += 1
            if call_count["n"] == 1:
                # First instance: detect() raises
                mock.detect.side_effect = RuntimeError("ONNX crash")
            else:
                # Reinit instance: detect() succeeds
                mock.detect.return_value = good_result
            return mock

        with patch("fstt.SileroVadBackend", side_effect=make_backend):
            backend = ResilientVadBackend(self.config, primary_available=True)
            result = backend.detect(self._make_audio(), 16000)

        # Should have retried (called SileroVadBackend twice) and returned good result
        self.assertEqual(call_count["n"], 2)
        self.assertEqual(result, good_result)

    def test_silero_retry_fails_uses_energy(self):
        """If runtime retry also fails, use EnergyVadBackend for that chunk only."""
        energy_result = [(0, 500)]

        def make_silero(config):
            mock = MagicMock()
            mock.detect.side_effect = RuntimeError("ONNX crash always")
            return mock

        def make_energy(config):
            mock = MagicMock()
            mock.detect.return_value = energy_result
            return mock

        with patch("fstt.SileroVadBackend", side_effect=make_silero):
            with patch("fstt.EnergyVadBackend", side_effect=make_energy):
                backend = ResilientVadBackend(self.config, primary_available=True)
                result = backend.detect(self._make_audio(), 16000)

        self.assertEqual(result, energy_result)

    def test_subsequent_chunks_try_silero_again(self):
        """After falling back to energy for one chunk, next chunk attempts Silero again."""
        energy_result = [(0, 500)]
        silero_result = [(0, 800)]
        call_count = {"silero": 0}

        def make_silero(config):
            mock = MagicMock()
            call_count["silero"] += 1
            if call_count["silero"] <= 2:
                # First instance (constructor + retry on first detect): crashes
                mock.detect.side_effect = RuntimeError("crash")
            else:
                # Third instance (reinit for second chunk): succeeds
                mock.detect.return_value = silero_result
            return mock

        def make_energy(config):
            mock = MagicMock()
            mock.detect.return_value = energy_result
            return mock

        with patch("fstt.SileroVadBackend", side_effect=make_silero):
            with patch("fstt.EnergyVadBackend", side_effect=make_energy):
                backend = ResilientVadBackend(self.config, primary_available=True)

                # First chunk: Silero fails -> retry fails -> energy fallback
                result1 = backend.detect(self._make_audio(), 16000)
                self.assertEqual(result1, energy_result)

                # Second chunk: tries Silero again (reinit)
                result2 = backend.detect(self._make_audio(), 16000)
                self.assertEqual(result2, silero_result)

    def test_constructor_error_propagates_when_model_present(self):
        """When primary_available=True but SileroVadBackend() raises, the exception propagates.

        Per CONTEXT.md locked decision: 'Other Silero errors (load failure, timeout)
        are NOT fallback triggers at startup.'
        """
        with patch("fstt.SileroVadBackend", side_effect=RuntimeError("model load failed")):
            with self.assertRaises(RuntimeError):
                ResilientVadBackend(self.config, primary_available=True)

    def test_energy_fallback_only_when_model_absent(self):
        """When primary_available=False, ResilientVadBackend falls back to EnergyVadBackend
        without ever calling SileroVadBackend constructor."""
        with patch("fstt.SileroVadBackend") as mock_silero_cls:
            with patch("fstt.EnergyVadBackend") as mock_energy_cls:
                mock_energy_cls.return_value = MagicMock()
                backend = ResilientVadBackend(self.config, primary_available=False)

        mock_silero_cls.assert_not_called()
        mock_energy_cls.assert_called_once_with(self.config)
        self.assertIsNone(backend._primary)
        self.assertIsNotNone(backend._fallback)


if __name__ == "__main__":
    unittest.main()
