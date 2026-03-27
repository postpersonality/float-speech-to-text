#!/usr/bin/env python3
"""
Offline test: feed recording-long.wav through EndpointDetector + VAD pipeline.
Simulates sounddevice callbacks to reproduce real-time behavior.

Usage:
    python3 tools/test_pipeline_offline.py [--recognize] [--chunk-size 1024]
"""
import sys
import os
import time
import wave
import argparse

# Mock external deps before importing fstt (same pattern as test files)
from unittest.mock import MagicMock

gi = MagicMock()
sys.modules["gi"] = gi
sys.modules["gi.repository"] = MagicMock()
sys.modules["gi.repository.Gtk"] = MagicMock()
sys.modules["gi.repository.GtkLayerShell"] = MagicMock()
sys.modules["gi.repository.Gdk"] = MagicMock()
sys.modules["gi.repository.GLib"] = MagicMock()
sys.modules["sounddevice"] = MagicMock()
sys.modules["optimum"] = MagicMock()
sys.modules["optimum.onnxruntime"] = MagicMock()
sys.modules["transformers"] = MagicMock()
sys.modules["httpx"] = MagicMock()

# Keep onnx_asr real if available, mock otherwise
try:
    import onnx_asr as _real_onnx_asr
except ImportError:
    sys.modules["onnx_asr"] = MagicMock()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from fstt import (
    EndpointDetector,
    VadConfig,
    SileroVadBackend,
    EnergyVadBackend,
    ResilientVadBackend,
    _silero_model_available,
    create_vad_backend,
    SegmentReady,
    _DetectorState,
    AppSettings,
)


WAV_PATH = os.path.join(os.path.dirname(__file__), "..", "research-long-asr", "recording-long.wav")


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Load WAV file as int16 numpy array."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
        audio = np.frombuffer(raw, dtype=np.int16)
    return audio, sr


class SegmentCollector:
    """Collects segments from EndpointDetector callbacks."""

    def __init__(self):
        self.segments: list[dict] = []

    def on_segment(self, audio_data: bytes, duration_s: float, close_reason: str, segment_index: int):
        audio = np.frombuffer(audio_data, dtype=np.int16)
        self.segments.append({
            "index": segment_index,
            "duration_s": duration_s,
            "close_reason": close_reason,
            "samples": len(audio),
            "audio": audio,
        })
        print(f"  [seg {segment_index:2d}] {duration_s:6.1f}s  reason={close_reason:10s}  samples={len(audio)}")


def run_pipeline(audio: np.ndarray, sample_rate: int, chunk_size: int, use_silero: bool):
    """Feed audio through EndpointDetector in chunks, return segments."""
    config = VadConfig(
        end_silence_ms=AppSettings.VAD_END_SILENCE_MS,
        min_segment_s=AppSettings.VAD_MIN_SEGMENT_S,
        soft_max_segment_s=AppSettings.VAD_SOFT_MAX_SEGMENT_S,
        hard_max_segment_s=AppSettings.VAD_HARD_MAX_SEGMENT_S,
        start_threshold=AppSettings.VAD_START_THRESHOLD,
        neg_threshold=AppSettings.VAD_NEG_THRESHOLD,
        speech_pad_ms=AppSettings.VAD_SPEECH_PAD_MS,
        energy_rms_threshold=AppSettings.VAD_ENERGY_RMS_THRESHOLD,
    )

    print(f"\nVadConfig: end_silence={config.end_silence_ms}ms min_seg={config.min_segment_s}s "
          f"soft_max={config.soft_max_segment_s}s hard_max={config.hard_max_segment_s}s")

    # Create VAD backend
    if use_silero and _silero_model_available():
        print("Using: SileroVadBackend (model found)")
        vad = SileroVadBackend(config)
    else:
        if use_silero:
            print("Using: EnergyVadBackend (Silero model not found)")
        else:
            print("Using: EnergyVadBackend (forced)")
        vad = EnergyVadBackend(config)

    collector = SegmentCollector()
    detector = EndpointDetector(
        vad=vad,
        config=config,
        on_segment=collector.on_segment,
        sample_rate=sample_rate,
        # Production settings: throttle + sliding window
        vad_interval_s=0.5,
        vad_window_s=5.0,
        min_vad_buffer_s=1.0,
    )

    total_samples = len(audio)
    total_chunks = (total_samples + chunk_size - 1) // chunk_size
    print(f"\nFeeding {total_samples} samples ({total_samples/sample_rate:.1f}s) "
          f"in {total_chunks} chunks of {chunk_size} samples ({chunk_size/sample_rate*1000:.0f}ms each)")
    print(f"\nSegments emitted during feed:")

    t0 = time.time()
    errors = 0
    for i in range(0, total_samples, chunk_size):
        chunk = audio[i:i + chunk_size]
        try:
            detector.feed_audio(chunk)
        except Exception as e:
            errors += 1
            elapsed = i / sample_rate
            if errors <= 5:
                print(f"  [ERROR at {elapsed:.1f}s] {type(e).__name__}: {e}")
            elif errors == 6:
                print(f"  ... suppressing further errors")

    # flush remaining
    print(f"\nFlushing remaining buffer...")
    try:
        detector.flush_stop()
    except Exception as e:
        print(f"  [FLUSH ERROR] {type(e).__name__}: {e}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Pipeline complete in {elapsed:.2f}s")
    print(f"  Total segments: {len(collector.segments)}")
    print(f"  Feed errors: {errors}")

    if collector.segments:
        durations = [s["duration_s"] for s in collector.segments]
        total_seg_dur = sum(durations)
        print(f"  Total segment audio: {total_seg_dur:.1f}s / {total_samples/sample_rate:.1f}s input")
        print(f"  Avg segment: {np.mean(durations):.1f}s")
        print(f"  Min segment: {min(durations):.1f}s")
        print(f"  Max segment: {max(durations):.1f}s")
        print(f"  P95 segment: {np.percentile(durations, 95):.1f}s")

        reasons = {}
        for s in collector.segments:
            reasons[s["close_reason"]] = reasons.get(s["close_reason"], 0) + 1
        print(f"  Close reasons: {reasons}")

        # Check for audio coverage
        coverage_pct = total_seg_dur / (total_samples / sample_rate) * 100
        print(f"  Audio coverage: {coverage_pct:.1f}%")
    else:
        print("  WARNING: No segments produced!")

    return collector


def run_recognize(collector, sample_rate: int):
    """Recognize segments with onnx_asr (if available)."""
    try:
        import onnx_asr
        model = onnx_asr.load("gigaam-v3-e2e-rnnt")
    except Exception as e:
        print(f"\nCannot load ASR model: {e}")
        return

    print(f"\nRecognizing {len(collector.segments)} segments...")
    results = []
    for seg in collector.segments:
        audio_f32 = seg["audio"].astype(np.float32) / 32768.0
        try:
            text = model.recognize(audio_f32, sample_rate)
            results.append(text)
            print(f"  [seg {seg['index']:2d}] ({seg['duration_s']:.1f}s {seg['close_reason']:10s}) {text[:80]}...")
        except Exception as e:
            print(f"  [seg {seg['index']:2d}] ERROR: {e}")
            results.append("")

    full_text = " ".join(r for r in results if r)
    print(f"\n{'='*60}")
    print(f"Full text ({len(full_text)} chars, {len(full_text.split())} words):")
    print(full_text[:500])
    if len(full_text) > 500:
        print(f"... ({len(full_text) - 500} more chars)")


def main():
    parser = argparse.ArgumentParser(description="Test EndpointDetector pipeline offline")
    parser.add_argument("--recognize", action="store_true", help="Also run ASR on segments")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Chunk size in samples (default 1024 = 64ms)")
    parser.add_argument("--energy", action="store_true", help="Force energy VAD (skip Silero)")
    parser.add_argument("--wav", default=WAV_PATH, help="Path to WAV file")
    args = parser.parse_args()

    print(f"Loading: {args.wav}")
    audio, sr = load_wav(args.wav)
    print(f"Audio: {len(audio)} samples, {sr}Hz, {len(audio)/sr:.1f}s")

    collector = run_pipeline(audio, sr, args.chunk_size, use_silero=not args.energy)

    if args.recognize:
        run_recognize(collector, sr)


if __name__ == "__main__":
    main()
