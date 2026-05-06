#!/usr/bin/env python3
"""
Offline end-to-end test for Phase 2 streaming pipeline.

Feeds research-long-asr/recording-long.wav through:
  EndpointDetector -> StreamingAsrWorker -> transcript.jsonl
                                          -> TranscriptAssembler -> final.txt

Usage:
    python3 tools/test_streaming_offline.py [--recordings-dir DIR]
                                            [--chunk-size N] [--energy]
                                            [--max-attempts N] [--keep-last N]
                                            [--wav PATH]
"""
import sys
import os
import time
import wave
import argparse
import threading
from unittest.mock import MagicMock

# Mock external deps before fstt import (mirror tools/test_pipeline_offline.py)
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
try:
    import onnx_asr as _real_onnx_asr   # noqa: F401
except ImportError:
    sys.modules["onnx_asr"] = MagicMock()

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from fstt import (
    EndpointDetector, VadConfig, ResilientVadBackend, _silero_model_available,
    AppSettings,
    StreamingSession, StreamingAsrWorker, TranscriptAssembler,
)
import onnx_asr

DEFAULT_WAV = os.path.join(os.path.dirname(__file__), "..", "research-long-asr", "recording-long.wav")


def load_wav(path: str):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        audio = np.frombuffer(wf.readframes(n), dtype=np.int16)
    return audio, sr


def run(args):
    # 1. Load audio
    print(f"Loading: {args.wav}")
    audio, sr = load_wav(args.wav)
    total_s = len(audio) / sr
    print(f"Audio: {len(audio)} samples, {sr}Hz, {total_s:.1f}s")

    # 2. Cleanup old sessions, create new session
    recordings_dir = os.path.abspath(args.recordings_dir)
    os.makedirs(recordings_dir, exist_ok=True)
    StreamingSession.cleanup_old_sessions(recordings_dir, args.keep_last)
    session = StreamingSession(recordings_dir, StreamingSession.make_session_id())
    session.create_dirs()
    print(f"Session: {session.session_id}")
    print(f"  dir : {session.session_dir}")
    print(f"  jsonl: {session.jsonl_path}")
    print(f"  final: {session.final_path}")

    # 3. Load ASR model
    model_name = AppSettings.__dict__.get("MODEL_NAME") or os.environ.get(
        "FSTT_ONNX_ASR_MODEL", "gigaam-v3-e2e-rnnt"
    )
    print(f"Loading ASR model: {model_name} ...")
    t_load = time.time()
    model = onnx_asr.load_model(model_name)
    print(f"  loaded in {time.time()-t_load:.1f}s")

    # 4. Build VAD + EndpointDetector + StreamingAsrWorker
    vad_config = VadConfig(
        end_silence_ms=AppSettings.VAD_END_SILENCE_MS,
        min_segment_s=AppSettings.VAD_MIN_SEGMENT_S,
        soft_max_segment_s=AppSettings.VAD_SOFT_MAX_SEGMENT_S,
        hard_max_segment_s=AppSettings.VAD_HARD_MAX_SEGMENT_S,
        start_threshold=AppSettings.VAD_START_THRESHOLD,
        neg_threshold=AppSettings.VAD_NEG_THRESHOLD,
        speech_pad_ms=AppSettings.VAD_SPEECH_PAD_MS,
        energy_rms_threshold=AppSettings.VAD_ENERGY_RMS_THRESHOLD,
    )
    primary = (not args.energy) and _silero_model_available()
    if primary:
        print("VAD: Silero (primary)")
    else:
        print("VAD: Energy (forced or Silero unavailable)")
    vad = ResilientVadBackend(vad_config, primary_available=primary)

    active = {"sid": session.session_id}
    worker = StreamingAsrWorker(
        model=model,
        session=session,
        sample_rate=sr,
        max_attempts=args.max_attempts,
        reinit_model_on_retry=False,
        is_session_active=lambda sid: sid == active["sid"],
        model_factory=lambda: onnx_asr.load_model(model_name),
    )

    seg_count = {"n": 0}
    def on_segment(audio_data, duration_s, close_reason, segment_index):
        seg_count["n"] += 1
        print(f"  [seg {segment_index:2d}] {duration_s:6.1f}s  reason={close_reason:10s}  enqueue")
        from fstt import SegmentReady
        worker.enqueue(SegmentReady(
            audio_data=audio_data,
            duration_s=duration_s,
            close_reason=close_reason,
            segment_index=segment_index,
        ))

    detector = EndpointDetector(
        vad=vad,
        config=vad_config,
        on_segment=on_segment,
        sample_rate=sr,
        vad_interval_s=0.5,
        vad_window_s=5.0,
        min_vad_buffer_s=1.0,
    )

    # 5. Feed audio in chunks (simulates sounddevice callback timing)
    chunk = args.chunk_size
    total_chunks = (len(audio) + chunk - 1) // chunk
    print(f"\nFeeding {total_chunks} chunks of {chunk} samples ({chunk/sr*1000:.0f}ms each)...")
    t0 = time.time()
    feed_errors = 0
    for i in range(0, len(audio), chunk):
        try:
            detector.feed_audio(audio[i:i+chunk])
        except Exception as e:
            feed_errors += 1
            if feed_errors <= 5:
                print(f"  feed error at {i/sr:.1f}s: {type(e).__name__}: {e}")
    try:
        detector.flush_stop()
    except Exception as e:
        print(f"  flush_stop error: {type(e).__name__}: {e}")
    feed_elapsed = time.time() - t0
    print(f"Feed phase complete in {feed_elapsed:.2f}s ({total_s/feed_elapsed:.1f}x real-time)")
    print(f"Segments enqueued: {seg_count['n']}")

    # 6. Drain + stop worker
    print("\nDraining worker...")
    t1 = time.time()
    worker.drain()
    worker.stop()
    drain_elapsed = time.time() - t1
    print(f"Drain phase complete in {drain_elapsed:.2f}s")

    # 7. Assemble final transcript
    print("\nAssembling transcript...")
    t2 = time.time()
    assembler = TranscriptAssembler(dedup_window_words=AppSettings.DEDUP_WINDOW_WORDS)
    final_text = assembler.assemble(session.jsonl_path)
    try:
        with open(session.final_path, "w", encoding="utf-8") as f:
            f.write(final_text)
    except Exception as e:
        print(f"  final.txt write error: {e}")
    assemble_elapsed = time.time() - t2
    print(f"Assembly complete in {assemble_elapsed:.2f}s")

    # 8. Summary
    # Re-read JSONL to count successes/errors
    successes, errors = 0, 0
    try:
        import json as _json
        with open(session.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = _json.loads(line)
                if rec.get("type") == "segment":
                    successes += 1
                elif rec.get("type") == "error":
                    errors += 1
    except FileNotFoundError:
        pass

    print("\n" + "=" * 60)
    print("PHASE 2 OFFLINE PIPELINE SUMMARY")
    print("=" * 60)
    print(f"Audio duration : {total_s:.1f}s")
    print(f"Feed time      : {feed_elapsed:.2f}s ({total_s/max(feed_elapsed,0.001):.1f}x real-time)")
    print(f"Drain time     : {drain_elapsed:.2f}s (ASR work that was overlapped with feed)")
    print(f"Assemble time  : {assemble_elapsed:.2f}s")
    print(f"Total time     : {feed_elapsed+drain_elapsed+assemble_elapsed:.2f}s")
    print(f"Segments       : {seg_count['n']} enqueued")
    print(f"  successes    : {successes}")
    print(f"  errors       : {errors}")
    print(f"Final text     : {len(final_text)} chars, {len(final_text.split())} words")
    print(f"Session dir    : {session.session_dir}")
    print(f"transcript.jsonl: {session.jsonl_path}")
    print(f"final.txt      : {session.final_path}")
    print("\nFinal text preview (first 800 chars):")
    print(final_text[:800])
    if len(final_text) > 800:
        print(f"... ({len(final_text)-800} more chars)")
    return 0 if errors == 0 else 1


def main():
    p = argparse.ArgumentParser(description="Phase 2 offline streaming pipeline test")
    p.add_argument("--wav", default=DEFAULT_WAV)
    p.add_argument("--recordings-dir", default=os.path.join(os.path.dirname(__file__), "..", "recordings"))
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--energy", action="store_true", help="Force energy VAD")
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--keep-last", type=int, default=10)
    args = p.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
