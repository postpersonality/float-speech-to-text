#!/usr/bin/env python3
"""
Minimal standalone transcription example for self-contained Cohere ONNX exports.

Default model:
    tristanripke/cohere-transcribe-onnx-int8

Usage:
    python3 tools/test_cohere_onnx_standalone.py --audio recording.wav
    python3 tools/test_cohere_onnx_standalone.py --audio sample.wav --model-dir /path/to/model

This script does not use transformers or trust_remote_code.
If --model-dir is not provided, it downloads only ONNX/tokens artifacts from Hugging Face.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import wave

import numpy as np
import onnxruntime as ort


DEFAULT_REPO = "tristanripke/cohere-transcribe-onnx-int8"
ENCODER_FILE = "cohere-encoder.int8.onnx"
ENCODER_DATA_FILE = "cohere-encoder.int8.onnx.data"
DECODER_FILE = "cohere-decoder.int8.onnx"
DECODER_DATA_FILE = "cohere-decoder.int8.onnx.data"
TOKENS_FILE = "tokens.txt"

N_LAYERS = 8
HEADS = 8
HEAD_DIM = 128
MAX_CTX = 1024
CHUNK_SECONDS = 30
OVERLAP_SECONDS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone test for self-contained Cohere ONNX transcription"
    )
    parser.add_argument("--audio", required=True, help="Path to 16kHz PCM WAV file")
    parser.add_argument(
        "--model",
        default=DEFAULT_REPO,
        help="Hugging Face repo id to download weights from",
    )
    parser.add_argument(
        "--model-dir",
        help="Local directory with cohere-encoder.int8.onnx / decoder / tokens.txt",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Language code for the prompt, e.g. en, de, fr",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum decoder steps per chunk",
    )
    return parser.parse_args()


def log(message: str) -> None:
    print(message, file=sys.stderr)


def resolve_model_dir(model_dir: str | None, repo_id: str) -> pathlib.Path:
    if model_dir:
        path = pathlib.Path(model_dir).expanduser().resolve()
        if not path.is_dir():
            raise RuntimeError(f"model dir not found: {path}")
        return path

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub is required for automatic model download. "
            "Either install it or pass --model-dir."
        ) from e

    patterns = [
        ENCODER_FILE,
        ENCODER_DATA_FILE,
        DECODER_FILE,
        DECODER_DATA_FILE,
        TOKENS_FILE,
    ]

    # First try to reuse an existing cached snapshot without any network access.
    try:
        cached_path = pathlib.Path(
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=patterns,
                local_files_only=True,
            )
        )
        validate_model_dir(cached_path)
        log(f"Using cached model from {cached_path}")
        return cached_path
    except Exception:
        pass

    log(f"Downloading model weights from {repo_id} ...")
    return pathlib.Path(
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=patterns,
        )
    )


def validate_model_dir(model_dir: pathlib.Path) -> None:
    required = [ENCODER_FILE, ENCODER_DATA_FILE, DECODER_FILE, TOKENS_FILE]
    missing = [name for name in required if not (model_dir / name).exists()]
    if missing:
        raise RuntimeError(
            f"model dir is missing required files: {', '.join(missing)}"
        )


def load_audio(wav_path: str) -> np.ndarray:
    with wave.open(wav_path, "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        audio_bytes = wav_file.readframes(wav_file.getnframes())

    if sample_width != 2:
        raise RuntimeError(
            f"unsupported WAV sample width: {sample_width}; expected 16-bit PCM"
        )
    if sample_rate != 16000:
        raise RuntimeError(
            f"unsupported sample rate: {sample_rate}; expected exactly 16000 Hz"
        )

    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio / 32768.0


def load_tokens(tokens_path: pathlib.Path) -> tuple[dict[int, str], dict[str, int]]:
    id_to_token: dict[int, str] = {}
    with tokens_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").rsplit(" ", 1)
            if len(parts) != 2:
                continue
            token, token_id = parts
            id_to_token[int(token_id)] = token
    token_to_id = {token: token_id for token_id, token in id_to_token.items()}
    return id_to_token, token_to_id


def build_prompt_ids(language: str, token_to_id: dict[str, int]) -> list[int]:
    prompt_tokens = [
        "<|startofcontext|>",
        "<|startoftranscript|>",
        "<|emo:undefined|>",
        f"<|{language}|>",
        f"<|{language}|>",
        "<|pnc|>",
        "<|noitn|>",
        "<|notimestamp|>",
        "<|nodiarize|>",
    ]
    missing = [token for token in prompt_tokens if token not in token_to_id]
    if missing:
        raise RuntimeError(f"token(s) not found in vocabulary: {', '.join(missing)}")
    return [token_to_id[token] for token in prompt_tokens]


def iter_audio_chunks(audio: np.ndarray, sample_rate: int = 16000) -> list[np.ndarray]:
    chunk_samples = CHUNK_SECONDS * sample_rate
    stride_samples = (CHUNK_SECONDS - OVERLAP_SECONDS) * sample_rate

    if len(audio) <= chunk_samples:
        return [audio]

    chunks = []
    start = 0
    while start < len(audio):
        end = min(start + chunk_samples, len(audio))
        chunks.append(audio[start:end])
        if end >= len(audio):
            break
        start += stride_samples
    return chunks


def get_providers() -> list[str]:
    preferred = [
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    available = ort.get_available_providers()
    providers = [provider for provider in preferred if provider in available]
    return providers or ["CPUExecutionProvider"]


def decode_chunk(
    encoder_session: ort.InferenceSession,
    decoder_session: ort.InferenceSession,
    audio_chunk: np.ndarray,
    prompt_ids: list[int],
    eos_id: int,
    max_new_tokens: int,
) -> list[int]:
    cross_k, cross_v = encoder_session.run(
        None, {"audio": audio_chunk.reshape(1, -1).astype(np.float32)}
    )

    self_k = np.zeros((N_LAYERS, 1, HEADS, MAX_CTX, HEAD_DIM), dtype=np.float32)
    self_v = np.zeros((N_LAYERS, 1, HEADS, MAX_CTX, HEAD_DIM), dtype=np.float32)

    generated = list(prompt_ids)
    current = np.array([prompt_ids], dtype=np.int64)
    offset = np.array(0, dtype=np.int64)

    for _ in range(max_new_tokens):
        logits, self_k, self_v = decoder_session.run(
            None,
            {
                "tokens": current,
                "in_n_layer_self_k_cache": self_k,
                "in_n_layer_self_v_cache": self_v,
                "n_layer_cross_k": cross_k,
                "n_layer_cross_v": cross_v,
                "offset": offset,
            },
        )
        next_id = int(np.argmax(logits[0, -1, :]))
        if next_id == eos_id:
            break
        generated.append(next_id)
        offset = np.array(int(offset) + current.shape[1], dtype=np.int64)
        current = np.array([[next_id]], dtype=np.int64)

    return generated[len(prompt_ids) :]


def tokens_to_text(token_ids: list[int], id_to_token: dict[int, str]) -> str:
    return "".join(
        id_to_token.get(token_id, "").replace("▁", " ")
        for token_id in token_ids
        if not id_to_token.get(token_id, "").startswith("<|")
    ).strip()


def main() -> int:
    args = parse_args()

    model_dir = resolve_model_dir(args.model_dir, args.model)
    validate_model_dir(model_dir)
    id_to_token, token_to_id = load_tokens(model_dir / TOKENS_FILE)
    prompt_ids = build_prompt_ids(args.language, token_to_id)
    eos_id = token_to_id["<|endoftext|>"]

    providers = get_providers()
    log(f"Using providers: {providers}")
    log(f"Using model dir: {model_dir}")

    encoder_session = ort.InferenceSession(
        str(model_dir / ENCODER_FILE),
        providers=providers,
    )
    decoder_session = ort.InferenceSession(
        str(model_dir / DECODER_FILE),
        providers=providers,
    )

    audio = load_audio(args.audio)
    chunks = iter_audio_chunks(audio)
    if len(chunks) > 1:
        log(
            f"Audio is longer than {CHUNK_SECONDS}s, splitting into {len(chunks)} overlapping chunks"
        )

    parts = []
    for index, chunk in enumerate(chunks, start=1):
        log(f"Transcribing chunk {index}/{len(chunks)} ({len(chunk) / 16000:.1f}s)")
        token_ids = decode_chunk(
            encoder_session,
            decoder_session,
            chunk,
            prompt_ids,
            eos_id,
            args.max_new_tokens,
        )
        text = tokens_to_text(token_ids, id_to_token)
        if text:
            parts.append(text)

    print(" ".join(parts).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
