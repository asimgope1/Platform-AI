import asyncio
import io
import json
import logging
import os
import time
import wave
from threading import Lock
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download

from platform_core.contracts.providers import BaseSpeechToTextAdapter

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "manasdutta04/indic-conformer-600m-multilingual-onnx"


class IndicConformerONNXSpeechToTextAdapter(BaseSpeechToTextAdapter):
    """Local 8-bit ONNX IndicConformer ASR adapter for Hindi ('hi') and Odia ('or')."""

    def __init__(self, provider_id: str = "indic_conformer_onnx", config: Optional[Dict[str, Any]] = None):
        super().__init__(provider_id, config or {})
        self.repo_id = (config or {}).get("repo_id") or os.getenv("INDIC_CONFORMER_ONNX_REPO", DEFAULT_REPO_ID)
        self._load_lock = Lock()
        self._enc: Optional[ort.InferenceSession] = None
        self._dec: Optional[ort.InferenceSession] = None
        self._langs: Optional[Dict[str, Any]] = None
        self._mel_fb: Optional[np.ndarray] = None
        self._win_512: Optional[np.ndarray] = None

    def _ensure_loaded(self) -> None:
        if self._enc is not None:
            return
        with self._load_lock:
            if self._enc is not None:
                return
            try:
                model_dir = snapshot_download(repo_id=self.repo_id, local_files_only=True)
            except Exception:
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
                model_dir = snapshot_download(repo_id=self.repo_id)

            with open(os.path.join(model_dir, "languages.json"), "r", encoding="utf-8") as f:
                self._langs = json.load(f)
            self._mel_fb = np.fromfile(
                os.path.join(model_dir, "mel_filters.f32"), dtype=np.float32
            ).reshape(257, 80)

            win_512 = np.zeros(512, dtype=np.float32)
            win_512[56:456] = np.hanning(400).astype(np.float32)
            self._win_512 = win_512

            self._enc = ort.InferenceSession(
                os.path.join(model_dir, "encoder.onnx"), providers=["CPUExecutionProvider"]
            )
            self._dec = ort.InferenceSession(
                os.path.join(model_dir, "ctc_decoder.onnx"), providers=["CPUExecutionProvider"]
            )
            logger.info("[IndicConformer ONNX] Loaded %s on CPUExecutionProvider", self.repo_id)

    def _decode_wav_16k(self, audio_bytes: bytes) -> tuple[np.ndarray, float]:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            pcm = wf.readframes(wf.getnframes())
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        duration = round(len(audio) / max(1, sr), 3)
        if sr != 16000 and len(audio) > 0:
            target_len = int(round(len(audio) * 16000 / sr))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, target_len),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
        return audio, duration

    def _transcribe_sync(self, audio_bytes: bytes, language: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_loaded()
        lang_key = language if language in self._langs else "hi"
        lang_ids = self._langs[lang_key]["ids"]
        lang_tokens = self._langs[lang_key]["tokens"]

        audio, duration = self._decode_wav_16k(audio_bytes)
        if len(audio) < 1600:
            return {"text": "", "language": lang_key, "duration": duration, "words": []}

        transcripts = []
        for start in range(0, len(audio), 15 * 16000):
            chunk = audio[start : start + 15 * 16000]
            if len(chunk) < 1600:
                continue
            chunk = np.append(chunk[0], chunk[1:] - 0.97 * chunk[:-1]).astype(np.float32)
            padded = np.pad(chunk, 256, mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(padded, 512)[::160]
            spec = np.abs(np.fft.rfft(frames * self._win_512, n=512)) ** 2
            mel = (spec @ self._mel_fb).T
            log_mel = np.log(mel + (2.0**-24)).astype(np.float32)
            log_mel = (log_mel - log_mel.mean(axis=1, keepdims=True)) / (
                log_mel.std(axis=1, keepdims=True) + 1e-5
            )
            feats = log_mel[None, :, :]
            length = np.array([feats.shape[2]], dtype=np.int64)
            enc_out, _ = self._enc.run(None, {"audio_signal": feats, "length": length})
            logprobs = self._dec.run(None, {"encoder_output": enc_out})[0][0]
            pred = np.argmax(logprobs[:, lang_ids], axis=-1)

            tokens, prev = [], -1
            for p in pred:
                p = int(p)
                if p != prev and p != 256:
                    tok = lang_tokens[p]
                    if tok not in ("<blk>", "<pad>"):
                        tokens.append(tok)
                prev = p
            text_chunk = "".join(tokens).replace("\u2581", " ").strip()
            if text_chunk:
                transcripts.append(text_chunk)

        full_text = " ".join(transcripts).strip()
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "text": full_text,
            "language": lang_key,
            "duration": duration,
            "words": [],
            "diagnostics": {
                "provider": "indic_conformer_onnx",
                "inference_ms": inference_ms,
                "duration_s": duration,
            },
        }

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        model: str = "indic-conformer-onnx",
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not audio_bytes:
            return {"text": "", "language": language or "hi", "duration": 0.0, "words": []}
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, language or "hi")
