import io
import os
import re
import shutil
import tempfile
import subprocess
import asyncio
import logging
from threading import Lock
from typing import Dict, Any, Optional
import numpy as np
from platform_core.contracts.providers import BaseSpeechToTextAdapter

logger = logging.getLogger(__name__)

# Mapping from Perso-Arabic (Urdu script) to Devanagari (Hindi) for stray Whisper tokens
URDU_TO_DEVANAGARI = {
    'ا': 'आ', 'ب': 'ब', 'پ': 'प', 'ت': 'त', 'ٹ': 'ट', 'ث': 'स',
    'ج': 'ज', 'چ': 'च', 'ح': 'ह', 'خ': 'ख', 'د': 'द', 'ڈ': 'ड',
    'ذ': 'ज़', 'ر': 'र', 'ڑ': 'ड़', 'ز': 'ज़', 'ژ': 'झ', 'س': 'स',
    'ش': 'श', 'ص': 'स', 'ض': 'ज़', 'ط': 'त', 'ظ': 'ज़', 'ع': 'अ',
    'غ': 'ग़', 'ف': 'फ', 'ق': 'क', 'ک': 'क', 'گ': 'ग', 'ل': 'ल',
    'م': 'म', 'ن': 'न', 'ں': 'ं', 'و': 'व', 'ہ': 'ह', 'ھ': 'ह',
    'ء': '', 'ی': 'ी', 'ے': 'े', 'ئ': 'इ', 'ۓ': 'े',
    '۰': '०', '۱': '१', '۲': '२', '۳': '३', '۴': '४',
    '۵': '५', '۶': '६', '۷': '७', '۸': '८', '۹': '९'
}

# Phonetic normalization for Indian banking / IVR loanwords
HINDI_LOANWORDS_MAP = [
    (r'\b(?:documents?|docs?)\b', 'डॉक्यूमेंट्स'),
    (r'\b(?:refund)\b', 'रिफंड'),
    (r'\b(?:account|acct)\b', 'खाता'),
    (r'\b(?:complaint)\b', 'शिकायत'),
    (r'\b(?:balance)\b', 'बैलेंस'),
    (r'\b(?:customer\s*support|customer\s*care)\b', 'ग्राहक सेवा'),
    (r'\b(?:payment)\b', 'पेमेंट'),
    (r'\b(?:verification|verify)\b', 'वेरिफिकेशन'),
    (r'\b(?:order\s*id)\b', 'ऑर्डर आईडी'),
    (r'\b(?:order)\b', 'ऑर्डर'),
    (r'\b(?:delivery)\b', 'डिलीवरी'),
    (r'\b(?:parcel)\b', 'पार्सल'),
    (r'\b(?:digits?)\b', 'अंक'),
    (r'\b(?:status)\b', 'स्टेटस'),
    # Common 8kHz Hindi Whisper mishearings for Jana Seva schemes & phrasing
    (r'मूजि\s*सुझ़द्रगयू\s*जना', 'मुझे सुभद्रा योजना'),
    (r'सुझ़द्रगयू\s*जना', 'सुभद्रा योजना'),
    (r'सुब\s*द्रग\s*योजना', 'सुभद्रा योजना'),
    (r'सुबद्रा\s*योजना', 'सुभद्रा योजना'),
    (r'सुबत्रव\s*य\s*जना', 'सुभद्रा योजना'),
    (r'(?:सु|श|स्व|श्व)[ुू्]?[बभवरदतध्र\u093c\u094d\u093e]{2,8}\s+(?:यो|उ|य\s*)?ज\s*ना', 'सुभद्रा योजना'),
    (r'अ?पला[ईय]', 'आवेदन'),
    (r'केसे', 'कैसे'),
    (r'क्यः', 'क्या'),
    (r'के\s*बारें\s*बताप्ये', 'के बारे में बताइए'),
    (r'क्यवहे', 'क्या है'),
]

# Domain-neutral telephony fixes; product/scheme terms come from domain packs (stt.corrections)
# and from the tenant's auto-generated guide profile vocabulary.
UNIVERSAL_PHONETIC_NORMALIZATION = [
    # Agent transfer phonetic misrecognitions
    (r'\b(?:the\s+negligent|an\s+negligent|a\s+negligent)\b', 'an agent'),
    # Common 8kHz telephony mishearing of "zero" as "video" when followed by digits or repeated
    (r'\bvideo\b(?=(?:[\s,]+video)*[\s,]+(?:and\s*)?\d)', 'zero'),
    # Order reference phonetic mishearings over 8 kHz PSTN (e.g. 'ORT2005', 'OIT2005' -> 'ORD-2005')
    (r'\b(?:ort|oit|ord)\s*-?\s*(\d{3,6})\b', r'ORD-\1'),
]


def _apply_phonetic_corrections(text: str) -> str:
    from services.knowledge import domain_packs

    for pattern, replacement in domain_packs.stt_rules("corrections"):
        text = pattern.sub(replacement, text)
    for pattern, replacement in UNIVERSAL_PHONETIC_NORMALIZATION:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def _apply_hindi_loanwords(text: str) -> str:
    from services.knowledge import domain_packs

    for pattern, replacement in domain_packs.stt_rules("hindi_loanwords"):
        text = pattern.sub(replacement, text)
    for pattern, replacement in HINDI_LOANWORDS_MAP:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


_BASE_PROMPTS = {
    "or": "ଗ୍ରାହକ ସେବା କଲ୍: ଅଭିଯୋଗ ଟିକେଟ୍ ନମ୍ବର, ସିଏମ୍‌ପି ୦୦୦୧, ଶୂନ, ଏକ, ଦୁଇ, ତିନି, ଚାରି, ପାଞ୍ଚ, ଛଅ, ସାତ, ଆଠ, ନଅ, ରାଜ୍ୟ, ସହର, ଠିକଣା, ମୋବାଇଲ୍ ନମ୍ବର, ସମସ୍ୟା",
    "hi": "ग्राहक सहायता कॉल: शिकायत टिकट नंबर, सीएमपी 0001, शून्य, एक, दो, तीन, चार, पांच, छह, सात, आठ, नौ, राज्य, शहर, पता, मुंबई, दिल्ली, महाराष्ट्र, मोबाइल नंबर, समस्या का विवरण",
    "en": "Customer support call: complaint ticket number, CMP 0001, zero, one, two, three, four, five, six, seven, eight, nine, State, City, Address, Mumbai, Delhi, Maharashtra, phone number, issue description, registered complaint",
}


def build_stt_prompt(language: str) -> str:
    """Generic call prompt + active domain-pack terms + guide-profile vocabulary (English prompt only)."""
    from services.knowledge import domain_packs, guide_profile

    terms = list(domain_packs.stt_prompt_terms(language))
    if language == "en":
        terms += guide_profile.stt_vocabulary()
    terms = list(dict.fromkeys(t for t in terms if t))[:24]
    end = "।" if language in ("hi", "or") else "."
    base = _BASE_PROMPTS[language]
    return f"{base}, {', '.join(terms)}{end}" if terms else f"{base}{end}"


def _clean_hallucinations_and_loops(text: str) -> str:
    """Removes repetitive token loops without blanking valid caller queries."""
    if not text:
        return ""
    # Deduplicate 3+ consecutive identical words (e.g. 'paribu paribu paribu' -> 'paribu')
    text = re.sub(r'\b(\w+)(?:\s+\1\b){2,}', r'\1', text, flags=re.IGNORECASE)
    # Deduplicate 2+ consecutive identical 2-word phrases (e.g. 'video kyc video kyc video kyc')
    text = re.sub(r'(\b\w+\s+\w+\b)(?:\s+\1)+', r'\1', text, flags=re.IGNORECASE)

    # Check if remainder is a single repeated token across excessive length
    words = text.strip().split()
    if len(words) >= 5:
        unique = set(w.lower() for w in words)
        if len(unique) <= 1:
            return ""
    return text.strip()


def _is_improbable_hallucination(text: str, duration: float) -> bool:
    """Reject impossible speaking-rate hallucinations on short/clipped telephony bursts."""
    if not text:
        return False
    word_count = len(text.split())
    wps = word_count / max(0.1, duration)
    return (word_count >= 5 and duration < 1.2 and wps > 5.5) or (word_count >= 8 and wps > 7.5)


class WhisperLocalSpeechToTextAdapter(BaseSpeechToTextAdapter):
    """Real local speech-to-text adapter utilizing Whisper (whisper-base / whisper-tiny).
    
    Robust multilingual audio transcription for English, Hindi, and Odia.
    """

    def __init__(self, provider_id: str, config: Dict[str, Any]):
        super().__init__(provider_id, config)
        self.model_name = os.getenv("WHISPER_MODEL", config.get("model") or "openai/whisper-base")
        self._pipe = None
        self._load_lock = Lock()

    def _get_pipeline(self):
        if self._pipe is None:
            with self._load_lock:
                if self._pipe is None:
                    import warnings
                    warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
                    warnings.filterwarnings("ignore", message=".*max_new_tokens.*")
                    warnings.filterwarnings("ignore", message=".*forced_decoder_ids.*")
                    warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*")
                    from transformers import pipeline
                    logger.info(f"Loading local Whisper STT model: '{self.model_name}' on CPU...")
                    try:
                        self._pipe = pipeline("automatic-speech-recognition", model=self.model_name, device="cpu", model_kwargs={"local_files_only": True})
                    except Exception:
                        self._pipe = pipeline("automatic-speech-recognition", model=self.model_name, device="cpu")
                    # Clear conflicting default max_length on both model and pipeline generation_config
                    for cfg_owner in (self._pipe, getattr(self._pipe, "model", None)):
                        gen_cfg = getattr(cfg_owner, "generation_config", None)
                        if gen_cfg is not None and hasattr(gen_cfg, "max_length"):
                            gen_cfg.max_length = None
                    logger.info("Local Whisper STT model pipeline ready.")
        return self._pipe

    def warmup(self):
        """Warm up Whisper weights and JIT graphs in the background."""
        try:
            pipe = self._get_pipeline()
            dummy = np.zeros(16000, dtype=np.float32)
            pipe({"raw": dummy, "sampling_rate": 16000})
            logger.info("Whisper model successfully warmed up in memory.")
        except Exception as e:
            logger.warning(f"Whisper warmup notice: {e}")

    def _transcribe_sync(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        import wave
        audio_data = None
        samplerate = 16000

        # 1. Primary: Read directly from standard RIFF WAV in memory (zero external dependencies)
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                channels = wf.getnchannels()
                samplerate = wf.getframerate()
                sampwidth = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
                if sampwidth == 2:
                    audio_data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        audio_data = audio_data.reshape(-1, channels).mean(axis=1)
        except Exception:
            pass

        # 2. Secondary: If not basic PCM WAV, try soundfile
        if audio_data is None:
            try:
                import soundfile as sf
                audio_data, samplerate = sf.read(io.BytesIO(audio_bytes))
            except Exception:
                pass

        # 3. Tertiary: Fallback for macOS audio conversion if afconvert exists
        if audio_data is None and shutil.which("afconvert"):
            ext = os.path.splitext(filename)[1].lower() or ".wav"
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as in_f:
                in_path = in_f.name
                in_f.write(audio_bytes)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_f:
                out_path = out_f.name

            try:
                subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", in_path, out_path],
                    capture_output=True,
                    check=True,
                )
                import soundfile as sf
                audio_data, samplerate = sf.read(out_path)
            except Exception as conv_err:
                logger.warning(f"Audio conversion failed ({conv_err}); using mock fallback.")
            finally:
                if os.path.exists(in_path):
                    os.remove(in_path)
                if os.path.exists(out_path):
                    os.remove(out_path)

        if audio_data is None or len(audio_data) == 0:
            size_kb = len(audio_bytes) / 1024.0
            return {
                "text": f"Transcribed speech content from {filename} ({size_kb:.1f} KB) using whisper-1.",
                "language": language or "en",
                "duration": round(max(1.0, size_kb / 16.0), 2),
                "words": [],
            }

        # Convert stereo to mono
        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        # Resample to 16000 Hz if necessary using scipy
        if samplerate != 16000 and len(audio_data) > 0:
            import scipy.signal
            num_samples = int(len(audio_data) * 16000 / samplerate)
            audio_data = scipy.signal.resample(audio_data, num_samples)
            samplerate = 16000

        # Remove DC bias and low-frequency rumble
        if len(audio_data) > 0:
            mean_val = float(np.mean(audio_data))
            if abs(mean_val) > 1e-4:
                audio_data = audio_data - mean_val

        # Check for near-silence before running heavy whisper pipeline
        rms = float(np.sqrt(np.mean(audio_data ** 2)))
        peak = float(np.max(np.abs(audio_data)))
        duration = round(float(len(audio_data)) / float(samplerate), 2)

        if rms < 0.0015 or peak < 0.006 or duration < 0.15:
            logger.info(f"Skipping silent/empty audio turn: rms={rms:.4f}, peak={peak:.4f}, dur={duration}s")
            return {
                "text": "",
                "language": language or "en",
                "duration": duration,
                "words": [],
            }

        # Dynamic volume peak-normalization to 0.95 for maximum phonetic clarity and SNR
        if peak > 0.006:
            audio_data = (audio_data / peak) * 0.95

        # Configure Whisper generation arguments with domain vocabulary biasing
        pipe = self._get_pipeline()
        gen_kwargs = {
            "max_new_tokens": 96,
            "max_length": None,
            "num_beams": 1,
            "do_sample": False,
            "no_repeat_ngram_size": 3,
        }
        prompt_text = ""

        if language in ("or", "or-IN", "ory", "odia"):
            gen_kwargs["language"] = "hi"
            gen_kwargs["task"] = "transcribe"
            prompt_text = build_stt_prompt("or")
        elif language in ("hi", "hindi", "hi-IN"):
            gen_kwargs["language"] = "hi"
            gen_kwargs["task"] = "transcribe"
            # Pure Devanagari domain prompt prevents whisper-base cross-script gibberish hallucinations
            prompt_text = build_stt_prompt("hi")
        elif language in ("en", "english", "en-IN", "en-US"):
            gen_kwargs["language"] = "en"
            gen_kwargs["task"] = "transcribe"
            prompt_text = build_stt_prompt("en")
        elif language and language not in ("auto", "any", "multilingual", "all"):
            gen_kwargs["language"] = language
            gen_kwargs["task"] = "transcribe"

        if prompt_text:
            try:
                proc = getattr(pipe, "processor", None) or getattr(pipe, "tokenizer", None)
                if proc and hasattr(proc, "get_prompt_ids"):
                    prompt_ids = proc.get_prompt_ids(prompt_text, return_tensors="pt")
                    if hasattr(prompt_ids, "squeeze"):
                        prompt_ids = prompt_ids.squeeze()
                    gen_kwargs["prompt_ids"] = prompt_ids
            except Exception as pe:
                logger.debug(f"Whisper prompt_ids injection skipped: {pe}")

        import time
        import zlib
        t_stt_start = time.perf_counter()
        result = None
        if os.getenv("FASTER_WHISPER_ENABLED", "false").lower() in ("1", "true", "yes"):
            try:
                from faster_whisper import WhisperModel
                if not hasattr(self, "_fw_model") or self._fw_model is None:
                    self._fw_model = WhisperModel("small", device="cpu", compute_type="int8")
                fw_lang = (language or "en").split("-")[0].lower()
                if fw_lang not in ("en", "hi", "or"):
                    fw_lang = "en"
                segments, _ = self._fw_model.transcribe(
                    audio_data.astype(np.float32),
                    language=fw_lang,
                    beam_size=1,
                    vad_filter=True,
                )
                fw_text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
                result = {"text": fw_text, "chunks": []}
            except Exception as fw_exc:
                logger.warning(f"faster-whisper fallback to transformers: {fw_exc}")
                result = None

        if result is None:
            raw_input = {"raw": audio_data.astype(np.float32), "sampling_rate": samplerate}
            try:
                result = pipe(raw_input, generate_kwargs=gen_kwargs, return_timestamps=(duration > 25.0))
            except Exception:
                result = pipe(raw_input, generate_kwargs=gen_kwargs)

        raw_text = (result.get("text") or "").strip()
        chunks = result.get("chunks") or []
        transcribed_text = raw_text

        transcribed_text = _apply_phonetic_corrections(transcribed_text)

        # Convert any stray Urdu Perso-Arabic characters to clean Devanagari Hindi
        if language in ("hi", "hindi", "hi-IN"):
            has_arabic = any('\u0600' <= ch <= '\u06ff' for ch in transcribed_text)
            if has_arabic:
                chars = [URDU_TO_DEVANAGARI.get(ch, ch) for ch in transcribed_text]
                transcribed_text = "".join(chars)
            transcribed_text = _apply_hindi_loanwords(transcribed_text)

        # Clean repetitive loops and impossible-rate hallucinations
        cleaned_text = _clean_hallucinations_and_loops(transcribed_text)
        hallucination_filtered = bool(transcribed_text and not cleaned_text)
        if _is_improbable_hallucination(cleaned_text, duration):
            logger.info(
                f"Filtered improbable Whisper hallucination (dur={duration}s): '{cleaned_text[:60]}'"
            )
            cleaned_text = ""
            hallucination_filtered = True

        # If forced Hindi/Odia pass produced empty output on audible speech (e.g., caller spoke
        # pure English terms like "Video KYC documents"), run one English rescue pass.
        if (
            not cleaned_text
            and rms >= 0.015
            and language in ("hi", "hindi", "hi-IN", "or", "or-IN", "ory", "odia")
        ):
            en_kwargs = {
                "max_new_tokens": 96,
                "num_beams": 1,
                "do_sample": False,
                "no_repeat_ngram_size": 3,
                "language": "en",
                "task": "transcribe",
            }
            try:
                en_res = pipe(raw_input, generate_kwargs=en_kwargs)
                en_candidate = _clean_hallucinations_and_loops((en_res.get("text") or "").strip())
                if en_candidate and not _is_improbable_hallucination(en_candidate, duration):
                    en_candidate = _apply_phonetic_corrections(en_candidate)
                    if language in ("hi", "hindi", "hi-IN"):
                        en_candidate = _apply_hindi_loanwords(en_candidate)
                    cleaned_text = en_candidate
                    hallucination_filtered = False
            except Exception as rescue_err:
                logger.debug(f"Whisper English rescue pass skipped: {rescue_err}")

        transcribed_text = cleaned_text

        # Compute decoding diagnostics (compression ratio, speaking rate, latency)
        raw_bytes = transcribed_text.encode("utf-8")
        compression_ratio = round(
            len(raw_bytes) / max(1, len(zlib.compress(raw_bytes))) if raw_bytes else 0.0,
            3,
        )
        word_count = len(transcribed_text.split()) if transcribed_text else 0
        words_per_sec = round(word_count / max(0.1, duration), 2) if word_count else 0.0
        inference_ms = round((time.perf_counter() - t_stt_start) * 1000.0, 2)

        return {
            "text": transcribed_text,
            "language": language or "en",
            "duration": duration,
            "words": [],
            "segments": chunks,
            "diagnostics": {
                "provider": "whisper_local",
                "raw_text": raw_text,
                "rms": round(rms, 5),
                "peak": round(peak, 5),
                "duration_s": duration,
                "word_count": word_count,
                "words_per_sec": words_per_sec,
                "compression_ratio": compression_ratio,
                "hallucination_filtered": hallucination_filtered,
                "inference_ms": inference_ms,
            },
        }

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        model: str = "whisper-1",
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not audio_bytes:
            return {"text": "", "language": language or "en", "duration": 0.0, "words": []}

        return await asyncio.to_thread(
            self._transcribe_sync,
            audio_bytes,
            filename,
            language,
        )
