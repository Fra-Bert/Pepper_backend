# whisper_guard.py
# ---------------------------------------------------------------------------
# VAD pre-check + Whisper transcription + non-speech filtering.
#
# Changes in this version:
#   * VAD_MIN_VOICED_MS = 250 is the single default for every endpoint. The endpoints
#     used 1000 ms, which rejected minimal replies ("yes", "no", "sì", "stop")
#     before Whisper was even called, so the allow-list below was never reached
#     for them and voice confirmation of offers could not work.
#   * Allow-list matching ignores case and punctuation: Whisper returns "Yes." or
#     "Sì!", which never matched the old exact-string test.
#   * Allow-list extended with refusal and pacing words (stop, wait, basta, aspetta...).
# ---------------------------------------------------------------------------
from __future__ import unicode_literals

import os
import re
import tempfile
import subprocess
import contextlib
import wave

from api.utils import client

try:
    import webrtcvad
    VAD_AVAILABLE = True
except Exception:
    VAD_AVAILABLE = False

# ---- Defaults ----
VAD_MIN_VOICED_MS = 250          # was 1000 in the endpoints
VAD_AGGRESSIVENESS = 3
VAD_FRAME_MS = 30

ALLOWED_SHORT_WORDS = {
    # English
    "yes", "no", "ok", "okay", "yep", "yup", "yeah", "nope", "thanks", "thank you",
    "alright", "sure", "stop", "wait", "again", "repeat", "please", "no thanks",
    "not now", "later", "done", "finished", "i don't know", "help",
    # Italian
    "si", "sì", "no", "grazie", "ciao", "bene", "va bene", "ok", "basta", "aspetta",
    "ancora", "ripeti", "dopo", "fatto", "finito", "non lo so", "aiuto", "no grazie",
    "non ora", "certo",
}
NSP_THRESH = 0.60
LOGPROB_MIN = -0.70
MIN_ALNUM_RATIO = 0.60

SUPPORTED_LANG_HINTS = {"en", "it"}

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)


def normalize_short_reply(text):
    """Lower-case, strip punctuation and collapse spaces: 'Sì!' -> 'sì', 'Yes.' -> 'yes'."""
    t = _PUNCT_RE.sub(" ", (text or "").lower())
    return " ".join(t.split())


def is_allowed_short_reply(text, allowed=None):
    allowed = ALLOWED_SHORT_WORDS if allowed is None else allowed
    return normalize_short_reply(text) in allowed


# ---------------------------
# Audio utilities for VAD
# ---------------------------

def _wav_is_pcm16_mono_16k(path):
    try:
        with contextlib.closing(wave.open(path, 'rb')) as wf:
            return (wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000)
    except Exception:
        return False


def _convert_to_pcm16_mono_16k(src_path):
    dst_fd, dst_path = tempfile.mkstemp(suffix=".wav")
    os.close(dst_fd)
    cmd = ["ffmpeg", "-y", "-i", src_path, "-ac", "1", "-ar", "16000",
           "-sample_fmt", "s16", "-f", "wav", dst_path]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return dst_path, True
    except Exception as e:
        try:
            if os.path.exists(dst_path):
                os.remove(dst_path)
        except Exception:
            pass
        raise RuntimeError("ffmpeg conversion failed: %s" % str(e))


def _ensure_pcm16_mono_16k(path):
    if _wav_is_pcm16_mono_16k(path):
        return path, False
    return _convert_to_pcm16_mono_16k(path)


def voiced_ms(pcm, aggressiveness=VAD_AGGRESSIVENESS, frame_ms=VAD_FRAME_MS, sample_rate=16000):
    """Total milliseconds of voiced frames in 16-bit mono PCM bytes."""
    if frame_ms not in (10, 20, 30):
        frame_ms = 30
    vad = webrtcvad.Vad(int(aggressiveness))
    bytes_per_frame = int(sample_rate * (frame_ms / 1000.0)) * 2
    total = 0
    for i in range(0, len(pcm), bytes_per_frame):
        frame = pcm[i:i + bytes_per_frame]
        if len(frame) != bytes_per_frame:
            continue
        if vad.is_speech(frame, sample_rate):
            total += frame_ms
    return total


def has_speech(audio_path, aggressiveness=VAD_AGGRESSIVENESS,
               min_voiced_ms=VAD_MIN_VOICED_MS, frame_ms=VAD_FRAME_MS):
    """True if at least `min_voiced_ms` of speech is detected. Fails open (True) on errors."""
    if not VAD_AVAILABLE:
        return True
    try:
        wav_path, tmp_created = _ensure_pcm16_mono_16k(audio_path)
    except Exception:
        return True
    try:
        with contextlib.closing(wave.open(wav_path, 'rb')) as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                return True
            pcm = wf.readframes(wf.getnframes())
    finally:
        if tmp_created:
            try:
                os.remove(wav_path)
            except Exception:
                pass
    return voiced_ms(pcm, aggressiveness, frame_ms) >= min_voiced_ms


# --------------------------------------
# Whisper response parsing and filtering
# --------------------------------------

def _extract_segments_and_text(tr):
    text = ""
    try:
        text = (getattr(tr, "text", "") or "").strip()
    except Exception:
        try:
            text = (tr.get("text", "") or "").strip() if isinstance(tr, dict) else ""
        except Exception:
            text = ""
    segments = []
    try:
        segments = getattr(tr, "segments", None) or []
    except Exception:
        try:
            segments = tr.get("segments", []) if isinstance(tr, dict) else []
        except Exception:
            segments = []
    if not segments and isinstance(tr, dict):
        segments = tr.get("segments", []) or []
    return text, segments


def _seg_get(s, key):
    if isinstance(s, dict):
        return s.get(key)
    return getattr(s, key, None)


def compute_meta(text, segments):
    text_lc = (text or "").lower()
    word_count = len(text_lc.split())
    avg_logprob = None
    no_speech_prob = None
    if segments:
        lp = [_seg_get(s, "avg_logprob") for s in segments if _seg_get(s, "avg_logprob") is not None]
        nsp = [_seg_get(s, "no_speech_prob") for s in segments if _seg_get(s, "no_speech_prob") is not None]
        if lp:
            avg_logprob = sum(lp) / float(len(lp))
        if nsp:
            no_speech_prob = sum(nsp) / float(len(nsp))
    alnum_chars = sum(1 for c in text_lc if c.isalnum())
    alnum_ratio = float(alnum_chars) / max(1, len(text_lc))
    return {
        "word_count": word_count,
        "avg_logprob": avg_logprob,
        "no_speech_prob": no_speech_prob,
        "alnum_ratio": round(alnum_ratio, 2),
    }


def filter_transcript(text, meta, nsp_thresh=NSP_THRESH, logprob_min=LOGPROB_MIN,
                      min_alnum_ratio=MIN_ALNUM_RATIO, allowed_short_words=None):
    """
    Pure decision step (unit-tested). Returns (kept_text_or_empty, meta).
    Minimal replies on the allow-list are always kept.
    """
    meta = dict(meta)
    if is_allowed_short_reply(text, allowed_short_words):
        meta["kept_reason"] = "allowed_short_word"
        return text, meta
    looks_empty = (meta["word_count"] == 0)
    too_short_generic = (meta["word_count"] < 2 and meta["alnum_ratio"] < min_alnum_ratio)
    low_confidence = (meta["avg_logprob"] is not None and meta["avg_logprob"] < logprob_min)
    probably_noise = (meta["no_speech_prob"] is not None and meta["no_speech_prob"] > nsp_thresh)
    if looks_empty or too_short_generic or low_confidence or probably_noise:
        meta["rejected"] = True
        meta["reject_flags"] = {
            "empty": looks_empty, "too_short": too_short_generic,
            "low_logprob": low_confidence, "no_speech_prob": probably_noise,
        }
        return "", meta
    meta["kept_reason"] = "normal"
    return text, meta


# --------------------------------------
# Main entry: VAD + Whisper + filtering
# --------------------------------------

def transcribe_with_filters(
    audio_path,
    lang_hint="en",
    model_name="whisper-large-v3-turbo",
    nsp_thresh=NSP_THRESH,
    logprob_min=LOGPROB_MIN,
    min_alnum_ratio=MIN_ALNUM_RATIO,
    allowed_short_words=None,
    use_vad=True,
    vad_aggressiveness=VAD_AGGRESSIVENESS,
    vad_min_voiced_ms=VAD_MIN_VOICED_MS,
    vad_frame_ms=VAD_FRAME_MS,
):
    """Returns (text_or_empty, meta_dict). meta['model'] records the ASR model."""
    if use_vad:
        try:
            if not has_speech(audio_path, aggressiveness=vad_aggressiveness,
                              min_voiced_ms=vad_min_voiced_ms, frame_ms=vad_frame_ms):
                return "", {"rejected": True, "reason": "VAD_no_speech",
                            "vad_min_voiced_ms": vad_min_voiced_ms, "model": model_name}
        except Exception:
            pass

    def _api_call(response_format):
        with open(audio_path, "rb") as f:
            return client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), f),
                model=model_name,
                response_format=response_format,
                language=(lang_hint.lower() if (lang_hint and lang_hint.lower() in SUPPORTED_LANG_HINTS) else None),
            )

    try:
        tr = _api_call("verbose_json")
    except Exception:
        tr = _api_call("json")

    text, segments = _extract_segments_and_text(tr)
    meta = compute_meta(text, segments)
    meta["model"] = model_name
    return filter_transcript(text, meta, nsp_thresh, logprob_min, min_alnum_ratio, allowed_short_words)
