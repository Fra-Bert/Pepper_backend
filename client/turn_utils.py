# -*- coding: utf-8 -*-
"""
turn_utils.py -- helpers for the robot-side clients (Python 2.7 and 3 compatible).

Why this module exists
----------------------
The clients decided "is the person still speaking?" with

    with wave.open(filepath, 'rb') as wf: ...      # inside a bare try/except

Under Python 2.7 (required by NAOqi) wave objects are not context managers, so this
line raises AttributeError, the bare except swallows it and the function always
returns False. The client therefore never detected speech: every turn ended a fixed
SILENCE_THRESHOLD seconds after recording started, whatever the person was saying.
In addition, the check scanned the whole growing file, so (once fixed) any earlier
speech would have kept the turn open until MAX_DURATION.

This module replaces it with
  * tail_has_speech(): looks only at the most recent audio (default 300 ms), reading
    raw PCM after the 44-byte header so it also works on a file still being written;
  * Endpointer: a small state machine with an explicit no-speech timeout before the
    person starts, a silence threshold that starts counting only after speech onset,
    and the maximum duration.
Also: token-based yes/no classification, session ids, image age, per-turn CSV log.
"""
from __future__ import print_function, division

import csv
import os
import re
import time
import uuid

WAV_HEADER_BYTES = 44
SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2


# ---------------------------------------------------------------------------
# Speech detection on the tail of the recording
# ---------------------------------------------------------------------------

def read_tail_pcm(path, tail_ms):
    """Return the last `tail_ms` of 16-bit mono 16 kHz PCM from a (possibly growing) WAV file."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return b""
    n_bytes = int(SAMPLE_RATE * tail_ms / 1000.0) * BYTES_PER_SAMPLE
    start = max(WAV_HEADER_BYTES, size - n_bytes)
    if size <= WAV_HEADER_BYTES:
        return b""
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read()
    if len(data) % 2:
        data = data[:-1]
    return data


def tail_has_speech(path, vad, tail_ms=300, frame_ms=30, min_voiced_frames=2):
    """True if at least `min_voiced_frames` frames in the tail window are voiced."""
    pcm = read_tail_pcm(path, tail_ms)
    frame_bytes = int(SAMPLE_RATE * frame_ms / 1000.0) * BYTES_PER_SAMPLE
    voiced = 0
    for i in range(0, len(pcm) - frame_bytes + 1, frame_bytes):
        try:
            if vad.is_speech(pcm[i:i + frame_bytes], SAMPLE_RATE):
                voiced += 1
                if voiced >= min_voiced_frames:
                    return True
        except Exception:
            continue
    return False


class Endpointer(object):
    """
    Decides when a turn is over.

      no_speech_timeout  seconds to wait for the person to START speaking
      silence_threshold  seconds of silence AFTER speech onset that close the turn
      max_duration       hard cap on the capture

    update(speaking, now) -> None while the turn is open, or one of
    'silence_after_speech', 'no_speech_timeout', 'max_duration'.
    """

    def __init__(self, silence_threshold=2.5, max_duration=20.0, no_speech_timeout=8.0, start=None):
        self.silence_threshold = float(silence_threshold)
        self.max_duration = float(max_duration)
        self.no_speech_timeout = float(no_speech_timeout)
        self.start = time.time() if start is None else start
        self.speech_onset = None
        self.last_speech = None

    def update(self, speaking, now=None):
        now = time.time() if now is None else now
        if speaking:
            if self.speech_onset is None:
                self.speech_onset = now
            self.last_speech = now
        elapsed = now - self.start
        if elapsed >= self.max_duration:
            return "max_duration"
        if self.speech_onset is None:
            if elapsed >= self.no_speech_timeout:
                return "no_speech_timeout"
            return None
        if now - self.last_speech >= self.silence_threshold:
            return "silence_after_speech"
        return None


# ---------------------------------------------------------------------------
# Yes / no classification of a short reply
# ---------------------------------------------------------------------------

_NO_PHRASES = ["no", "nope", "nah", "not now", "no thanks", "no thank you", "later", "stop",
               "non ora", "no grazie", "non adesso", "dopo", "basta", "non voglio"]
_YES_PHRASES = ["yes", "yeah", "yep", "yup", "sure", "ok", "okay", "of course", "please",
                "please do", "let's go", "si", u"sì", "va bene", "certo", "ok va bene", "dai"]


def _tokens(text):
    t = re.sub(r"[^\w\s']", " ", (text or "").lower(), flags=re.UNICODE)
    return t.split()


def _contains_phrase(tokens, phrase):
    p = phrase.lower().split()
    n = len(p)
    return any(tokens[i:i + n] == p for i in range(len(tokens) - n + 1))


def classify_yes_no(text):
    """
    Returns 'yes', 'no' or None. Whole-word matching; refusals take priority, so
    'no, please' -> 'no' and 'non lo so' -> None (the old substring test matched
    'si' inside 'così' and 'no' inside 'know').
    """
    toks = _tokens(text)
    if not toks:
        return None
    if any(_contains_phrase(toks, p) for p in _NO_PHRASES):
        return "no"
    if any(_contains_phrase(toks, p) for p in _YES_PHRASES):
        return "yes"
    return None


# ---------------------------------------------------------------------------
# Session and image bookkeeping
# ---------------------------------------------------------------------------

def new_session_id(prefix):
    return "{}-{}".format(prefix, uuid.uuid4().hex[:12])


class ImageFreshness(object):
    """Tracks the turn at which the current face crop was captured."""

    def __init__(self, max_age_turns=6):
        self.capture_turn = None
        self.max_age_turns = max_age_turns

    def captured(self, turn):
        self.capture_turn = turn

    def age(self, turn):
        if self.capture_turn is None:
            return None
        return max(0, turn - self.capture_turn)

    def usable(self, turn):
        a = self.age(turn)
        return a is not None and a <= self.max_age_turns


# ---------------------------------------------------------------------------
# Per-turn log (one CSV row per turn) for the bench protocol
# ---------------------------------------------------------------------------

TURN_LOG_FIELDS = [
    "session_id", "turn_id", "mode", "config", "silence_threshold_s", "no_speech_timeout_s",
    "capture_start_unix", "capture_end_unix", "capture_s", "end_reason",
    "request_sent_unix", "response_received_unix", "roundtrip_s",
    "server_asr_s", "server_affect_s", "server_llm_s", "server_total_s",
    "tts_start_unix", "tts_end_unix", "image_age_turns",
    "transcript_chars", "emotion_combined", "requested_action", "action_stage",
    "advance_reason", "stale", "error",
]


class TurnLogger(object):
    def __init__(self, path):
        self.path = path
        new = not os.path.exists(path)
        self._f = open(path, "a")
        self._w = csv.DictWriter(self._f, fieldnames=TURN_LOG_FIELDS, extrasaction="ignore")
        if new:
            self._w.writeheader()
            self._f.flush()

    def write(self, row):
        clean = {}
        for k, v in row.items():
            if isinstance(v, float):
                v = round(v, 3)
            try:
                clean[k] = v if not hasattr(v, "encode") else v.encode("utf-8") if str is bytes else v
            except Exception:
                clean[k] = v
        self._w.writerow(clean)
        self._f.flush()

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass


def merge_server_timing(row, data):
    """Copy server stage timings from a backend response into a log row."""
    timing = (data or {}).get("timing") or {}
    row["server_asr_s"] = timing.get("asr_s")
    row["server_affect_s"] = timing.get("affect_s")
    row["server_llm_s"] = timing.get("llm_s")
    row["server_total_s"] = timing.get("server_total_s")
    return row
