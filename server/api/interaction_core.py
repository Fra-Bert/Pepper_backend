# -*- coding: utf-8 -*-
"""
interaction_core.py -- pure helpers shared by the informal and structured endpoints.

No Django, model or network imports, so every function here can be unit-tested
in isolation (see tests/test_interaction_core.py).

What this module fixes
----------------------
1. Label vocabularies. The three affect classifiers use different label sets:
     - SpeechBrain wav2vec2-IEMOCAP : 'neu', 'ang', 'hap', 'sad'
     - DistilRoBERTa (GoEmotions)   : 'anger', 'joy', 'sadness', 'fear', 'surprise', 'disgust', 'neutral'
     - FEEL-IT (Italian)            : 'anger', 'joy', 'sadness', 'fear'
     - DeepFace                     : 'angry', 'happy', 'sad', 'fear', 'surprise', 'disgust', 'neutral'
   The old fusion summed scores per raw string, so 'ang', 'anger' and 'angry' never
   added up: agreement between modalities was never rewarded and the fused label was,
   in practice, the single highest weighted modality (usually vision, weight 1.0).
   canonical_label() maps everything onto one vocabulary before fusion.

2. Stale images. Vision confidence is now discounted by the age of the image
   (in turns) and ignored beyond MAX_IMAGE_AGE_TURNS, instead of a re-sent old crop
   being analysed as if it were current.

3. Per-turn conditioning. build_messages() rebuilds the system message with the
   current fused label on every turn (the old code wrote it once, at session start).

4. Lesson progression. decide_step_advance() advances a structured lesson only on an
   explicit event (teacher/tablet flag or an [action:next_step] tag), never on a
   repeat or clarification request, and never wraps around past the last step.
"""
from __future__ import unicode_literals

import re
import time
from collections import defaultdict

# ---------------------------------------------------------------------------
# 1. Canonical affect labels and late fusion
# ---------------------------------------------------------------------------

CANONICAL_LABELS = ("neutral", "happy", "sad", "angry", "fear", "surprise", "disgust")

_LABEL_ALIASES = {
    # neutral
    "neu": "neutral", "neutral": "neutral", "calm": "neutral",
    # happy
    "hap": "happy", "happy": "happy", "happiness": "happy", "joy": "happy", "exc": "happy",
    # sad
    "sad": "sad", "sadness": "sad",
    # angry
    "ang": "angry", "angry": "angry", "anger": "angry",
    # fear
    "fea": "fear", "fear": "fear", "fearful": "fear",
    # surprise
    "sur": "surprise", "surprise": "surprise", "surprised": "surprise",
    # disgust
    "dis": "disgust", "disgust": "disgust", "disgusted": "disgust",
}

# Modality weights (unchanged from the original implementation; set by design, not estimated).
MODALITY_WEIGHTS = {"vision": 1.0, "audio": 0.8, "text": 0.6}
FUSION_THRESHOLD = 0.4

# Image freshness
VISION_DECAY_PER_TURN = 0.9
MAX_IMAGE_AGE_TURNS = 6


def canonical_label(label):
    """Map a classifier label onto CANONICAL_LABELS. Unknown or empty -> None."""
    if not label:
        return None
    key = str(label).strip().lower()
    return _LABEL_ALIASES.get(key)


def vision_weight_for_age(age_turns):
    """Multiplicative discount for an image captured `age_turns` turns ago (0 = this turn)."""
    try:
        age = int(age_turns)
    except (TypeError, ValueError):
        age = 0
    if age < 0:
        age = 0
    if age > MAX_IMAGE_AGE_TURNS:
        return 0.0
    return VISION_DECAY_PER_TURN ** age


def fuse_emotions(modalities, threshold=FUSION_THRESHOLD, weights=None):
    """
    Late fusion over canonical labels.

    modalities: dict like {"vision": (label, conf), "audio": (label, conf), "text": (label, conf)}.
                A missing modality may be omitted or given as (None, 0.0).
                For vision, the caller passes the confidence already multiplied by
                vision_weight_for_age().
    Returns: (fused_label, trace) where trace = {"scores": {...}, "inputs": {...}, "threshold": t}
             so that every decision can be logged and audited.
    """
    weights = weights or MODALITY_WEIGHTS
    scores = defaultdict(float)
    inputs = {}
    for name, pair in (modalities or {}).items():
        label, conf = (pair if pair else (None, 0.0))
        canon = canonical_label(label)
        try:
            conf = float(conf or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        w = weights.get(name, 0.0)
        inputs[name] = {"raw": label, "label": canon, "conf": round(conf, 3), "weight": w}
        if canon is None or conf <= 0.0 or w <= 0.0:
            continue
        scores[canon] += conf * w

    trace = {"scores": {k: round(v, 3) for k, v in scores.items()},
             "inputs": inputs, "threshold": threshold}
    if not scores:
        return "neutral", trace
    top_label, top_score = max(scores.items(), key=lambda kv: kv[1])
    return (top_label if top_score >= threshold else "neutral"), trace


# ---------------------------------------------------------------------------
# 2. Per-turn system message and bounded history
# ---------------------------------------------------------------------------

MAX_HISTORY_TURNS = 20   # user+assistant pairs kept after the system message


def render_system_prompt(template, **fields):
    """Fill {placeholders} that are present in the template; leave others untouched."""
    out = template or ""
    for key, value in fields.items():
        out = out.replace("{" + key + "}", "" if value is None else "%s" % value)
    return out


def build_messages(template, history, user_content, **fields):
    """
    Return the message list for this turn:
      [system(template rendered with the CURRENT fields)] + last history + new user turn.
    `history` holds only user/assistant messages (no system message).
    """
    system = {"role": "system", "content": render_system_prompt(template, **fields)}
    trimmed = list(history or [])[-2 * MAX_HISTORY_TURNS:]
    return [system] + trimmed + [{"role": "user", "content": user_content}]


def append_exchange(history, user_content, assistant_content):
    """Append one exchange and trim; returns the new history list."""
    h = list(history or [])
    h.append({"role": "user", "content": user_content})
    h.append({"role": "assistant", "content": assistant_content})
    return h[-2 * MAX_HISTORY_TURNS:]


# ---------------------------------------------------------------------------
# 3. Turn identity
# ---------------------------------------------------------------------------

def parse_turn_id(value):
    """Turn id sent by the client (monotonic int). Returns int or None."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_stale_turn(turn_id, last_turn_id):
    """A request is stale if its turn id is not newer than the last one processed."""
    if turn_id is None or last_turn_id is None:
        return False
    return turn_id <= last_turn_id


# ---------------------------------------------------------------------------
# 4. Structured lesson progression
# ---------------------------------------------------------------------------

_REPEAT_PATTERNS = [
    r"\brepeat\b", r"\bagain\b", r"\bwhat\?", r"\bi don'?t understand\b", r"\bi didn'?t understand\b",
    r"\bsay (it|that) again\b", r"\bwait\b", r"\bone moment\b", r"\bmore time\b",
    r"\bripeti\b", r"\bripetere\b", r"\bdi nuovo\b", r"\bnon ho capito\b", r"\bnon capisco\b",
    r"\baspetta\b", r"\bun momento\b", r"\bpi[uù] tempo\b", r"\bcome\?",
]
_REPEAT_RE = re.compile("|".join(_REPEAT_PATTERNS), re.IGNORECASE)

NEXT_STEP_ACTION = "next_step"


def is_repeat_or_clarification(text):
    return bool(text) and bool(_REPEAT_RE.search(text))


def decide_step_advance(step_index, n_steps, transcript, action_name, explicit_advance=False):
    """
    Decide the next step index for a structured lesson.

    Advances by one only if
      - the teacher/tablet sent an explicit advance event, or
      - the model emitted the [action:next_step] tag,
    and the learner did not ask for a repeat or clarification.
    The index never wraps: after the last step the lesson is complete.

    Returns (new_index, reason, lesson_complete)
    """
    n = max(int(n_steps or 0), 0)
    idx = max(int(step_index or 0), 0)
    if n == 0:
        return 0, "no_steps", False
    if is_repeat_or_clarification(transcript) and not explicit_advance:
        return idx, "repeat_or_clarification", False
    wants_advance = bool(explicit_advance) or (action_name == NEXT_STEP_ACTION)
    if not wants_advance:
        return idx, "stay", False
    if idx + 1 >= n:
        return n - 1, "lesson_complete", True
    return idx + 1, "explicit_event" if explicit_advance else "model_tag", False


def as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# 5. Timing telemetry
# ---------------------------------------------------------------------------

class StageTimer(object):
    """Collects server-side stage durations for the per-turn log."""

    def __init__(self):
        self.t0 = time.time()
        self._last = self.t0
        self.stages = {}

    def mark(self, name):
        now = time.time()
        self.stages[name] = round(now - self._last, 3)
        self._last = now

    def as_dict(self):
        d = dict(self.stages)
        d["server_total_s"] = round(time.time() - self.t0, 3)
        d["server_received_unix"] = round(self.t0, 3)
        return d
