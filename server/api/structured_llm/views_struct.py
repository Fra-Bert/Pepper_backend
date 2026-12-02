# views_struct.py
# ---------------------------------------------------------------------------
# Structured lesson endpoints.
#
# Changes in this version:
#   * One default session id everywhere (DEFAULT_SID). The main endpoint defaulted to
#     "structured" while every other endpoint and the tablet used "structured-session".
#   * The lesson step no longer advances after every successful generation. It advances
#     only on an explicit event: `advance=true` from the tablet/teacher, or the model's
#     [action:next_step] tag; a repeat/clarification request never advances; no wrap-around.
#   * The emotion label is written into the system message on every turn, not only at
#     session start; fusion uses the canonical label vocabulary.
#   * turn_id echo, timing telemetry, VAD minimum voiced time 250 ms.
# ---------------------------------------------------------------------------
from __future__ import unicode_literals

import os
import re
import shutil
import tempfile

from rest_framework.response import Response
from rest_framework.decorators import api_view
from langdetect import detect

from ..utils import client, cache
from ..whisper_guard import transcribe_with_filters, VAD_MIN_VOICED_MS
from ..emotion_audio import predict_emotion
from ..emotion_text import detect_text_emotion
from ..action_detector import deduce_stage
from ..interaction_core import (
    fuse_emotions, build_messages, append_exchange, decide_step_advance,
    parse_turn_id, is_stale_turn, as_bool, StageTimer, NEXT_STEP_ACTION,
)

DEFAULT_SID = "structured-session"
SESSION_TTL = 3600
LLM_MODEL = "llama-3.3-70b-versatile"

# ==== Dynamic courses from prompts/{lang}_course.txt ====

COURSE_IDS_ORDER = [
    "math", "emotions", "routines",
    "communication", "programming", "science", "social"
]

DEFAULT_COURSE_LABELS = {
    "en": [
        "🧮 Math", "😊 Emotions", "🕒 Daily Routines",
        "💬 Communication", "💻 Programming", "🔬 Science", "👥 Social Scenarios"
    ],
    "it": [
        "🧮 Matematica", "😊 Emozioni", "🕒 Routine quotidiane",
        "💬 Comunicazione", "💻 Programmazione", "🔬 Scienza", "👥 Scenari sociali"
    ],
}


def _prompts_dir():
    # project root = three levels up from this file
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base_dir, "prompts")


def _sid_from(request, method="POST"):
    if method == "GET":
        return request.GET.get("sid", DEFAULT_SID) or DEFAULT_SID
    return request.data.get("session_id", DEFAULT_SID) or DEFAULT_SID


@api_view(["GET"])
def get_courses(request):
    """
    Reads prompts/{lang}_course.txt and returns 7 fixed courses with localized labels.
    File format: one label per line, same order as COURSE_IDS_ORDER ('1. Math' accepted).
    """
    lang = (request.GET.get("lang") or "en").lower()
    if lang not in ("en", "it"):
        lang = "en"

    labels = list(DEFAULT_COURSE_LABELS[lang])

    try:
        path = os.path.join(_prompts_dir(), "{}_course.txt".format(lang))
        if os.path.isfile(path):
            with open(path, "r") as f:
                raw_lines = [ln.rstrip("\n") for ln in f]
            raw_lines = [ln for ln in raw_lines if ln.strip()]
            norm_lines = []
            for ln in raw_lines[:len(COURSE_IDS_ORDER)]:
                cleaned = ln.strip()
                while cleaned and (cleaned[0].isdigit() or cleaned[0] in ".) "):
                    cleaned = cleaned[1:].lstrip()
                norm_lines.append(cleaned if cleaned else None)
            for i in range(min(len(norm_lines), len(labels))):
                if norm_lines[i]:
                    labels[i] = norm_lines[i]
    except Exception:
        pass

    payload = [{"id": cid, "label": labels[i]} for i, cid in enumerate(COURSE_IDS_ORDER)]
    return Response({"courses": payload})


def parse_action_tag(text):
    """
    Extracts action name and stage from [action:name:stage] or [action:name].
    Returns: (cleaned_text, action_name, action_stage)
    """
    match = re.search(r"\[action:(\w+)(?::(\w+))?\]", text or "")
    if match:
        action = match.group(1)
        stage = match.group(2) if match.group(2) else ""
        cleaned_text = re.sub(r"\[action:[^\]]+\]", "", text).strip()
        return cleaned_text, action, stage
    return text, "", ""


def detect_requested_action(text):
    text = (text or "").lower()
    topic_phrases = [
        "change the topic", "new topic", "pick another topic",
        "switch topic", "show me topics", "topic list",
        "start over", "i'm stuck", "restart topic", "try something else",
        "cambia argomento", "altro argomento", "nuovo argomento",
    ]
    course_phrases = [
        "change the course", "new course", "pick another course",
        "switch subject", "start a new course", "different course",
        "cambia corso", "altro corso", "nuovo corso",
    ]
    if any(phrase in text for phrase in topic_phrases):
        return "redirect_topic"
    elif any(phrase in text for phrase in course_phrases):
        return "redirect_course"
    return ""


def _clear_progress(session_id, keep_course=True):
    for suffix in ("_history", "_template", "_step_index", "_course_lines",
                   "_latest_reply", "_latest_redirect", "_last_turn", "_lang"):
        cache.delete(session_id + suffix)
    cache.delete(session_id)  # legacy key
    if not keep_course:
        cache.delete(session_id + "_active_course")
        cache.delete(session_id + "_course")
        cache.delete(session_id + "_selected_topic")


@api_view(["POST"])
def set_course(request):
    session_id = _sid_from(request)
    course = (request.data.get("course", "") or "").lower()
    if not course:
        return Response({"error": "Missing course"}, status=400)
    _clear_progress(session_id, keep_course=False)
    cache.set(session_id + "_active_course", course, timeout=SESSION_TTL)
    return Response({"status": "ok", "course": course, "session_id": session_id})


@api_view(["GET"])
def get_selected_course(request):
    sid = _sid_from(request, "GET")
    course = cache.get(sid + "_active_course", "")
    return Response({"course": course})


@api_view(["POST"])
def reset_course(request):
    """Clears selected course for session."""
    session_id = _sid_from(request)
    _clear_progress(session_id, keep_course=False)
    return Response({"status": "cleared"})


@api_view(["POST"])
def reset_topic(request):
    """Clears selected topic for session."""
    session_id = _sid_from(request)
    cache.delete(session_id + "_selected_topic")
    cache.delete(session_id + "_step_index")
    cache.delete(session_id + "_course_lines")
    cache.delete(session_id + "_history")
    cache.delete(session_id + "_template")
    return Response({"status": "topic cleared"})


@api_view(["GET"])
def latest_reply(request):
    session_id = _sid_from(request, "GET")
    reply = cache.get(session_id + "_latest_reply", "")
    redirect = cache.get(session_id + "_latest_redirect", "")
    return Response({"message": reply, "redirect": redirect})


@api_view(["POST"])
def store_reply(request):
    session_id = _sid_from(request)
    message = request.data.get("message")
    cache.set(session_id + "_latest_reply", message, timeout=300)
    return Response({"status": "stored"})


@api_view(["GET"])
def get_topics(request):
    course = request.GET.get("course", "math")
    lang = request.GET.get("lang", "en")
    if not course:
        return Response({"error": "No active course selected."}, status=400)
    topics = []
    try:
        prompt_file = os.path.join(_prompts_dir(), "{}_course_{}.txt".format(lang, course))
        with open(prompt_file, "r") as f:
            lines = f.readlines()
        for line in lines:
            match = re.match(r"^\d+\.\s+(.*)", line.strip())
            if match:
                topics.append(match.group(1))
    except Exception:
        topics = []
    return Response({"topics": topics})


@api_view(["POST"])
def set_topic(request):
    topic = request.data.get("topic", "")
    session_id = _sid_from(request)
    if topic:
        cache.set(session_id + "_selected_topic", topic, timeout=SESSION_TTL)
        for suffix in ("_course_lines", "_step_index", "_latest_reply", "_history", "_template"):
            cache.delete(session_id + suffix)
        cache.set(session_id + "_latest_redirect", "")
        return Response({"status": "ok"})
    return Response({"error": "No topic provided"}, status=400)


@api_view(["GET"])
def get_selected_topic(request):
    session_id = _sid_from(request, "GET")
    topic = cache.get(session_id + "_selected_topic", "")
    return Response({"topic": topic})


@api_view(["GET"])
def get_progress(request):
    """New: lets the tablet/teacher view show the current step."""
    sid = _sid_from(request, "GET")
    lines = cache.get(sid + "_course_lines", []) or []
    idx = cache.get(sid + "_step_index", 0) or 0
    return Response({"step_index": idx, "n_steps": len(lines),
                     "step_text": lines[idx] if lines and idx < len(lines) else ""})


SYSTEM_TEMPLATE = (
    "You are a structured learning robot helping a learner step-by-step.\n"
    "The current selected topic is: {topic}.\n"
    "The current lesson step is: {step}\n"
    "The learner's estimated state (uncertain, from voice and words) is: {emotion}.\n"
    "Guide the learner with short, calm, encouraging messages. Stay on the current step "
    "until the learner has answered it. If the learner asks you to repeat, to wait or to "
    "explain, do that and stay on the same step.\n\n"
    "ACTION TAG RULES (write the tag at the END of your reply, exactly as shown):\n"
    "- When the learner has answered or completed the current step: [action:next_step]\n"
    "- If the learner asks to change the topic: [action:redirect_topic]\n"
    "- If the learner asks to change the course: [action:redirect_course]\n"
    "Never invent other tags. No tag means the lesson stays on the current step.\n"
    "If the learner seems happy, keep a playful tone. If frustrated, be calm and supportive.\n"
)


def _load_topic_lines(lang, course, selected_topic):
    prompt_path = os.path.join(_prompts_dir(), "{}_course_{}.txt".format(lang, course))
    try:
        with open(prompt_path, "r") as f:
            all_lines = [line.strip() for line in f if line.strip()]
    except Exception:
        all_lines = ["Let's learn something new together."]

    if selected_topic:
        topic_lines, capture = [], False
        for line in all_lines:
            if re.match(r"^\d+\.", line):
                if selected_topic.lower() in line.lower():
                    capture = True
                    topic_lines.append(line)
                else:
                    capture = False
            elif capture:
                topic_lines.append(line)
    else:
        topic_lines = all_lines
    return topic_lines or ["Let's start learning."]


@api_view(['POST'])
def structured_robot_endpoint(request):
    timer = StageTimer()
    session_id = _sid_from(request)
    lang = (request.data.get("lang", "en") or "en").lower()
    reset_flag = as_bool(request.data.get("reset", False))
    explicit_advance = as_bool(request.data.get("advance", False))
    turn_id = parse_turn_id(request.data.get("turn_id"))

    if is_stale_turn(turn_id, cache.get(session_id + "_last_turn")):
        return Response({"stale": True, "turn_id": turn_id, "response": "", "transcribed_text": ""})

    if 'file' not in request.FILES:
        return Response({"error": "No audio file provided."}, status=400)

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            shutil.copyfileobj(request.FILES["file"], tmp)
            audio_path = tmp.name
    except Exception as e:
        return Response({"error": "Audio save failed: " + str(e)}, status=500)

    try:
        transcribed_text, whisper_meta = transcribe_with_filters(
            audio_path, lang, use_vad=True, vad_min_voiced_ms=VAD_MIN_VOICED_MS)
    except Exception as e:
        os.remove(audio_path)
        return Response({"error": "Transcription failed: " + str(e)}, status=500)
    timer.mark("asr_s")

    if not transcribed_text:
        os.remove(audio_path)
        return Response({"transcribed_text": "", "response": "", "emotion_combined": "neutral",
                         "whisper_meta": whisper_meta, "turn_id": turn_id, "timing": timer.as_dict()})

    try:
        emotion_audio, audio_conf = predict_emotion(audio_path)
    except Exception:
        emotion_audio, audio_conf = "neutral", 0.0
    os.remove(audio_path)
    try:
        emotion_text, text_conf = detect_text_emotion(transcribed_text.strip().replace('\n', ' '), lang)
    except Exception:
        emotion_text, text_conf = "neutral", 0.0
    combined_emotion, emotion_trace = fuse_emotions({
        "audio": (emotion_audio, audio_conf),
        "text": (emotion_text, text_conf),
    })
    timer.mark("affect_s")

    course = cache.get(session_id + "_active_course", "math")
    if reset_flag or cache.get(session_id + "_lang") != lang:
        for suffix in ("_history", "_course_lines", "_step_index", "_latest_reply"):
            cache.delete(session_id + suffix)
        cache.set(session_id + "_lang", lang, timeout=SESSION_TTL)

    selected_topic = cache.get(session_id + "_selected_topic", "")
    if not selected_topic:
        selected_topic = request.data.get("topic", "")
        if selected_topic:
            cache.set(session_id + "_selected_topic", selected_topic, timeout=SESSION_TTL)

    course_lines = cache.get(session_id + "_course_lines")
    if not course_lines:
        course_lines = _load_topic_lines(lang, course, selected_topic)
        cache.set(session_id + "_course_lines", course_lines, timeout=SESSION_TTL)
        cache.set(session_id + "_step_index", 0, timeout=SESSION_TTL)

    step_index = cache.get(session_id + "_step_index", 0) or 0
    step_index = min(step_index, len(course_lines) - 1)
    step_text = course_lines[step_index]
    history = cache.get(session_id + "_history") or []

    messages = build_messages(
        SYSTEM_TEMPLATE, history, "Learner said: {}".format(transcribed_text),
        topic=selected_topic or "(none)", step=step_text, emotion=combined_emotion)

    try:
        completion = client.chat.completions.create(
            model=LLM_MODEL, messages=messages, temperature=0.4, max_tokens=300)
        c0 = completion.choices[0].message
        response_text = getattr(c0, "content", "") or (c0.get("content", "") if isinstance(c0, dict) else "")
    except Exception as e:
        return Response({"error": "LLM error: " + str(e)}, status=500)
    timer.mark("llm_s")

    response_text, action_name, action_stage = parse_action_tag(response_text)
    if not action_name:
        action_name = detect_requested_action(transcribed_text) or detect_requested_action(response_text)

    redirect_target = {"redirect_course": "course", "redirect_topic": "topic"}.get(action_name, "")
    if action_name and action_name != NEXT_STEP_ACTION and not action_stage:
        action_stage = deduce_stage(action_name, transcribed_text, response_text, combined_emotion)

    try:
        if lang == "it" and response_text and detect(response_text) != "it":
            response_text = "Mi dispiace, parliamo in italiano."
    except Exception:
        pass

    new_index, advance_reason, lesson_complete = decide_step_advance(
        step_index, len(course_lines), transcribed_text, action_name, explicit_advance)

    cache.set(session_id + "_history", append_exchange(history, transcribed_text, response_text),
              timeout=SESSION_TTL)
    cache.set(session_id + "_step_index", new_index, timeout=SESSION_TTL)
    cache.set(session_id + "_latest_reply", response_text, timeout=300)
    if turn_id is not None:
        cache.set(session_id + "_last_turn", turn_id, timeout=SESSION_TTL)

    return Response({
        "transcribed_text": transcribed_text,
        "response": response_text,
        "emotion_combined": combined_emotion,
        "emotion_trace": emotion_trace,
        "asr_model": whisper_meta.get("model", "whisper-large-v3-turbo"),
        "whisper_meta": whisper_meta,
        "requested_action": action_name,
        "action_stage": action_stage,
        "redirect": redirect_target,
        "step_index": step_index,
        "next_step_index": new_index,
        "advance_reason": advance_reason,
        "lesson_complete": lesson_complete,
        "turn_id": turn_id,
        "timing": timer.as_dict(),
    })
