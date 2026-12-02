# -*- coding: utf-8 -*-
"""
informal_pipeline.py -- one implementation of the informal turn, used by both
api/views.py::robot_endpoint and api/informal_llms/views_informal.py::informal_robot_endpoint
(the two endpoints were near-duplicates and had drifted apart).

Request fields (multipart):
  file            audio (required)
  image           face crop (optional)
  image_age_turns int, 0 = captured this turn (optional; default 0 when an image is sent)
  session_id      unique per client run (the old client sent none -> shared "default")
  turn_id         monotonic int from the client (optional)
  lang            'en' | 'it'
  reset           'true' to clear the session

Response additions (backward compatible; old keys unchanged):
  turn_id, emotion_trace, vision_age_turns, vision_weight, timing, stale
"""
from __future__ import unicode_literals

import os
import shutil
import tempfile

from rest_framework.response import Response
from langdetect import detect

from .whisper_guard import transcribe_with_filters, VAD_MIN_VOICED_MS
from .emotion_audio import predict_emotion
from .emotion_face import detect_face_emotion
from .emotion_text import detect_text_emotion
from .action_detector import parse_action_tag, detect_requested_action, deduce_stage
from .interaction_core import (
    fuse_emotions, vision_weight_for_age, build_messages, append_exchange,
    parse_turn_id, is_stale_turn, StageTimer,
)

LLM_MODEL = "llama-3.3-70b-versatile"
SESSION_TTL = 3600


def _save_upload(fobj, suffix):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(fobj, tmp)
        return tmp.name


def _rm(path):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def _load_template(lang):
    path = os.path.join("prompts", ("it" if lang == "it" else "en") + ".txt")
    try:
        with open(path, "r") as f:
            return f.read()
    except Exception as e:
        print("Prompt file load failed:", e)
        return "You are a helpful robot. The person seems: {emotion}."


def run_informal_turn(request, client, cache, use_keyword_fallback=True):
    timer = StageTimer()
    session_id = request.data.get("session_id", "default")
    lang = (request.data.get("lang", "en") or "en").lower()
    reset_flag = str(request.data.get("reset", "false")).lower() in ("1", "true", "yes")
    turn_id = parse_turn_id(request.data.get("turn_id"))

    k_hist, k_tpl, k_lang, k_turn = (session_id + "_history", session_id + "_template",
                                     session_id + "_lang", session_id + "_last_turn")

    # Reject a request older than the last processed turn (e.g. retried after a newer turn).
    if is_stale_turn(turn_id, cache.get(k_turn)):
        return Response({"stale": True, "turn_id": turn_id, "response": "", "transcribed_text": ""})

    if 'file' not in request.FILES:
        return Response({"error": "No audio file provided."}, status=400)

    audio_path = image_path = None
    try:
        audio_path = _save_upload(request.FILES['file'], '.wav')
    except Exception as e:
        return Response({"error": "Audio save failed: " + str(e)}, status=500)

    # ---- Vision (optional), discounted by image age ----
    emotion_vision, vision_conf, vision_status = "neutral", 0.0, "not provided"
    vision_age = None
    image = request.FILES.get("image")
    if image:
        try:
            vision_age = int(request.data.get("image_age_turns", 0) or 0)
        except (TypeError, ValueError):
            vision_age = 0
        try:
            ext = os.path.splitext(getattr(image, 'name', '') or '')[1].lower() or '.webp'
            image_path = _save_upload(image, ext)
            emotion_vision, vision_conf, vision_status = detect_face_emotion(image_path)
        except Exception as e:
            print("Vision error:", e)
            emotion_vision, vision_conf, vision_status = "neutral", 0.0, "vision error: %s" % e
    vision_w = vision_weight_for_age(vision_age) if image else 0.0
    timer.mark("vision_s")

    # ---- ASR ----
    try:
        transcribed_text, whisper_meta = transcribe_with_filters(
            audio_path, lang, use_vad=True, vad_min_voiced_ms=VAD_MIN_VOICED_MS)
    except Exception as e:
        _rm(audio_path); _rm(image_path)
        return Response({"error": "Transcription failed: " + str(e)}, status=500)
    timer.mark("asr_s")
    asr_model = whisper_meta.get("model", "whisper-large-v3-turbo") if isinstance(whisper_meta, dict) else "whisper"

    if not transcribed_text:
        _rm(audio_path); _rm(image_path)
        return Response({
            "transcribed_text": "", "asr_model": asr_model, "whisper_meta": whisper_meta,
            "emotion_audio": {"label": "neutral", "confidence": 0.0},
            "emotion_vision": {"label": emotion_vision, "confidence": round(vision_conf, 3)},
            "vision_status": vision_status,
            "emotion_text": {"label": "neutral", "confidence": 0.0},
            "emotion_combined": "neutral", "response": "",
            "requested_action": None, "action_stage": None,
            "turn_id": turn_id, "timing": timer.as_dict(),
        })

    # ---- Affect: audio + text ----
    try:
        emotion_audio, audio_conf = predict_emotion(audio_path)
    except Exception as e:
        print("Audio emotion error:", e)
        emotion_audio, audio_conf = "neutral", 0.0
    try:
        cleaned = transcribed_text.strip().replace('\n', ' ').replace('\r', '')
        emotion_text, text_conf = detect_text_emotion(cleaned, lang)
    except Exception as e:
        print("Text emotion error:", e)
        emotion_text, text_conf = "neutral", 0.0
    _rm(audio_path); _rm(image_path)

    combined_emotion, emotion_trace = fuse_emotions({
        "vision": (emotion_vision, vision_conf * vision_w),
        "audio": (emotion_audio, audio_conf),
        "text": (emotion_text, text_conf),
    })
    timer.mark("affect_s")

    # ---- Session: language/reset; template kept separately from history ----
    if reset_flag or cache.get(k_lang) != lang:
        cache.delete(k_hist); cache.delete(k_tpl)
        cache.set(k_lang, lang, timeout=SESSION_TTL)
    template = cache.get(k_tpl)
    if not template:
        template = _load_template(lang)
        cache.set(k_tpl, template, timeout=SESSION_TTL)
    history = cache.get(k_hist) or []

    # The system message is rebuilt with the CURRENT fused label on every turn.
    messages = build_messages(template, history, transcribed_text, emotion=combined_emotion)

    try:
        completion = client.chat.completions.create(
            model=LLM_MODEL, messages=messages, temperature=0.7, top_p=0.9, max_tokens=150)
        c0 = completion.choices[0].message
        response_text = (getattr(c0, "content", None) or
                         (c0.get("content") if isinstance(c0, dict) else "") or "").strip()
    except Exception as e:
        return Response({"error": "LLM error: " + str(e)}, status=500)
    timer.mark("llm_s")

    # ---- Action tag (offer/perform) with optional keyword fallback ----
    response_text, action_name, action_stage = parse_action_tag(response_text)
    if not action_name and use_keyword_fallback:
        action_name = detect_requested_action(transcribed_text) or detect_requested_action(response_text)
    if action_name and not action_stage:
        action_stage = deduce_stage(action_name, transcribed_text, response_text, combined_emotion)
    if not action_name:
        action_name, action_stage = None, None

    try:
        if lang == "it" and response_text and detect(response_text) != "it":
            response_text = "Mi dispiace, sto imparando. Parliamo in italiano."
    except Exception:
        pass

    cache.set(k_hist, append_exchange(history, transcribed_text, response_text), timeout=SESSION_TTL)
    if turn_id is not None:
        cache.set(k_turn, turn_id, timeout=SESSION_TTL)

    return Response({
        "transcribed_text": transcribed_text,
        "asr_model": asr_model,
        "whisper_meta": whisper_meta,
        "emotion_audio": {"label": emotion_audio, "confidence": round(audio_conf, 3)},
        "emotion_vision": {"label": emotion_vision, "confidence": round(vision_conf, 3)},
        "vision_status": vision_status,
        "vision_age_turns": vision_age,
        "vision_weight": round(vision_w, 3),
        "emotion_text": {"label": emotion_text, "confidence": round(text_conf, 3)},
        "emotion_combined": combined_emotion,
        "emotion_trace": emotion_trace,
        "response": response_text,
        "requested_action": action_name,
        "action_stage": action_stage,
        "turn_id": turn_id,
        "timing": timer.as_dict(),
    })
