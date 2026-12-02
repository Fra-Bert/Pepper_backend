# -*- coding: utf-8 -*-
# robot_informal_com.py -- informal dialogue client for Pepper (Python 2.7 / NAOqi).
#
# Changes in this version:
#   1. End-of-turn detection works: the old is_speaking() always returned False under
#      Python 2.7 (wave objects are not context managers), so every turn closed a fixed
#      SILENCE_THRESHOLD after recording started. Now: tail-window VAD + Endpointer with
#      a no-speech timeout before onset and the silence threshold counted after onset.
#   2. Unique session_id per run (the old client sent none, so all runs shared "default").
#   3. turn_id sent with each request; a reply whose turn_id does not match is discarded.
#   4. Face crops carry their age: image_age_turns is sent and the server discounts the
#      vision score; crops older than MAX_IMAGE_AGE_TURNS are not sent. (Before, an old crop
#      was re-sent and analysed as current for up to 6 turns.)
#   5. The turn counter advances on every turn (it was skipped during Simon turns).
#   6. Yes/no replies are classified by whole words with refusals first.
#   7. run_full_simon_session() referenced an undefined SIMON_DECK; random was not imported.
#   8. One CSV row per turn (turn_log_informal.csv) with capture, round-trip, server stage
#      and TTS timings, for the bench protocol.
from __future__ import print_function
import os
import sys
import time
import json
import random
import subprocess

import requests
import webrtcvad
import cv2

from robot_action_router import handle_stage_and_action
from turn_utils import (tail_has_speech, Endpointer, classify_yes_no, new_session_id,
                        ImageFreshness, TurnLogger, merge_server_timing)

# --- NAOqi / robot setup ---
sys.path.append(os.environ.get("NAOQI_SDK_PATH", "<PATH_TO_PYNAOQI_SITE_PACKAGES>"))
from naoqi import ALProxy
import qi

# --- Configuration ---
ROBOT_IP = os.environ.get("PEPPER_IP", "<ROBOT_IP>")
ROBOT_PORT = 9559

RECORD_PATH = "/tmp/mic.wav"
LOCAL_AUDIO = "speech.wav"

LOCAL_IMAGE = "image.jpg"
CROPPED_IMAGE = "cropped_face_from_captured_image.webp"  # send compressed WebP
PHOTO_NAME = "image.jpg"
ROBOT_PHOTO_DIR = "/home/nao/recordings/cameras/"

BACKEND_API_URL = os.environ.get("PEPPER_BACKEND", "http://127.0.0.1:8000/api/informal/robot/")
TABLET_BASE = os.environ.get("PEPPER_TABLET_BASE", "http://<BACKEND_HOST>:8000")

SSH_KEY_PATH = os.environ.get("NAO_SSH_KEY", "<PATH_TO_ROBOT_SSH_KEY>")

SESSION_ID = new_session_id("informal")
CONFIG_LABEL = os.environ.get("PEPPER_CONFIG", "default")   # e.g. 'whisper_standard'

# ----------------------- for the ttt
import tablet_ttt

tablet_ttt.ROBOT_IP = ROBOT_IP
tablet_ttt.ROBOT_PORT = ROBOT_PORT
tablet_ttt.TABLET_URL = TABLET_BASE + "/static/ttt.html?sid=" + SESSION_ID
tablet_ttt.TTT_API_BASE = TABLET_BASE + "/api/ttt"
tablet_ttt.SID = SESSION_ID

# --- Turn capture parameters (values unchanged; their meaning is now what the names say) ---
SILENCE_THRESHOLD = 2.5      # seconds of silence AFTER speech onset that close the turn
MAX_DURATION = 20            # hard cap on one capture (s)
NO_SPEECH_TIMEOUT = 8.0      # new: seconds to wait for the person to start speaking
CHUNK_MS = 30
FRAME_DURATION = CHUNK_MS / 1000.0
TAIL_MS = 300                # audio window inspected for ongoing speech

# Vision cadence
MAX_STALE_TURNS = 6            # try to refresh vision every N turns
VISION_RETRY_COOLDOWN_TURNS = 3
MAX_IMAGE_AGE_TURNS = 6        # crops older than this are not sent
RESULT_SPEAK_DELAY_S = 1.8
vad = webrtcvad.Vad(3)

# --- Emotion action cooldown (front-end guard) ---
ACTION_COOLDOWN_S = 8.0
_last_action = {"name": None, "ts": 0.0}
# --- First-turn handshake policy ---
HANDSHAKE_ON_FIRST_TURN = True
_handshake_done = False
tablet = ALProxy("ALTabletService", ROBOT_IP, ROBOT_PORT)

# TTS timing of the current turn (filled by speak_text, read by the turn logger)
_tts_marks = {"start": None, "end": None}

# --- Simon decks (fixed order), bilingual ---
SIMON_DECK_EN = [
    ("handsup", "Raise both hands."),
    ("wave", "Wave your hand."),
    ("head", "Touch your head."),
    ("clap", "Clap two times."),
    ("breath", "Take a deep breath."),
    ("foot", "Tap your foot.")
]
SIMON_DECK_IT = [
    ("handsup", u"Alza entrambe le mani."),
    ("wave", u"Fai ciao con la mano."),
    ("head", u"Tocca la tua testa."),
    ("clap", u"Batti le mani due volte."),
    ("breath", u"Fai un respiro profondo."),
    ("foot", u"Batti il piede.")
]


def _get_simon_deck(lang):
    return SIMON_DECK_IT if lang == "it" else SIMON_DECK_EN


# Simon state (per-turn)
SIMON_STARTED = False
SIMON_ROUND = 0
TIMER_FALLBACK_SEC = 8


def _can_do_action_now(name):
    now = time.time()
    if _last_action["name"] == name and (now - _last_action["ts"]) < ACTION_COOLDOWN_S:
        return False
    _last_action["name"] = name
    _last_action["ts"] = now
    return True


def canonicalize_simon_line(text):
    t = (text or "").lower()
    if "wave" in t: return ("wave", "Wave your hand.")
    if "clap" in t: return ("clap", "Clap two times.")
    if "breath" in t or "breathe" in t: return ("breath", "Take a deep breath.")
    if "head" in t: return ("head", "Touch your head.")
    if "foot" in t or "tap your foot" in t: return ("foot", "Tap your foot.")
    if "hands up" in t or "raise both hands" in t:
        return ("handsup", "Raise both hands.")
    return random.choice(SIMON_DECK_EN)


# --- Persistent NAOqi objects for vision ---
_qi_session = None
_memory = None
_face_detect = None
_face_watcher_started = False
import tablet_games as tg
tg.ROBOT_IP = ROBOT_IP
tg.ROBOT_PORT = ROBOT_PORT

_simon_open = False


def open_simon():
    global _simon_open
    if not _simon_open and tg.show_simon(reset=False, reload_=False, wait=1.6):
        _simon_open = True


def close_simon():
    global _simon_open
    if _simon_open:
        tg.hide()
        _simon_open = False


def _pick_simon_icon(text):
    t = (text or "").lower()
    if "wave" in t: return "wave"
    if "clap" in t: return "clap"
    if "breath" in t or "breathe" in t: return "breath"
    if "head" in t: return "head"
    if "foot" in t or "tap your foot" in t: return "foot"
    if "raise both hands" in t or "hands up" in t: return "handsup"
    return "star"


# --- Audio capture ---------------------------------------------------------

def scp_audio():
    cmd = (
        "scp -q -i {key} -o PubkeyAcceptedKeyTypes=+ssh-rsa -o HostkeyAlgorithms=+ssh-rsa "
        "nao@{ip}:{remote} {local}"
    ).format(key=SSH_KEY_PATH, ip=ROBOT_IP, remote=RECORD_PATH, local=LOCAL_AUDIO)
    os.system(cmd)


def is_speaking(filepath):
    """Speech in the most recent TAIL_MS of the recording (replaces the broken whole-file check)."""
    return tail_has_speech(filepath, vad, tail_ms=TAIL_MS, frame_ms=CHUNK_MS)


def record_turn(recorder, silence_threshold=SILENCE_THRESHOLD, max_duration=MAX_DURATION,
                no_speech_timeout=NO_SPEECH_TIMEOUT):
    """Record one turn. Returns (end_reason, capture_start_unix, capture_end_unix)."""
    try:
        recorder.stopMicrophonesRecording()
    except Exception:
        pass
    recorder.startMicrophonesRecording(RECORD_PATH, "wav", 16000, [1, 0, 0, 0])
    print("Recording started...")
    ep = Endpointer(silence_threshold, max_duration, no_speech_timeout)
    reason = None
    while reason is None:
        scp_audio()
        reason = ep.update(is_speaking(LOCAL_AUDIO))
        if reason is None:
            time.sleep(FRAME_DURATION)
    recorder.stopMicrophonesRecording()
    scp_audio()
    print("Turn closed:", reason)
    return reason, ep.start, time.time()


def listen_for_yes_no(timeout_sec=5, lang='en'):
    """
    Record a brief reply and classify it as 'yes', 'no' or None from the backend ASR text.
    The person has `timeout_sec` to start speaking; 1 s of silence closes the reply.
    """
    try:
        recorder = ALProxy("ALAudioRecorder", ROBOT_IP, ROBOT_PORT)
    except Exception:
        return None
    reason, _, _ = record_turn(recorder, silence_threshold=1.0, max_duration=timeout_sec + 6,
                               no_speech_timeout=timeout_sec)
    if reason == "no_speech_timeout":
        return None
    data = send_to_backend(language=lang, image_age=None, turn_id=None)
    if not data:
        return None
    return classify_yes_no(data.get("transcribed_text") or "")


# --- Tablet ----------------------------------------------------------------

def display_transcription_and_response(transcribed, response):
    try:
        import urllib
        transcribed_q = urllib.quote(transcribed.encode('utf-8'))
        response_q = urllib.quote(response.encode('utf-8'))
        url = TABLET_BASE + "/static/tablet/message.html?transcribed={}&response={}".format(
            transcribed_q, response_q)
        tab = ALProxy("ALTabletService", ROBOT_IP, ROBOT_PORT)
        tab.loadUrl(url)
        tab.showWebview()
        print("Tablet displaying URL:", url)
    except Exception as e:
        print("Could not show text on tablet:", e)


def show_tablet_output(data):
    requested_action = (data.get("requested_action") or "").lower().strip()
    transcribed = data.get("transcribed_text") or ""
    response = data.get("response") or ""
    if SIMON_STARTED:
        print("Simon is running - skipping tablet message display.")
        return
    if requested_action in ["simon", "tictactoe"]:
        print("Game requested, not showing transcription.")
        return
    display_transcription_and_response(transcribed, response)


# --- Vision ----------------------------------------------------------------

def start_face_watcher():
    """Connect once and subscribe ALFaceDetection once."""
    global _qi_session, _memory, _face_detect, _face_watcher_started
    if _face_watcher_started:
        return
    _qi_session = qi.Session()
    _qi_session.connect("tcp://{}:{}".format(ROBOT_IP, ROBOT_PORT))
    _memory = _qi_session.service("ALMemory")
    _face_detect = _qi_session.service("ALFaceDetection")
    try:
        _face_detect.setRecognitionEnabled(False)
        _face_detect.setTrackingEnabled(False)
    except Exception:
        pass
    try:
        _face_detect.subscribe("face_watch")
    except Exception:
        pass
    _face_watcher_started = True
    print("Face watcher started (subscribed once).")


def face_seen_now(min_size=0.015):
    """True if a face with normalized area >= min_size is present now."""
    try:
        if _memory is None:
            return False
        data = _memory.getData("FaceDetected")
        if isinstance(data, list) and len(data) >= 2 and len(data[1]) > 0:
            shape = data[1][0][0]  # [0, alpha, beta, sizeX, sizeY]
            w, h = shape[3], shape[4]
            return (w * h) >= min_size
    except Exception as e:
        print("face_seen_now error:", e)
    return False


def crop_face(image_path, output_path=CROPPED_IMAGE):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) == 0:
            return False
        x, y, w, h = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[0]
        face_resized = cv2.resize(img[y:y + h, x:x + w], (224, 224))
        try:
            cv2.imwrite(output_path, face_resized, [cv2.IMWRITE_WEBP_QUALITY, 85])
        except Exception:
            cv2.imwrite(output_path.replace(".webp", ".jpg"), face_resized, [cv2.IMWRITE_JPEG_QUALITY, 72])
        return True
    except Exception as e:
        print("Face crop error:", e)
        return False


def reset_head_position():
    try:
        motion = ALProxy("ALMotion", ROBOT_IP, ROBOT_PORT)
        motion.setStiffnesses("Head", 1.0)
        motion.setAngles(["HeadPitch"], -0.2, 0.1)
        time.sleep(1)
    except Exception:
        pass


def speak_text(text, lang='en'):
    try:
        tts = ALProxy("ALTextToSpeech", ROBOT_IP, ROBOT_PORT)
        tts.setLanguage("Italian" if lang == "it" else "English")
        if _tts_marks["start"] is None:
            _tts_marks["start"] = time.time()
        tts.say(text.encode('utf-8') if isinstance(text, unicode) else text)
        _tts_marks["end"] = time.time()
    except Exception as e:
        print("speak_text error:", e)


def take_photo_on_robot():
    try:
        photo = ALProxy("ALPhotoCapture", ROBOT_IP, ROBOT_PORT)
        photo.setResolution(1)  # 320x240
        photo.setColorSpace(11)
        photo.setPictureFormat("jpg")
        photo.setCameraID(0)
        photo.takePictures(1, ROBOT_PHOTO_DIR, PHOTO_NAME.split(".")[0])
        return os.path.join(ROBOT_PHOTO_DIR, PHOTO_NAME)
    except Exception:
        return None


def transfer_photo_to_pc(robot_path, local_path=LOCAL_IMAGE):
    try:
        cmd = ["scp", "-q", "-i", SSH_KEY_PATH,
               "-o", "PubkeyAcceptedKeyTypes=+ssh-rsa",
               "-o", "HostkeyAlgorithms=+ssh-rsa",
               "nao@{}:{}".format(ROBOT_IP, robot_path), local_path]
        subprocess.check_call(cmd)
        return True
    except Exception:
        return False


def _crop_file():
    if os.path.exists(CROPPED_IMAGE):
        return CROPPED_IMAGE, "image/webp"
    jpg = CROPPED_IMAGE.replace(".webp", ".jpg")
    if os.path.exists(jpg):
        return jpg, "image/jpeg"
    return None, None


# --- Backend ---------------------------------------------------------------

def send_to_backend(language='en', image_age=None, turn_id=None):
    """
    Post the current audio (and the face crop when image_age is not None).
    Returns the full JSON payload or None.
    """
    handles = []
    try:
        fa = open(LOCAL_AUDIO, "rb"); handles.append(fa)
        files = {'file': fa}
        data = {'lang': language, 'session_id': SESSION_ID}
        if turn_id is not None:
            data['turn_id'] = str(turn_id)
        if image_age is not None:
            path, mime = _crop_file()
            if path:
                fi = open(path, "rb"); handles.append(fi)
                files['image'] = (os.path.basename(path), fi, mime)
                data['image_age_turns'] = str(image_age)
        res = requests.post(BACKEND_API_URL, files=files, data=data, timeout=60)
        if res.status_code == 200:
            payload = json.loads(res.text)
            print("Transcribed:", payload.get("transcribed_text"))
            print("Combined emotion:", payload.get("emotion_combined"), payload.get("emotion_trace"))
            print("Speaking:", payload.get("response"))
            return payload
        print("Backend error:", res.status_code, res.text)
    except Exception as e:
        print("Backend error:", str(e))
    finally:
        for h in handles:
            try:
                h.close()
            except Exception:
                pass
    return None


# ---- Router context (no ALMemory on tablet) ----
class Games(object):
    @staticmethod
    def open_tictactoe():
        tablet_ttt.tablet_show_ttt(reset=True, wait=2.0)
        tablet_ttt.ttt_inline_loop(lang=CTX.lang, poll_hz=2.0, auto_restart=True, max_games=3)
        print("Tic Tac Toe session completed.")
        CTX.speak("Tic Tac Toe is finished!", CTX.lang)

    def open_simon(self):
        open_simon()

    def current_app(self):
        try:
            return tg.current_app()
        except Exception:
            return None

    def close(self):
        close_simon()

    def set_prompt(self, icon, text):
        tg.set_simon_prompt(icon, text)


class Ctx(object):
    def __init__(self):
        self.lang = "en"
        self.games = Games()

    def speak(self, text, lang):
        self.lang = lang
        speak_text(text, lang)

    def listen_yes_no(self, lang):
        return listen_for_yes_no(timeout_sec=4, lang=lang)

    def cooldown(self, action, seconds):
        return _can_do_action_now(action)

    def can_do(self, action):
        return _can_do_action_now(action)

    def do_motion(self, action, lang):
        from perform_actions import perform_dance, perform_hug, perform_handshake
        if action == "dance":
            perform_dance()
        elif action == "hug":
            perform_hug()
        elif action == "handshake":
            perform_handshake()


CTX = Ctx()


def do_first_turn_handshake(lang='en'):
    global _handshake_done
    if _handshake_done or not HANDSHAKE_ON_FIRST_TURN:
        return
    try:
        if not face_seen_now(min_size=0.015):
            print("No face seen. Skipping handshake.")
            return
    except Exception:
        pass
    try:
        CTX.speak("Nice to meet you!" if lang == "en" else "Piacere di conoscerti!", lang)
    except Exception as e:
        print("Could not speak handshake greeting:", e)
    try:
        if CTX.can_do("handshake"):
            CTX.do_motion("handshake", lang)
            _handshake_done = True
    except Exception as e:
        print("Handshake failed via CTX:", e)


def process_response(data, lang):
    """
    Per-turn Simon flow; otherwise defer to the action router.
    Returns True when the turn was consumed by Simon.
    """
    global SIMON_STARTED, SIMON_ROUND

    reply = (data.get("response") or "")
    req = (data.get("requested_action") or "").lower()

    if req in ("hug", "dance", "handshake", "wave", "tictactoe"):
        handle_stage_and_action(data, CTX, lang)
        return False
    if ("tic tac toe" in reply.lower()) or ("tris" in reply.lower()):
        data = {
            "response": reply or {"en": "Let's play Tic Tac Toe!", "it": "Giochiamo a Tris!"}[lang],
            "requested_action": "tictactoe",
            "action_stage": "perform"
        }
        handle_stage_and_action(data, CTX, lang)
        return False

    if ("simon" in reply.lower()) or (req == "simon") or SIMON_STARTED:
        deck = _get_simon_deck(lang)
        max_rounds = len(deck)

        if not SIMON_STARTED:
            open_simon()
            SIMON_STARTED = True
            SIMON_ROUND = 0
            speak_text({"en": "Let's play Simon Says!", "it": "Giochiamo a Simon Dice!"}[lang], lang)

        SIMON_ROUND = max(0, min(SIMON_ROUND, max_rounds - 1))
        icon, line = deck[SIMON_ROUND]
        try:
            tg.set_simon_round(SIMON_ROUND + 1, max_rounds)
        except Exception:
            pass
        tg.set_simon_prompt(icon, line)
        speak_text(line, lang)
        try:
            tg.set_timer(TIMER_FALLBACK_SEC)
        except Exception:
            pass

        if SIMON_ROUND == max_rounds - 1:
            try:
                tg.add_star_ui()
            except Exception:
                pass
            final_label = u"Bravo!" if lang == "it" else u"Great job!"
            try:
                tg.finish_after(TIMER_FALLBACK_SEC + 0.8, final_label)
            except Exception:
                pass
            time.sleep(TIMER_FALLBACK_SEC + 0.9)
            speak_text(final_label, lang)
            CTX.speak("We finished Simon Says!" if lang == "en" else "Abbiamo finito Simon Dice!", lang)
            time.sleep(1.0)
            display_transcription_and_response(data.get("transcribed_text", ""), data.get("response", ""))
            SIMON_STARTED = False
            SIMON_ROUND = 0
        else:
            SIMON_ROUND += 1
        return True

    handle_stage_and_action(data, CTX, lang)
    return False


def start_simon_session(lang):
    open_simon()
    speak_text({"en": "Do what I say only when I say: Simon says!",
                "it": "Fallo solo quando dico: Simon dice!"}[lang], lang)


def run_full_simon_session(lang):
    """Drives all 6 exercises back-to-back (used by offer_simon)."""
    start_simon_session(lang)
    deck = _get_simon_deck(lang)   # was SIMON_DECK (undefined -> NameError)
    for i, (icon, line) in enumerate(deck):
        tg.set_simon_prompt(icon, line)
        speak_text(line, lang)
        try:
            tg.set_timer(TIMER_FALLBACK_SEC)
        except Exception:
            pass
        time.sleep(TIMER_FALLBACK_SEC + 0.5)
        tg.add_star_ui()
        if i < len(deck) - 1:
            tg.next_exercise_ui()
    tg.next_exercise_ui()
    speak_text({"en": "Great job!", "it": "Bravo!"}[lang], lang)


def offer_simon(lang, timeout_sec=4):
    speak_text({"en": "Do you want to play Simon Says?", "it": "Vuoi giocare a Simon Dice?"}[lang], lang)
    ans = listen_for_yes_no(timeout_sec=timeout_sec, lang=lang)
    if ans == "yes":
        run_full_simon_session(lang)
        return True
    if ans == "no":
        speak_text({"en": "Okay, maybe later.", "it": u"Va bene, magari più tardi."}[lang], lang)
    return False


def offer_tictactoe(lang, timeout_sec=4):
    speak_text({"en": "Do you want to play Tic Tac Toe?", "it": "Vuoi giocare a Tris?"}[lang], lang)
    ans = listen_for_yes_no(timeout_sec=timeout_sec, lang=lang)
    if ans == "yes":
        CTX.games.open_tictactoe()
        return True
    if ans == "no":
        speak_text({"en": "Okay, maybe later.", "it": u"Va bene, magari più tardi."}[lang], lang)
    return False


def main():
    print("Starting informal client. Session:", SESSION_ID, "| config:", CONFIG_LABEL)
    try:
        lang = raw_input("Select language (en/it): ").strip().lower()
    except Exception:
        lang = "en"
    if lang not in ["en", "it"]:
        lang = "en"

    for f in [CROPPED_IMAGE, CROPPED_IMAGE.replace(".webp", ".jpg"), LOCAL_IMAGE]:
        try:
            if os.path.exists(f):
                os.remove(f)
        except Exception as e:
            print("Could not remove:", f, e)

    try:
        camera = ALProxy("ALVideoDevice", ROBOT_IP, ROBOT_PORT)
        camera.setParam(18, 0)
        camera.setParam(22, 1)
        camera.setParam(23, 1)
    except Exception as e:
        print("Camera params skipped:", e)

    reset_head_position()
    recorder = ALProxy("ALAudioRecorder", ROBOT_IP, ROBOT_PORT)
    start_face_watcher()

    speak_text({"en": "Hi! I'm Pepper.", "it": "Ciao! Sono Pepper."}[lang], lang)
    do_first_turn_handshake(lang)

    logger = TurnLogger("turn_log_informal.csv")
    freshness = ImageFreshness(max_age_turns=MAX_IMAGE_AGE_TURNS)
    last_photo_turn = -1
    turn = 0

    try:
        while True:
            turn += 1                       # advances on every turn, Simon included
            _tts_marks["start"] = _tts_marks["end"] = None
            row = {"session_id": SESSION_ID, "turn_id": turn, "mode": "informal",
                   "config": CONFIG_LABEL, "silence_threshold_s": SILENCE_THRESHOLD,
                   "no_speech_timeout_s": NO_SPEECH_TIMEOUT}

            end_reason, t_start, t_end = record_turn(recorder)
            row.update({"capture_start_unix": t_start, "capture_end_unix": t_end,
                        "capture_s": t_end - t_start, "end_reason": end_reason})

            if end_reason == "no_speech_timeout":
                # Nobody spoke: return to listening without a generated reply.
                logger.write(row)
                continue

            # --- refresh vision every MAX_STALE_TURNS, otherwise reuse a recent crop with its age ---
            age = freshness.age(turn)
            want_refresh = (age is None) or (age >= MAX_STALE_TURNS)
            can_retry = (last_photo_turn == -1) or (turn - last_photo_turn >= VISION_RETRY_COOLDOWN_TURNS)
            if want_refresh and can_retry and face_seen_now(min_size=0.015):
                last_photo_turn = turn
                robot_path = take_photo_on_robot()
                if robot_path and transfer_photo_to_pc(robot_path) and crop_face(LOCAL_IMAGE):
                    freshness.captured(turn)
            image_age = freshness.age(turn) if freshness.usable(turn) else None
            row["image_age_turns"] = image_age

            row["request_sent_unix"] = time.time()
            data = send_to_backend(language=lang, image_age=image_age, turn_id=turn)
            row["response_received_unix"] = time.time()
            row["roundtrip_s"] = row["response_received_unix"] - row["request_sent_unix"]

            if not data:
                row["error"] = "backend"
                logger.write(row)
                continue
            if data.get("stale") or (data.get("turn_id") not in (None, turn, str(turn))):
                row["stale"] = True
                logger.write(row)
                continue

            merge_server_timing(row, data)
            row.update({"transcript_chars": len(data.get("transcribed_text") or ""),
                        "emotion_combined": data.get("emotion_combined"),
                        "requested_action": data.get("requested_action"),
                        "action_stage": data.get("action_stage")})

            # As before: the action router (or the Simon flow) speaks the reply.
            show_tablet_output(data)
            process_response(data, lang)
            row["tts_start_unix"] = _tts_marks["start"]
            row["tts_end_unix"] = _tts_marks["end"]
            logger.write(row)

    except KeyboardInterrupt:
        print("\nExiting cleanly.")
    finally:
        try:
            recorder.stopMicrophonesRecording()
        except Exception:
            pass
        try:
            if _face_detect is not None:
                _face_detect.unsubscribe("face_watch")
        except Exception:
            pass
        logger.close()


if __name__ == "__main__":
    main()
