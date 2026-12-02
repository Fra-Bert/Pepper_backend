# -*- coding: utf-8 -*-
# structured_robot_loop.py (file: structured_router.py) -- structured lesson client (Python 2.7 / NAOqi)
#
# Changes in this version:
#   1. End-of-turn detection fixed (same Python 2.7 wave bug as the informal client):
#      tail-window VAD + Endpointer with a no-speech timeout before onset.
#   2. Unique SESSION_ID per run, passed to every tablet page (sid=...). The tablet
#      pages and the client previously all used the fixed id "structured-session",
#      so two robots/tablets on one server overwrote each other's lesson state.
#   3. turn_id sent; stale replies discarded.
#   4. The server now decides step advancement (explicit event or [action:next_step]);
#      the client announces when a lesson is complete and offers a new topic.
#   5. One CSV row per turn (turn_log_structured.csv).
from __future__ import print_function
import os
import sys
import time
import json
import requests
import webrtcvad

from turn_utils import tail_has_speech, Endpointer, new_session_id, TurnLogger, merge_server_timing

sys.path.append(os.environ.get("NAOQI_SDK_PATH", "<PATH_TO_PYNAOQI_SITE_PACKAGES>"))

from naoqi import ALProxy

# --- Configuration ---
ROBOT_IP = os.environ.get("PEPPER_IP", "<ROBOT_IP>")
ROBOT_PORT = 9559
RECORD_PATH = "/tmp/mic.wav"
LOCAL_AUDIO = "speech.wav"
SSH_KEY_PATH = os.environ.get("NAO_SSH_KEY", "<PATH_TO_ROBOT_SSH_KEY>")
BACKEND_API_URL = os.environ.get("PEPPER_BACKEND_BASE", "http://<BACKEND_HOST>:8000")
SESSION_ID = os.environ.get("PEPPER_SID") or new_session_id("structured")
CONFIG_LABEL = os.environ.get("PEPPER_CONFIG", "default")

# Turn capture (values unchanged; semantics now correct)
SILENCE_THRESHOLD = 2.5
MAX_DURATION = 20
NO_SPEECH_TIMEOUT = 8.0
CHUNK_MS = 30
FRAME_DURATION = CHUNK_MS / 1000.0
TAIL_MS = 300

vad = webrtcvad.Vad(3)


# --- Tablet ---
def show_tablet_page(url_path):
    tab = ALProxy("ALTabletService", ROBOT_IP, ROBOT_PORT)
    full_url = "{}{}".format(BACKEND_API_URL, url_path)
    tab.showWebview(full_url)
    time.sleep(1)


def speak_text(text, lang='en'):
    try:
        tts = ALProxy("ALTextToSpeech", ROBOT_IP, ROBOT_PORT)
        tts.setLanguage("Italian" if lang == "it" else "English")
        tab = ALProxy("ALTabletService", ROBOT_IP, ROBOT_PORT)
        from urllib import quote
        encoded_text = quote(text.encode('utf-8') if isinstance(text, unicode) else text)
        tab.showWebview("{}/static/chat.html?sid={}&msg={}".format(BACKEND_API_URL, SESSION_ID, encoded_text))
        tts.say(text.encode('utf-8') if isinstance(text, unicode) else text)
    except Exception as e:
        print("speak_text error:", e)


def clear_local_audio_buffer():
    try:
        open(LOCAL_AUDIO, 'wb').close()
    except Exception as e:
        print("Could not clear audio buffer:", str(e))


def reset_head_position():
    try:
        motion = ALProxy("ALMotion", ROBOT_IP, ROBOT_PORT)
        motion.setStiffnesses("Head", 1.0)
        motion.setAngles(["HeadPitch"], -0.2, 0.1)
        time.sleep(1)
    except Exception:
        pass


# --- Audio utilities ---
def scp_audio():
    cmd = (
        "scp -q -i {key} -o PubkeyAcceptedKeyTypes=+ssh-rsa -o HostkeyAlgorithms=+ssh-rsa "
        "nao@{ip}:{remote} {local}"
    ).format(key=SSH_KEY_PATH, ip=ROBOT_IP, remote=RECORD_PATH, local=LOCAL_AUDIO)
    os.system(cmd)


def is_speaking(filepath):
    return tail_has_speech(filepath, vad, tail_ms=TAIL_MS, frame_ms=CHUNK_MS)


def record_turn(recorder):
    try:
        recorder.stopMicrophonesRecording()
    except Exception:
        pass
    recorder.startMicrophonesRecording(RECORD_PATH, "wav", 16000, [1, 0, 0, 0])
    print("Recording started...")
    ep = Endpointer(SILENCE_THRESHOLD, MAX_DURATION, NO_SPEECH_TIMEOUT)
    reason = None
    while reason is None:
        scp_audio()
        reason = ep.update(is_speaking(LOCAL_AUDIO))
        if reason is None:
            time.sleep(FRAME_DURATION)
    recorder.stopMicrophonesRecording()
    scp_audio()
    return reason, ep.start, time.time()


# --- Backend ---
def send_audio_to_backend(language='en', course='math', topic=None, reset=False, turn_id=None, advance=False):
    try:
        with open(LOCAL_AUDIO, "rb") as fa:
            data = {
                'lang': language,
                'session_id': SESSION_ID,
                'course': course,
                'reset': 'true' if reset else 'false',
                'advance': 'true' if advance else 'false',
            }
            if topic:
                data['topic'] = topic
            if turn_id is not None:
                data['turn_id'] = str(turn_id)
            res = requests.post("{}/api/structured/".format(BACKEND_API_URL),
                                files={'file': fa}, data=data, timeout=60)
        if res.status_code == 200:
            response_data = res.json()
            print(u"Transcribed: {}".format(response_data.get("transcribed_text", "")))
            print(u"Robot says: {}".format(response_data.get("response", "")))
            print(u"Step: {} -> {} ({})".format(response_data.get("step_index"),
                                                response_data.get("next_step_index"),
                                                response_data.get("advance_reason")))
            return response_data
        print("Backend error:", res.status_code, res.text)
    except Exception as e:
        print("Exception while sending to backend:", str(e))
    return None


def _poll(path, key):
    while True:
        try:
            res = requests.get(BACKEND_API_URL + path + SESSION_ID, timeout=10)
            if res.status_code == 200:
                value = res.json().get(key, "")
                if value:
                    return value
        except Exception as e:
            print("Polling error:", str(e))
        time.sleep(2)


def wait_for_course_selection():
    return _poll("/api/structured/get_selected_course/?sid=", "course")


def wait_for_topic_selection():
    return _poll("/api/structured/get_selected_topic/?sid=", "topic")


def reset_selected_course():
    try:
        requests.post(BACKEND_API_URL + "/api/structured/reset_course/", json={"session_id": SESSION_ID}, timeout=10)
    except Exception:
        pass


def reset_selected_topic():
    try:
        requests.post(BACKEND_API_URL + "/api/structured/reset_topic/", json={"session_id": SESSION_ID}, timeout=10)
    except Exception:
        pass


def show_course_page(lang):
    show_tablet_page("/static/select_course.html?lang={}&sid={}".format(lang, SESSION_ID))


def show_topic_page(course, lang):
    show_tablet_page("/static/select_topic.html?course={}&lang={}&sid={}".format(course, lang, SESSION_ID))


def choose_new_topic(course, lang):
    reset_selected_topic()
    show_topic_page(course, lang)
    topic = wait_for_topic_selection()
    clear_local_audio_buffer()
    speak_text({"en": "Okay! Let's begin the new topic: {}".format(topic),
                "it": "Va bene! Iniziamo con il nuovo argomento: {}".format(topic)}[lang], lang)
    return topic


def structured_loop(lang="en", course="math", topic=None):
    recorder = ALProxy("ALAudioRecorder", ROBOT_IP, ROBOT_PORT)
    reset_head_position()
    logger = TurnLogger("turn_log_structured.csv")
    turn = 0
    try:
        while True:
            turn += 1
            row = {"session_id": SESSION_ID, "turn_id": turn, "mode": "structured",
                   "config": CONFIG_LABEL, "silence_threshold_s": SILENCE_THRESHOLD,
                   "no_speech_timeout_s": NO_SPEECH_TIMEOUT}
            reason, t0, t1 = record_turn(recorder)
            row.update({"capture_start_unix": t0, "capture_end_unix": t1,
                        "capture_s": t1 - t0, "end_reason": reason})
            if reason == "no_speech_timeout":
                logger.write(row)        # no pressure: just listen again
                continue

            row["request_sent_unix"] = time.time()
            data = send_audio_to_backend(language=lang, course=course, topic=topic, turn_id=turn)
            row["response_received_unix"] = time.time()
            row["roundtrip_s"] = row["response_received_unix"] - row["request_sent_unix"]

            if not data:
                row["error"] = "backend"
                logger.write(row)
                speak_text({"en": "Sorry, I didn't catch that.", "it": "Scusa, non ho capito."}[lang], lang)
                continue
            if data.get("stale") or (data.get("turn_id") not in (None, turn, str(turn))):
                row["stale"] = True
                logger.write(row)
                continue

            merge_server_timing(row, data)
            row.update({"transcript_chars": len(data.get("transcribed_text") or ""),
                        "emotion_combined": data.get("emotion_combined"),
                        "requested_action": data.get("requested_action"),
                        "advance_reason": data.get("advance_reason")})

            response = data.get("response", "")
            redirect = data.get("redirect", "")
            row["tts_start_unix"] = time.time()
            if response:
                speak_text(response, lang)
            row["tts_end_unix"] = time.time()
            logger.write(row)

            if redirect == "topic":
                topic = choose_new_topic(course, lang)
            elif redirect == "course":
                reset_selected_course()
                reset_selected_topic()
                show_course_page(lang)
                course = wait_for_course_selection()
                show_topic_page(course, lang)
                topic = wait_for_topic_selection()
                clear_local_audio_buffer()
                speak_text({"en": "Great! We will start the new course: {} with topic: {}".format(course, topic),
                            "it": "Fantastico! Iniziamo il nuovo corso: {} con l'argomento: {}".format(course, topic)}[lang], lang)
            elif data.get("lesson_complete"):
                speak_text({"en": "We finished this topic. Choose another one when you are ready.",
                            "it": "Abbiamo finito questo argomento. Scegline un altro quando vuoi."}[lang], lang)
                topic = choose_new_topic(course, lang)
    except KeyboardInterrupt:
        print("Exiting.")
    finally:
        try:
            recorder.stopMicrophonesRecording()
        except Exception:
            pass
        logger.close()


# --- Main Entry ---
if __name__ == "__main__":
    try:
        lang = raw_input("Language (en/it): ").strip().lower()
        if lang not in ["en", "it"]:
            lang = "en"
    except Exception:
        lang = "en"

    print("Session:", SESSION_ID, "| config:", CONFIG_LABEL)
    reset_selected_course()
    reset_selected_topic()

    show_course_page(lang)
    selected_course = wait_for_course_selection()
    show_topic_page(selected_course, lang)
    selected_topic = wait_for_topic_selection()

    speak_text({
        "en": "Great! Let's start with the topic: {}".format(selected_topic),
        "it": "Perfetto! Iniziamo con l'argomento: {}".format(selected_topic)
    }[lang], lang)

    structured_loop(lang=lang, course=selected_course, topic=selected_topic)
