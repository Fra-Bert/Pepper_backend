# The Right Words at the Right Moment — code

Companion code for the article **"The Right Words at the Right Moment: Social-Cognitive Functions in an LLM-Connected Pepper–NAO Architecture for Inclusive Education"**.

The system connects SoftBank Pepper/NAO robots to a Django REST backend that handles speech recognition, multimodal affect estimation and LLM dialogue. Two interaction modes are supported:

- **Informal dialogue**: free conversation conditioned on the learner's estimated emotional state, with robot actions (handshake, movements) and tablet games (Simon Says, tic-tac-toe) offered or performed through action tags.
- **Structured lessons**: step-by-step lessons on 7 courses (math, emotions, daily routines, communication, programming, science, social scenarios), with course/topic selection on Pepper's tablet.

Both modes work in English and Italian.

## Architecture

```
Pepper / NAO (NAOqi, Python 2.7)                 Backend (Django REST, Python 3)
┌───────────────────────────────┐   audio +     ┌──────────────────────────────────────────┐
│ record turn (VAD endpointing) │   face crop   │ VAD check + Whisper ASR + noise filters  │
│ face capture & crop (OpenCV)  │ ────────────► │ affect: face + voice + text → late fusion│
│ TTS, gestures, tablet pages   │ ◄──────────── │ LLM reply (Groq, Llama 3.3 70B)          │
└───────────────────────────────┘ reply, emotion│ action tag parsing, session state, timing│
                                   action, timing└──────────────────────────────────────────┘
```

Per turn the server:

1. Rejects stale requests (`turn_id` older than the last processed one).
2. Transcribes the audio with Whisper (`whisper-large-v3-turbo`), after a WebRTC-VAD check (minimum 250 ms voiced) and filters on no-speech probability, log-probability and alphanumeric ratio. Short replies such as "yes", "no", "stop" or "sì" are always kept.
3. Estimates affect from three modalities and maps them onto one label set (`neutral, happy, sad, angry, fear, surprise, disgust`):
   - face: DeepFace
   - voice: SpeechBrain wav2vec2 (IEMOCAP)
   - text: DistilRoBERTa (GoEmotions) for English, FEEL-IT for Italian
4. Fuses them with weights vision 1.0 / audio 0.8 / text 0.6 and a threshold of 0.4. The vision score is discounted by the age of the face crop (×0.9 per turn, ignored after 6 turns).
5. Rebuilds the system prompt with the current fused emotion and calls the LLM (bounded history of 20 exchanges).
6. Parses action tags (`[action:...]`), with an optional keyword fallback. In lessons, the step advances only on `[action:next_step]` or an explicit teacher/tablet flag, never on a repeat or clarification request.
7. Returns the reply, per-modality emotions, fusion trace and per-stage timings.

## Repository layout

```
client/                         robot side (Python 2.7, NAOqi)
  robot_informal_com.py         informal dialogue loop: capture, face crop, TTS, actions, games
  structured_router.py          structured lesson loop with tablet course/topic selection
  turn_utils.py                 tail-window VAD, Endpointer, yes/no classifier, session ids,
                                image freshness, per-turn CSV logger
server/
  api/
    informal_pipeline.py        shared implementation of the informal turn
    interaction_core.py         pure helpers: label mapping, fusion, prompt building,
                                turn staleness, step-advance rules, stage timer
    whisper_guard.py            VAD pre-check, Whisper transcription, non-speech filtering
    views.py                    informal endpoint, robot-to-robot testbed, voice commands
    informal_llms/views_informal.py   informal endpoint (action tags only, no keyword fallback)
    structured_llm/views_struct.py    structured lesson endpoints (courses, topics, progress)
  static/
    select_course.html          tablet page: course selection
    select_topic.html           tablet page: topic selection
tests/
  test_fixes.py                 unit tests for the decision logic (no robot, network or models)
```

## Main endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/informal/robot/` | informal dialogue turn (multipart: `file`, optional `image`, `image_age_turns`, `session_id`, `turn_id`, `lang`, `reset`) |
| `POST /api/structured/` | structured lesson turn (`course`, `topic`, `advance`, …) |
| `GET /api/structured/get_courses/`, `get_topics/`, `get_progress/` | lesson metadata for the tablet |
| `POST /api/structured/set_course/`, `set_topic/`, `reset_course/`, `reset_topic/` | lesson state |

## Requirements

- **Server**: Python 3, Django + Django REST Framework, `openai` client (pointing at the Groq API), `langdetect`, `webrtcvad`, `ffmpeg`, and the affect models above (DeepFace, SpeechBrain, Hugging Face Transformers).
- **Robot client**: Python 2.7 with the NAOqi SDK (`pynaoqi` 2.8), `requests`, `webrtcvad`, `opencv-python`, SSH/SCP access to the robot for audio and photo transfer.

## Configuration

Environment variables:

| Variable | Used by | Meaning |
|---|---|---|
| `GROQ_API_KEY` | server | API key for ASR and LLM |
| `PEPPER_IP` | clients | robot IP address |
| `PEPPER_BACKEND` / `PEPPER_BACKEND_BASE` | clients | backend URL (informal / structured) |
| `PEPPER_TABLET_BASE` | informal client | base URL serving the tablet pages |
| `PEPPER_SID` | structured client | fixed session id (a unique one is generated otherwise) |
| `PEPPER_CONFIG` | clients | label written in the per-turn log (e.g. `whisper_standard`) |
| `NAOQI_SDK_PATH` | clients | path to the `pynaoqi` `site-packages` folder |
| `NAO_SSH_KEY` | clients | SSH private key used for SCP transfers from the robot |

Default values in angle brackets (`<ROBOT_IP>`, `<BACKEND_HOST>`, …) are placeholders: set the variables above or replace them before running. System prompts and course contents are read from a `prompts/` folder in the project root (`{lang}_course.txt`, `{lang}_course_{course}.txt`).

## Running the tests

```bash
pip install pytest
pytest tests/
```

## Logging

Each client writes one CSV row per turn (`turn_log_informal.csv`, `turn_log_structured.csv`) with capture time, round-trip time, server stage timings (vision, ASR, affect, LLM) and TTS time. These logs were used for the latency measurements reported in the article.

## Note

This repository contains the core interaction logic described in the paper. Some modules imported by the code are not included here: the affect classifier wrappers (`emotion_audio`, `emotion_face`, `emotion_text`), `action_detector`, `api/utils` (LLM client and cache), Django models/settings/URLs, the robot action router, the tablet game pages, and the prompt files.

## Citation

If you use this code, please cite the article (reference to be added on publication).
