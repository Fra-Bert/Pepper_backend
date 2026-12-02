# views.py
from __future__ import unicode_literals

from rest_framework.response import Response
from rest_framework.decorators import api_view

from api.utils import client, cache
from .informal_pipeline import run_informal_turn


@api_view(['POST'])
def robot_endpoint(request):
    """
    Informal dialogue turn. The implementation now lives in informal_pipeline.py
    (shared with informal_llms/views_informal.py). Fixes: canonical affect labels,
    per-turn emotion in the system message, image-age discount, turn id, timing.
    """
    return run_informal_turn(request, client, cache, use_keyword_fallback=True)


#######################################################################
# api/views.py -- Pepper-NAO robot-to-robot dialogue testbed (unchanged)
from rest_framework.decorators import api_view
from rest_framework.response import Response
from .models import RobotMessage, Turn
from .utils import call_groq
from django.shortcuts import render


def build_history(sender, receiver):
    messages = RobotMessage.objects.filter(
        sender__in=[sender, receiver],
        receiver__in=[sender, receiver]
    ).order_by("-timestamp")[:6][::-1]

    history = [{
        "role": "system",
        "content": (
            "You're a friendly robot chatting with another smart machine. "
            "Be short, casual, and a bit futuristic. "
            "Reply with one short sentence only."
        )
    }]

    for msg in messages:
        role = "user" if msg.sender == sender else "assistant"
        history.append({
            "role": role,
            "content": msg.content
        })

    return history


@api_view(["POST"])
def send_message(request):
    sender = request.data.get("from")
    receiver = request.data.get("to")
    msg = request.data.get("msg")

    if not all([sender, receiver, msg]):
        return Response({"error": "Missing fields"}, status=400)

    # Skip saving "<TURN>" prompt
    if msg != "<TURN>":
        RobotMessage.objects.create(
            sender=sender,
            receiver=receiver,
            content=msg
        )

    try:
        history = build_history(sender, receiver)
        if msg != "<TURN>":
            history.append({"role": "user", "content": msg})

        ai_response = call_groq(history)

        RobotMessage.objects.create(
            sender=receiver,
            receiver=sender,
            content=ai_response
        )

        return Response({"status": "sent", "reply": ai_response})
    except Exception as e:
        return Response({"error": str(e)}, status=500)


@api_view(["GET"])
def receive_messages(request):
    robot = request.GET.get("robot")
    if not robot:
        return Response({"error": "Missing robot"}, status=400)

    msgs = RobotMessage.objects.filter(receiver=robot).order_by("timestamp")
    return Response({"messages": [{
        "from": m.sender,
        "to": m.receiver,
        "content": m.content,
        "timestamp": m.timestamp.isoformat()
    } for m in msgs]})


@api_view(["GET"])
def get_turn(request):
    turn = Turn.objects.first()
    return Response({"current_robot": turn.current_robot})


@api_view(["POST"])
def next_turn(request):
    current = request.data.get("current_robot")
    next_robot = "pepper" if current == "nao" else "nao"

    turn = Turn.objects.first()
    turn.current_robot = next_robot
    turn.save()

    return Response({"current_robot": next_robot})


@api_view(["POST"])
def clear_chat(request):
    RobotMessage.objects.all().delete()
    return Response({"status": "cleared"})


@api_view(["GET"])
def all_messages(request):
    robot = request.GET.get("robot")  # optional filter
    if robot:
        messages = RobotMessage.objects.filter(receiver=robot).order_by("timestamp")
    else:
        messages = RobotMessage.objects.all().order_by("timestamp")

    data = [
        {
            "from": m.sender,
            "to": m.receiver,
            "content": m.content,
            "timestamp": m.timestamp.isoformat()
        }
        for m in messages
    ]

    return Response({"messages": data})


@api_view(["POST"])
def clear_messages(request):
    RobotMessage.objects.all().delete()
    return Response({"status": "cleared"})


def chat_view(request):
    messages = RobotMessage.objects.all().order_by("timestamp")
    formatted = [
        {
            "sender": m.sender,
            "receiver": m.receiver,
            "content": m.content,
            "timestamp": m.timestamp.isoformat()
        } for m in messages
    ]
    return render(request, "chat.html", {"messages": formatted})


# ======================================================================================================
# Voice command endpoint. Its client is renamed command_client: the old module-level
# `client = ...` here silently replaced api.utils.client for robot_endpoint above.
from django.views.decorators.csrf import csrf_exempt
from rest_framework.decorators import api_view
from rest_framework.response import Response
import os
import openai
import tempfile
import shutil

command_client = openai.OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)

COMMANDS = {
    "come here": "forward",
    "go back": "backward",
    "turn left": "left",
    "turn right": "right",
    "stop": "stop",
    "hug": "hug",
    "handshake": "handshake",
    "dance": "dance"
}


@csrf_exempt
@api_view(['POST'])
def robot_command_view(request):
    if 'file' not in request.FILES:
        return Response({"error": "No audio file provided"}, status=400)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        shutil.copyfileobj(request.FILES['file'], tmp_file)
        audio_path = tmp_file.name

    try:
        with open(audio_path, 'rb') as fh:
            transcription = command_client.audio.transcriptions.create(
                file=(os.path.basename(audio_path), fh),
                model="whisper-large-v3",
                response_format="verbose_json",
                language='en'
            )
        transcribed_text = transcription.text.strip().lower()
    except Exception as e:
        return Response({"error": str(e)}, status=500)
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)

    # Command detection
    detected_command = None

    for phrase, action in COMMANDS.items():
        if phrase in transcribed_text:
            detected_command = action
            break
    # Dance logic
    if any(word in transcribed_text for word in ["dance", "let's dance", "show me a dance"]):
        detected_command = "dance"

    # handshake
    if any(word in transcribed_text for word in ["shake hand", "handshake", "let's shake hands"]):
        detected_command = "handshake"

    # hugging logic
    if any(word in transcribed_text for word in ["hug", "give me a hug", "can you hug me"]):
        detected_command = "hug"

    # waving logic
    if any(word in transcribed_text for word in ["wave", "hello", "hi"]):
        detected_command = "wave"

    if not detected_command:
        return Response({
            "transcribed_text": transcribed_text,
            "action": None,
            "message": "Sorry, I didn't understand that command."
        })

    return Response({
        "transcribed_text": transcribed_text,
        "action": detected_command,
        "message": "Command recognized: {}".format(detected_command)
    })


# ======================================================================================================
