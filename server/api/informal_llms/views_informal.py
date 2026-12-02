# views_informal.py
from __future__ import unicode_literals

from rest_framework.decorators import api_view

from .utils import client, cache
from ..informal_pipeline import run_informal_turn


@api_view(['POST'])
def informal_robot_endpoint(request):
    """
    Informal dialogue turn (shared implementation in api/informal_pipeline.py).
    This endpoint keeps its original behaviour of relying on the model's action tag
    only (no keyword fallback).
    """
    return run_informal_turn(request, client, cache, use_keyword_fallback=False)
