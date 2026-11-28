# SPDX-License-Identifier: Apache-2.0
"""
Sidecar API routes: ``/v1/sidecars/{model}/{path}`` reaches the sidecar server
of ``model`` at ``/{path}``, unchanged.

- A job (any POST except the server's ``/v1/cancel`` and ``/v1/unload``) loads
  the model through the engine pool and holds a lease until it answers, like
  any other inference request.
- Other requests (``GET /health``, ``POST /v1/cancel``) never load the model;
  for an unloaded model they get the answer an idle server would give.
- ``POST /v1/unload`` unloads the model from the pool, which ends its server.
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from ..engine.sidecar import SidecarAbortedError, SidecarEngine, is_sidecar_job

router = APIRouter(prefix="/v1/sidecars", tags=["sidecars"])

# Hop-by-hop and oMLX-side headers that do not belong to the sidecar request.
_DROPPED_HEADERS = frozenset(
    {"host", "authorization", "x-api-key", "content-length", "connection"}
)
_IDLE_ANSWERS = {
    ("GET", "/health"): {"status": "ok", "loaded": False, "busy": False},
    ("POST", "/v1/cancel"): {"canceled": False},
}


def _sidecar_headers(request: Request) -> dict[str, str]:
    return {
        name: value
        for name, value in request.headers.items()
        if name.lower() not in _DROPPED_HEADERS
    }


def _response(answer: httpx.Response) -> Response:
    return Response(
        content=answer.content,
        status_code=answer.status_code,
        media_type=answer.headers.get("content-type"),
    )


@router.api_route("/{model}/{path:path}", methods=["GET", "POST"])
async def forward_to_sidecar(model: str, path: str, request: Request) -> Response:
    """Forward one request to the sidecar server of ``model``."""
    from omlx.server import EngineType, get_engine, get_engine_pool, resolve_model_id

    pool = get_engine_pool()
    model_id = resolve_model_id(model) or model
    entry = pool.get_entry(model_id)
    if entry is None or entry.engine_type != "sidecar":
        raise HTTPException(status_code=404, detail=f"Sidecar not found: {model}")
    method = request.method
    path = "/" + path
    body = await request.body()
    forward = {
        "query": request.url.query,
        "headers": _sidecar_headers(request),
        "body": body,
    }

    if method == "POST" and path == "/v1/unload":
        unloaded = await pool.request_unload(model_id, reason="sidecar unload")
        return JSONResponse(
            {"unloaded": unloaded}, status_code=200 if unloaded else 202
        )

    if not is_sidecar_job(method, path):
        engine = entry.engine
        if not isinstance(engine, SidecarEngine):
            idle = _IDLE_ANSWERS.get((method, path))
            if idle is None:
                raise HTTPException(
                    status_code=409, detail=f"Sidecar not loaded: {model_id}"
                )
            return JSONResponse({**idle, "loading": entry.is_loading})
        try:
            return _response(await engine.forward(method, path, **forward))
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    leased: list[str] = []
    engine = await get_engine(
        model_id, EngineType.SIDECAR, _lease=True, _leased_out=leased
    )
    try:
        answer = await engine.forward(method, path, **forward)
    except SidecarAbortedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        if leased:
            await pool.release_engine(leased[0])
    return _response(answer)
