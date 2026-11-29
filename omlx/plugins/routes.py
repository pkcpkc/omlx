# SPDX-License-Identifier: Apache-2.0
"""API routes of the plugin models.

Each job route serves one model type and names its model in the request,
as the OpenAI API does (``"model"`` in the JSON body or the multipart form):

    POST /v1/images/edits          image_edit       multipart (OpenAI shape, 1-10 images)
    POST /v1/images/segmentations  image_segment    JSON
    POST /v1/images/layers         image_layers     JSON
    POST /v1/videos                image_to_video   JSON
    POST /v1/audio/foley           video_to_audio   JSON

A job loads its model through the engine pool and holds a lease until it
answers, like any other inference request; the request goes to the model's
worker unchanged. A request with a ``job_id`` can be followed and canceled:

    GET  /v1/jobs/{job_id}         {"job_id", "model", "state": "waiting" | "running", "progress": {...} | null}
    POST /v1/jobs/{job_id}/cancel  {"canceled": bool}

``GET /v1/plugins`` lists the plugins and whether each one is installed.
Unloading is oMLX's own (``POST /v1/models/{model}/unload``), which ends the
worker.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from . import ENGINE_TYPE, describe
from .worker_engine import WorkerAbortedError, WorkerEngine

router = APIRouter(tags=["plugins"])

JOB_ROUTES = {
    "/v1/images/edits": ("image_edit", "multipart"),
    "/v1/images/segmentations": ("image_segment", "json"),
    "/v1/images/layers": ("image_layers", "json"),
    "/v1/videos": ("image_to_video", "json"),
    "/v1/audio/foley": ("video_to_audio", "json"),
}


def route_for(model_type: str) -> str:
    return next(
        (path for path, (t, _) in JOB_ROUTES.items() if t == model_type), "/v1/plugins"
    )


@dataclass
class _Job:
    model_id: str
    canceled: bool = False


# Jobs with an id, from their request until their answer
_jobs: dict[str, _Job] = {}


async def _read_job_request(
    request: Request, kind: str
) -> tuple[bytes, str | None, str | None]:
    """The raw body plus its ``model`` and ``job_id``."""
    body = await request.body()
    if kind == "multipart":
        try:
            form = await request.form()
        except Exception as exc:  # noqa: BLE001 - malformed form
            raise HTTPException(status_code=400, detail=f"Invalid form: {exc}") from exc
        model, job_id = form.get("model"), form.get("job_id")
    else:
        try:
            payload = json.loads(body or b"{}")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400, detail="The body must be a JSON object"
            )
        model, job_id = payload.get("model"), payload.get("job_id")
    model = model if isinstance(model, str) and model else None
    job_id = str(job_id) if isinstance(job_id, (str, int)) and str(job_id) else None
    return body, model, job_id


def _models_of_type(pool, model_type: str) -> list[str]:
    return sorted(
        model_id
        for model_id in pool.get_model_ids()
        if (entry := pool.get_entry(model_id)) is not None
        and entry.model_type == model_type
    )


def _response(answer: httpx.Response) -> Response:
    return Response(
        content=answer.content,
        status_code=answer.status_code,
        media_type=answer.headers.get("content-type"),
    )


def _job_route(path: str, model_type: str, kind: str):
    async def run_job(request: Request) -> Response:
        from omlx.server import (
            EngineType,
            get_engine,
            get_engine_pool,
            resolve_model_id,
        )

        body, model, job_id = await _read_job_request(request, kind)
        pool = get_engine_pool()
        if model is None:
            raise HTTPException(
                status_code=400,
                detail=f"model is required: one of {_models_of_type(pool, model_type)}",
            )
        model_id = resolve_model_id(model) or model
        entry = pool.get_entry(model_id)
        if (
            entry is None
            or entry.engine_type != ENGINE_TYPE
            or entry.model_type != model_type
        ):
            raise HTTPException(
                status_code=404,
                detail=f"No {model_type} model {model!r}; models: {_models_of_type(pool, model_type)}",
            )
        if job_id is not None:
            _jobs[job_id] = _Job(model_id)
        leased: list[str] = []
        try:
            engine = await get_engine(
                model_id, EngineType.PLUGIN, _lease=True, _leased_out=leased
            )
            if job_id is not None and _jobs[job_id].canceled:
                raise HTTPException(status_code=499, detail="Job canceled")
            answer = await engine.forward(
                "POST",
                path,
                headers={
                    "content-type": request.headers.get(
                        "content-type", "application/json"
                    )
                },
                body=body,
                job_id=job_id,
            )
        except WorkerAbortedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            if job_id is not None:
                _jobs.pop(job_id, None)
            if leased:
                await pool.release_engine(leased[0])
        return _response(answer)

    run_job.__name__ = f"plugin_{model_type}"
    run_job.__doc__ = f"Run one {model_type} job (see omlx/plugins/routes.py)."
    return run_job


for _path, (_model_type, _kind) in JOB_ROUTES.items():
    router.add_api_route(_path, _job_route(_path, _model_type, _kind), methods=["POST"])


def _running_engine(job: _Job) -> WorkerEngine | None:
    from omlx.server import get_engine_pool

    entry = get_engine_pool().get_entry(job.model_id)
    engine = entry.engine if entry is not None else None
    return engine if isinstance(engine, WorkerEngine) else None


@router.get("/v1/jobs/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No running job {job_id!r}")
    engine = _running_engine(job)
    running = engine is not None and job_id in engine.running_job_ids
    return JSONResponse(
        {
            "job_id": job_id,
            "model": job.model_id,
            "state": "running" if running else "waiting",
            "progress": await engine.progress() if running else None,
        }
    )


@router.post("/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> JSONResponse:
    job = _jobs.get(job_id)
    if job is None:
        return JSONResponse({"canceled": False})
    job.canceled = True
    engine = _running_engine(job)
    if engine is not None and job_id in engine.running_job_ids:
        return JSONResponse({"canceled": await engine.cancel(job_id)})
    # Not at its worker yet: the job ends with 499 once its model is loaded
    return JSONResponse({"canceled": True})


@router.get("/v1/plugins")
async def list_plugins() -> JSONResponse:
    from omlx.server import get_engine_pool

    pool = get_engine_pool()
    plugins = describe()
    for plugin in plugins:
        plugin["models"] = sorted(
            model_id
            for model_id in pool.get_model_ids()
            if (entry := pool.get_entry(model_id)) is not None
            and entry.engine_type == ENGINE_TYPE
            and entry.model_type in plugin["model_types"]
        )
    return JSONResponse({"plugins": plugins})
