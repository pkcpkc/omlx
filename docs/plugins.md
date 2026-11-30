# Plugins: image, video and audio models

Plugins add model types that oMLX's own engines don't serve: image editing, segmentation, layer separation, image-to-video and video-to-audio. A plugin model is an ordinary oMLX model. It sits in the models folder, is recognised from its files, and is listed with the others. oMLX loads it on first use, counts its memory and evicts it (or another model) when one doesn't fit. Pinning, idle unload and aborts under memory pressure work as for any model.

```mermaid
flowchart LR
  C[client] -->|"/v1/images/edits · /v1/videos · …<br/>model in the body"| API
  subgraph OMLX["oMLX"]
    API[plugin routes] --> POOL[engine pool<br/>admit · evict · idle unload · pin]
    POOL --> LLM[LLMs, in process]
    POOL --> WE[WorkerEngine]
  end
  WE -->|starts · forwards · ends| W1["mflux worker<br/>own venv"]
  WE --> W2[sam worker]
  WE --> W3[ltx worker]
  WE --> W4[…]
```

A plugin's models can't run in oMLX's process, because they need other libraries: PyTorch, diffusers, or MLX builds that differ from oMLX's pinned one. So each plugin has a **worker**, a small HTTP server in the plugin's own venv. oMLX starts it for a model on a loopback port, forwards the model's jobs to it, measures its whole process tree, and ends the process to unload the model.

## Plugins

| Plugin | Model type | Route | Models | Runs on |
| --- | --- | --- | --- | --- |
| [`mflux`](../omlx/plugins/mflux/README.md) | `image_edit` | `POST /v1/images/edits` | Qwen-Image 2.1 Edit (8-bit, Turbo 4-bit, …): the mflux families wired up | MLX |
| [`sam`](../omlx/plugins/sam/README.md) | `image_segment` | `POST /v1/images/segmentations` | SAM 3 | PyTorch MPS |
| [`qwen_layered`](../omlx/plugins/qwen_layered/README.md) | `image_layers` | `POST /v1/images/layers` | Qwen-Image-Layered (model-specific) | PyTorch MPS |
| [`ltx`](../omlx/plugins/ltx/README.md) | `image_to_video` | `POST /v1/videos` | LTX-2.x distilled packs | MLX |
| [`mmaudio`](../omlx/plugins/mmaudio/README.md) | `video_to_audio` | `POST /v1/audio/foley` | MMAudio (model-specific) | PyTorch MPS |

Each plugin's README says how it recognises a model, where to get the weights, what its requests take, and its memory estimate.

## Setup

```bash
brew install uv                       # the Homebrew formula pulls it in
omlx plugins install all              # or: omlx plugins install sam ltx
omlx plugins list                     # installed, missing, or outdated (requirements changed)
```

The venvs go to `~/.omlx/plugins/<plugin>/venv`, on the plugin's Python, and are only rebuilt when the plugin's `requirements.txt` changes. Then put the weights into the models folder (each plugin's README has the download command), or link a folder that already exists:

```bash
ln -s ~/.cache/huggingface/hub/models--facebook--sam3/snapshots/<rev> ~/.omlx/models/sam3
```

The folder name is the model id. Restart oMLX, or reload its models, to pick up new folders. A model whose plugin isn't installed is still listed, but loading it fails with the `omlx plugins install …` command to run.

## Requests

Every job names its model as in the OpenAI API: `"model"` in the JSON body, or the `model` field of the multipart form (`/v1/images/edits`, which takes OpenAI's image edit shape). Each route takes only models of its type. A job loads its model if needed and holds it until it answers, so the model isn't evicted mid-job.

A request with a `job_id` can be followed and canceled while it waits or runs:

```bash
curl -s -H "Authorization: Bearer $KEY" localhost:8000/v1/jobs/j1
# {"job_id": "j1", "model": "ltx-2.5-distilled", "state": "running",
#  "progress": {"phase": "denoising", "step": 5, "total": 8, "percent": 62}}
curl -s -X POST -H "Authorization: Bearer $KEY" localhost:8000/v1/jobs/j1/cancel
# {"canceled": true}; the job answers 499
```

`state` is `waiting` while the model loads or other jobs run, then `running`; a finished job answers 404. Unloading is oMLX's own `POST /v1/models/{model}/unload`, which ends the worker. `GET /v1/plugins` lists the plugins, their state and models.

## Memory

oMLX admits and evicts a plugin model by its estimate: at first the plugin's formula over the weight sizes, calibrated on a measured model. While jobs run, oMLX samples the worker tree's footprint and keeps the highest per model folder in `~/.omlx/plugins/peaks.json`. When a job beats the stored peak, that peak plus 10% replaces the model's size at once, so no memory value has to be maintained by hand. Jobs of different sizes peak differently (frames, resolution), so the stored value only grows.

`GET /v1/models/status` gives each model's size (`estimated_size`) and what it rests on (`size_source`): `measured` (a job's peak), `configured` (`memory_gb`), `estimate` (the formula, no job yet) or, for the other models, `weights`; and the memory ceiling (`final_ceiling`). A client that runs jobs side by side can count on the measured sizes and run a model still at `estimate` alone.

## `omlx-engine.toml`

Optional, in a model folder: picks the plugin for a folder that isn't recognised, or sets memory or worker options.

```toml
engine = "ltx"          # required: the plugin
memory_gb = 20          # instead of the estimate and the measured peak
[options]               # passed to the worker as flags (low_ram = true -> --low-ram)
low_ram = true
```

## Logs

Each worker writes to `~/.omlx/logs/<model>.log`; oMLX's own log has the loads, evictions and new peaks:

```bash
grep -E "Plugin|Evicting|new peak" ~/.omlx/logs/server.log | tail
```

## Writing a plugin

A plugin is a folder in `omlx/plugins/`, registered in `omlx/plugins/__init__.py`:

- **`plugin.py`**: a `Plugin` subclass with `name`, `model_types`, `python`, `torch` (PyTorch MPS), and `detect(folder)`, which returns `Detected(model_type, estimated_bytes, options)` for a folder it serves, else None. It must be cheap: discovery asks every plugin about every folder.
- **`worker.py`**: started as `python worker.py --port N --model-dir FOLDER [--option …]`. It loads the model, then serves it with `omlx_worker.py`'s `/health` and `/v1/cancel` plus its job route. It runs in the plugin's venv and never imports oMLX.
- **`requirements.txt`**, pinned where a library has no release; **`README.md`**.
- Tools such as `mflux/export.py` and `mmaudio/download.py` run in the plugin's venv with `omlx plugins run <plugin> <tool>`.

A new model type also needs its route in `JOB_ROUTES` (`omlx/plugins/routes.py`). Test with a fake worker as in `tests/test_plugins.py`.

## In the fork

The `plugins` branch of `pkcpkc/omlx` is upstream oMLX plus this package. The hooks into upstream files are small:
- `model_discovery.py` asks `plugins.detect()`;
- `engine_pool.py` creates `WorkerEngine`s and counts their memory;
- `server.py` includes the routes;
- `admin/routes.py` lists plugin folders on the Models tab;
- `cli.py` adds `omlx plugins`.

Homebrew: `brew install --HEAD pkcpkc/omlx/omlx-plugins` (`Formula/omlx-plugins.rb`, derived from upstream's by `scripts/plugins_formula.py`).
