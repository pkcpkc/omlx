# mflux plugin

Image models on MLX through [mflux](https://github.com/mflux-community/mflux), pinned to a tested `main` commit.

| Family | Model type | Route | Recognised by |
| --- | --- | --- | --- |
| Qwen-Image 2.1 (normal and Turbo, any bits) | `image_edit` | `POST /v1/images/edits` | `model_index.json` `_class_name: QwenImage21Pipeline`, with `transformer/`, `vae/`, `text_encoder/` |

Add a family in `FAMILIES` of `plugin.py` (pipeline class to model type) and `worker.py` (mflux classes).

**Weights.** The plugin serves complete checkpoints only, which aren't published for Qwen-Image 2.1, so export one into the oMLX models folder:

```bash
omlx plugins run mflux export                  # qwen-image-2.1-edit-8bit, ~33 GB download, ~17 GB export
omlx plugins run mflux export --turbo --bits 4 # qwen-image-2.1-turbo-edit-4bit, 8 steps
```

mflux picks the Turbo config from the folder name, so keep "turbo" in it.

**Requests.** OpenAI's multipart shape: `model`, `prompt`, 1–10 `image` (or `image[]`) files, and optionally `mask` (white: redraw, black: keep, over the first image), `negative_prompt` (with `guidance` above 1), `size` (multiples of 32), `steps`, `seed`, `reference_resolution` (256–1024) and `job_id`. It answers `{ data: [{ b64_json }], seed }`.

**Options** (`[options]` in `omlx-engine.toml`): `low_ram = true` builds the model per job with mflux's memory saver (~10 GB peak, slower).

**Memory.** Estimate `(0.7 × weights + 10 GiB) × 1.1`. Measured: the 8-bit build peaks at 21.3 GiB, Turbo 4-bit at 16.1 GiB.

**Licence.** mflux MIT. Qwen-Image 2.1 weights: Qwen Research License (research and evaluation only).
