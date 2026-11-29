# ltx plugin

Image-to-video with Lightricks' [LTX-2.x](https://huggingface.co/Lightricks/LTX-2.5) distilled through [ltx-2-mlx](https://github.com/dgrauet/ltx-2-mlx) (MIT), pinned to a tested commit. Each clip runs ltx-2-mlx in a child process, so the model is in memory only while a clip is made.

| Model type | Route | Recognised by |
| --- | --- | --- |
| `image_to_video` | `POST /v1/videos` | `split_model.json` with an `ltx-2…` recipe, plus `transformer-distilled.safetensors` |

**Weights.** The packs `dgrauet/ltx-2.5-mlx-q8` (or `-q4`, or `ltx-2.5-mlx` bf16) are gated: accept the LTX-2.5 licence on Hugging Face once. Only the distilled files are needed (about 41 GB of 70 GB for q8):

```bash
hf download dgrauet/ltx-2.5-mlx-q8 --local-dir ~/.omlx/models/ltx-2.5-distilled \
    --exclude "transformer-dev*" "*distilled-lora*"
```

**Requests.** `{ model, image: base64 first frame, prompt, negative_prompt?, width, height, frames, fps?, seed?, audio?, job_id? }`. `frames` is 8n+1 (97 = 4 s at 24 fps), `width` and `height` multiples of 64. A negative prompt goes through NAG (experimental), since the distilled sampler has no CFG; `steps` and `guide_scale` are ignored. `audio: true` keeps LTX's own soundtrack. It answers `{ video: base64 MP4, frames, fps }`.

**Options:** `low_ram = true` streams the transformer blocks from disk (lower peak, slower).

**Memory.** Estimate `transformer + 0.5 × text encoder + 3.5 GiB`. Measured on q8: 97 frames at 640×640 in 97 s, peak 26.7 GiB.

**Licence.** ltx-2-mlx MIT. Weights: LTX-2 Community License, free for organisations under US$10 M annual revenue.
