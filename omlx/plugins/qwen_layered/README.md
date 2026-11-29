# qwen_layered plugin

Splits an image into transparent RGBA layers, back to front, with [Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered) through diffusers, on PyTorch MPS. SDNQ builds load through `sdnq`. Model-specific: no other model does this.

| Model type | Route | Recognised by |
| --- | --- | --- |
| `image_layers` | `POST /v1/images/layers` | `model_index.json` `_class_name: QwenImageLayeredPipeline` |

**Weights.** The 4-bit SDNQ build (~17 GB; the bf16 original is ~58 GB):

```bash
hf download Disty0/Qwen-Image-Layered-SDNQ-uint4-svd-r32 --local-dir ~/.omlx/models/qwen-image-layered
```

**Requests.** `{ model, image: base64, layers: 1-10, resolution: 640 | 1024, steps?, seed?, prompt?, job_id? }`. Without a `prompt` the model captions the image itself first, which takes much longer. It answers `{ layers: [base64 RGBA PNG] }`.

**Options:** `cpu_offload = true` lowers the peak, slower.

**Memory.** Estimate `2 × weights + 2 GiB`. Measured peak 32.2 GiB for the uint4 build.

**Licence.** Apache 2.0, model and quantization.
