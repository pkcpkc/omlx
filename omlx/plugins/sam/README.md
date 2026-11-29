# sam plugin

Text-prompted instance segmentation with Meta's [SAM 3](https://huggingface.co/facebook/sam3) through transformers, on PyTorch MPS.

| Model type | Route | Recognised by |
| --- | --- | --- |
| `image_segment` | `POST /v1/images/segmentations` | `config.json` `model_type: sam3` or `sam3_video`, plus `model.safetensors` |

**Weights.** `facebook/sam3` is gated: accept its licence on Hugging Face and `hf auth login`, then download it into the models folder (or link its Hugging Face cache snapshot there):

```bash
hf download facebook/sam3 --local-dir ~/.omlx/models/sam3
```

**Requests.** `{ model, image: base64, prompts: ["object", "stuff"], threshold?, mask_threshold?, max_instances?, job_id? }`. The image is encoded once and every prompt runs against it; an instance found by several prompts comes back once. It answers `{ instances: [{ prompt, score, box: [x, y, w, h], mask: base64 RGBA PNG }] }`; nothing found is an empty list.

**Memory.** Estimate `1.25 × weights + 1.5 GiB`. Measured peak 4.7 GiB.

**Licence.** SAM License: commercial use allowed, with conditions (ship the licence, no military or weapons use).
