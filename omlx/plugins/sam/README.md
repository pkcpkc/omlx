# sam plugin

Instance segmentation with Meta's [SAM 3](https://huggingface.co/facebook/sam3) through transformers, on PyTorch MPS: by name (text prompts), or everything without names (a grid of points).

| Model type | Route | Recognised by |
| --- | --- | --- |
| `image_segment` | `POST /v1/images/segmentations` | `config.json` `model_type: sam3` or `sam3_video`, plus `model.safetensors` |

**Weights.** `facebook/sam3` is gated: accept its licence on Hugging Face and `hf auth login`, then download it into the models folder (or link its Hugging Face cache snapshot there):

```bash
hf download facebook/sam3 --local-dir ~/.omlx/models/sam3
```

**Requests.** `{ model, image: base64, prompts?, threshold?, mask_threshold?, points_per_side?, iou_threshold?, stability_threshold?, min_area?, max_area?, max_instances?, job_id? }`. It answers `{ instances: [{ prompt, score, box: [x, y, w, h], mask: base64 RGBA PNG }] }`; nothing found is an empty list.

- **By name** (`prompts`: short noun phrases, e.g. `["person", "car"]`): SAM 3's concept segmentation. The image is encoded once and every prompt runs against it; an instance found by several prompts comes back once. `threshold` is the least score kept. Vague words (`object`, `stuff`, `thing`) find nothing: SAM 3 rejects concepts that are not specific; broad categories (`person`, `vehicle`, `animal`, `furniture`) work.
- **Everything** (`prompts` empty or omitted): SAM 3's point-prompted tracker (`Sam3TrackerModel`, same checkpoint, sharing the loaded vision backbone) is clicked on a `points_per_side`² grid (24). All three masks of each point are candidates; kept are those with predicted IoU ≥ `iou_threshold` (0.7), stability ≥ `stability_threshold` (0.85) and an area share of the image within `min_area` .. `max_area` (0.01 .. 0.85), best first, each dropped that overlaps a kept one by IoU > 0.7. `prompt` is then `""`. Wholes and their parts both come back. About 4 s for a 24² grid on an M-series GPU.

**Memory.** Estimate `1.25 × weights + 1.5 GiB`. Measured peak 4.7 GiB.

**Licence.** SAM License: commercial use allowed, with conditions (ship the licence, no military or weapons use).
