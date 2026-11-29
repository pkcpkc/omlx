# mmaudio plugin

A soundtrack timed to a video clip with [MMAudio](https://github.com/hkchengrex/MMAudio) (CLIP and Synchformer conditioning, flow matching, BigVGAN at 44.1 kHz), on PyTorch MPS; MMAudio has no MLX port. Model-specific.

| Model type | Route | Recognised by |
| --- | --- | --- |
| `video_to_audio` | `POST /v1/audio/foley` | MMAudio's weights layout: `weights/mmaudio_<variant>.pth` and `ext_weights/` |

**Weights.** A folder with `weights/mmaudio_large_44k_v2.pth` and `ext_weights/` (`v1-44.pth`, `synchformer_state_dict.pth`), about 6 GB, from [hkchengrex/MMAudio](https://huggingface.co/hkchengrex/MMAudio). With several variants in `weights/`, the largest is served; set another with `[options] variant = "small_44k"`. Fetch them into the oMLX models folder with:

```bash
omlx plugins run mmaudio download                      # mmaudio-large-44k-v2
omlx plugins run mmaudio download --variant small_44k  # mmaudio-small-44k
```

**Requests.** `{ model, video: base64 MP4, prompt, negative_prompt?, duration, steps?, cfg_strength?, seed?, job_id? }`. It answers `{ audio: base64 FLAC, video: base64 MP4 with the sound, duration }`.

**Options:** `full_precision = true` uses float32 (slower, more memory).

**Memory.** Estimate `1.6 × weights + 2.5 GiB`. Measured peak 10.2 GiB for large_44k_v2.

**Licence.** Code MIT. Weights CC-BY-NC 4.0 (non-commercial).
