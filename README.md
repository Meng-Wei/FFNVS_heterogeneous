# Feedforward Novel View Synthesis for Heterogeneous Cameras

Local raymaps and projection-aware rotary positional encoding for feedforward
novel view synthesis with heterogeneous cameras, built on PRoPE and LVSM.

The implementation combines:

- **Local raymaps:** express the rays within each image patch in a local frame,
  preserving their angular relationships.
- **Standard UCPE:** construct a camera-centered coordinate frame for each patch
  from its viewing ray and camera pose.
- **Projection RoPE:** use camera-ray longitude and latitude as rotary positions.

## Installation

```bash
git clone https://github.com/Meng-Wei/FFNVS_heterogeneous.git
cd FFNVS_heterogeneous
pip install -r requirements.txt
pip install -e .
```

The requirements specify PyTorch 2.5.1. Use a PyTorch installation appropriate
for your CUDA or CPU environment.

## Inference

The model configuration and checkpoint loader are in
[`nvs/projection_rope.py`](nvs/projection_rope.py).

```python
import torch
from nvs.projection_rope import (
    projection_rope_model_config,
    load_projection_rope_model,
)

config = projection_rope_model_config(
    ref_views=2,
    img_shape=(224, 336, 3),
)
model = load_projection_rope_model(
    "checkpoint.pt", config=config, device="cuda",
)

# Images and Camera tensors must be on the model device.
with torch.inference_mode():
    rgb = model(ref_images, ref_cameras, target_cameras).sigmoid()
```

### Images and cameras

`ref_images` is a float32 tensor `[B, Vref, Href, Wref, 3]`, with RGB values in
`[0, 1]`. Cameras use `prope.utils.functional.Camera`:

| Field | Format |
| --- | --- |
| `K` | Float32 pixel intrinsics `[B, V, 3, 3]`, or `None` when supplying a raymap |
| `camtoworld` | Float32 camera-to-world poses `[B, V, 4, 4]` |
| `width`, `height` | Image dimensions as integers |
| `distortion` | Optional OpenCV fisheye coefficients `[B, V, 4]`, ordered `k1, k2, k3, k4` |

Camera axes are **+x right, +y down, +z forward**. When resizing or cropping
images, update the intrinsics accordingly. Image dimensions must be divisible
by the patch size; reference and target resolutions may differ.

For other central camera models, supply `ref_raymap_cam` and/or
`tar_raymap_cam` to `model.forward`. Each raymap is `[B, V, H, W, 6]`, storing
three zero origin channels followed by three unit direction channels in camera
coordinates. Set the corresponding camera's `K=None` to construct UCPE frames
from these rays.

## Configuration

The default Projection RoPE configuration uses local raymaps, standard UCPE,
and spherical longitude/latitude RoPE.

Architecture and frequency settings are configurable through
`projection_rope_model_config`. The command-line interface exposes
`--patch-size`, `--d-model`, `--nhead`, `--dim-feedforward`, `--num-layers`,
`--no-qk-norm`, `--rope-freq-base`, and `--rope-freq-scale`.

Standalone geometry functions are available in
[`local_raymap.py`](prope/utils/local_raymap.py),
[`projection_rope.py`](prope/utils/projection_rope.py), and
[`ucpe.py`](prope/utils/ucpe.py).

## Acknowledgements

This implementation builds on [PRoPE](https://github.com/liruilong940607/prope),
[LVSM](https://haian-jin.github.io/projects/LVSM/), and
[UCPE](https://github.com/chengzhag/UCPE).

The camera-centered ray-frame construction follows
[Unified Camera Positional Encoding for Controlled Video Generation](https://arxiv.org/abs/2512.07237).
We thank the authors for making their work and code available.
