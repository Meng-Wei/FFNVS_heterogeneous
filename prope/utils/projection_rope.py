"""Ray-induced angular positions for projection-aware 2D RoPE."""

from typing import Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .functional import Camera, camera_to_raymap


def dirs_to_lon_lat(dirs_cam: Tensor) -> Tuple[Tensor, Tensor]:
    """Convert camera-space rays (+x right, +y down, +z forward) to radians."""
    if dirs_cam.shape[-1] != 3:
        raise ValueError("Expected ray directions with last dimension 3.")
    x, y, z = dirs_cam.unbind(dim=-1)
    lon = torch.atan2(x, z)
    horiz = torch.sqrt(x * x + z * z).clamp_min(1e-6)
    lat = torch.atan2(-y, horiz)
    return lon, lat


def projection_rope_positions(
    dirs_cam: Tensor, *, mode: Literal["spherical", "circular"] = "spherical"
) -> Tuple[Tensor, ...]:
    """Return angular axes, or their seam-free circular embedding.

    Outputs retain the leading dimensions of ``dirs_cam``. Flatten them in the
    same view/row/column order as the attention tokens before passing them to
    ``PropeDotProductAttention``. Circular order is cos(lon), cos(lat), sin(lon),
    sin(lat), matching token_positions_x/y/x2/y2.
    """
    lon, lat = dirs_to_lon_lat(dirs_cam)
    if mode == "spherical":
        return lon, lat
    if mode == "circular":
        return torch.cos(lon), torch.cos(lat), torch.sin(lon), torch.sin(lat)
    raise ValueError(f"Unknown projection RoPE mode: {mode}.")


def patch_ray_directions(
    cams: Camera,
    *,
    patch_size: int,
    raymap_cam: Optional[Tensor] = None,
    sample_top_left: bool = False,
) -> Tensor:
    """Select one camera-space ray per patch.

    With intrinsics, the default constructs rays on the downscaled patch grid.
    With a supplied full-resolution raymap, it selects pixel P//2 in each patch.
    ``sample_top_left=True`` selects pixel 0 in both cases.
    Tokenizer sampling density never changes these geometric inputs.
    """
    if patch_size <= 0 or cams.height % patch_size or cams.width % patch_size:
        raise ValueError(
            "Camera dimensions must be divisible by a positive patch_size."
        )
    if raymap_cam is not None:
        expected = (*cams.camtoworld.shape[:2], cams.height, cams.width, 6)
        if tuple(raymap_cam.shape) != expected:
            raise ValueError(
                f"Expected camera raymap shape {expected}, got {tuple(raymap_cam.shape)}."
            )
        offset = 0 if sample_top_left else patch_size // 2
        dirs = raymap_cam[..., offset::patch_size, offset::patch_size, 3:]
    else:
        if cams.K is None:
            raise ValueError("Provide camera intrinsics or a camera-space raymap.")
        raymap = camera_to_raymap(
            cams.K,
            torch.eye(
                4, dtype=cams.camtoworld.dtype, device=cams.camtoworld.device
            ).expand_as(cams.camtoworld),
            height=cams.height,
            width=cams.width,
            downscale=1 if sample_top_left else patch_size,
            distortion=cams.distortion,
        )
        dirs = (
            raymap[..., ::patch_size, ::patch_size, 3:]
            if sample_top_left
            else raymap[..., 3:]
        )
    return F.normalize(dirs, dim=-1, eps=1e-6)
