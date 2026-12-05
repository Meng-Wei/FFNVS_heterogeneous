"""Camera-centered ray frames for unified camera positional encoding."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from einops import einsum, rearrange, repeat
from torch import Tensor

from .functional import fisheye_unproject_grid


def _pinhole_unproject_grid(
    height: int, width: int, fx: Tensor, fy: Tensor, cx: Tensor, cy: Tensor
) -> Tensor:
    """Pinhole rays on an integer pixel grid.

    Keeping sqrt(1+r2)/(1+r2), rather than replacing it with rsqrt, preserves
    floating-point rounding.
    """
    ys, xs = torch.meshgrid(
        torch.linspace(0, height - 1, height, dtype=fx.dtype, device=fx.device),
        torch.linspace(0, width - 1, width, dtype=fx.dtype, device=fx.device),
        indexing="ij",
    )
    x = (xs[None] - cx[:, None, None]) / fx[:, None, None]
    y = (ys[None] - cy[:, None, None]) / fy[:, None, None]
    r2 = x * x + y * y
    gamma = torch.sqrt(1 + r2) / (1 + r2)
    return torch.stack([gamma * x, gamma * y, gamma], dim=-1)


def world_to_ray_mats(d_cam: Tensor, c2w: Tensor) -> Tensor:
    """Return [B,T,H,W,4,4] world-to-ray frames rooted at camera centers.

    +Z follows the ray, +X is camera-Y cross +Z, and +Y is +Z cross +X.
    Inputs are camera-space rays [B,H,W,3] and poses [B,T,4,4]. Frames with NaN
    ray directions are replaced by identity matrices.
    """
    batch, height, width, _ = d_cam.shape
    frames = c2w.shape[1]
    d_cam = repeat(d_cam, "b h w c -> b t h w c", t=frames)
    origin_cam = torch.zeros_like(d_cam)
    rotation = c2w[..., :3, :3]
    translation = c2w[..., :3, 3]
    d_world = einsum(rotation, d_cam, "b t i j, b t h w j -> b t h w i")
    cam_y = repeat(rotation[..., :, 1], "b t c -> b t h w c", h=height, w=width)
    z_ray = F.normalize(d_world, dim=-1, eps=1e-6)
    x_ray = F.normalize(torch.cross(cam_y, z_ray, dim=-1), dim=-1, eps=1e-6)
    y_ray = F.normalize(torch.cross(z_ray, x_ray, dim=-1), dim=-1, eps=1e-6)
    rotation_l2w = torch.stack([x_ray, y_ray, z_ray], dim=-1)
    rotation_w2l = rearrange(rotation_l2w, "b t h w i j -> b t h w j i")
    origin_world = einsum(rotation, origin_cam, "b t i j, b t h w j -> b t h w i")
    origin_world = origin_world + repeat(
        translation, "b t c -> b t h w c", h=height, w=width
    )
    translation_w2l = -einsum(
        rotation_w2l, origin_world, "b t h w i j, b t h w j -> b t h w i"
    )
    raymats = torch.zeros(
        batch, frames, height, width, 4, 4, device=d_cam.device, dtype=d_cam.dtype
    )
    raymats[..., :3, :3] = rotation_w2l
    raymats[..., :3, 3] = translation_w2l
    raymats[..., 3, 3] = 1.0
    raymats[torch.isnan(d_world).any(-1)] = torch.eye(
        4, device=d_cam.device, dtype=d_cam.dtype
    )
    return raymats


def build_ucpe_raymats(
    c2ws: Tensor,
    Ks: Tensor,
    distortion: Optional[Tensor],
    patches_x: int,
    patches_y: int,
    img_shape: Tuple[int, int, int],
    pixel_center_offset: float = 0.0,
) -> Tensor:
    """Construct [B,V,Py,Px,4,4] frames from pinhole/fisheye intrinsics.

    The default samples the integer patch grid (offset zero), which
    differs from the representative rays used for spherical RoPE positions.
    """
    scale_x = patches_x / img_shape[1]
    scale_y = patches_y / img_shape[0]
    fx = Ks[..., 0, 0] * scale_x
    fy = Ks[..., 1, 1] * scale_y
    cx = Ks[..., 0, 2] * scale_x
    cy = Ks[..., 1, 2] * scale_y
    batch, cameras = fx.shape[:2]
    fx_flat, fy_flat = fx.reshape(-1), fy.reshape(-1)
    cx_flat = (cx - pixel_center_offset).reshape(-1)
    cy_flat = (cy - pixel_center_offset).reshape(-1)
    d_cam = _pinhole_unproject_grid(
        patches_y, patches_x, fx_flat, fy_flat, cx_flat, cy_flat
    )
    if distortion is not None:
        dist_flat = distortion.reshape(-1, 4)
        dist_zero_mask = dist_flat.abs().max(dim=1).values <= 1e-8
        if torch.all(dist_zero_mask):
            pass
        elif torch.all(~dist_zero_mask):
            d_cam = fisheye_unproject_grid(
                height=patches_y,
                width=patches_x,
                fx=fx_flat,
                fy=fy_flat,
                cx=cx_flat,
                cy=cy_flat,
                dist=dist_flat,
                dtype=Ks.dtype,
                device=Ks.device,
                pixel_center_offset=pixel_center_offset,
            )
        else:
            d_fisheye = fisheye_unproject_grid(
                height=patches_y,
                width=patches_x,
                fx=fx_flat[~dist_zero_mask],
                fy=fy_flat[~dist_zero_mask],
                cx=cx_flat[~dist_zero_mask],
                cy=cy_flat[~dist_zero_mask],
                dist=dist_flat[~dist_zero_mask],
                dtype=Ks.dtype,
                device=Ks.device,
                pixel_center_offset=pixel_center_offset,
            )
            d_cam[~dist_zero_mask] = d_fisheye.to(d_cam.dtype)
    raymats = world_to_ray_mats(d_cam, c2ws.reshape(batch * cameras, 1, 4, 4))
    return raymats.reshape(batch, cameras, patches_y, patches_x, 4, 4)


def build_ucpe_raymats_from_raymap(
    c2ws: Tensor,
    raymap_cam: Tensor,
    *,
    patches_x: int,
    patches_y: int,
    patch_size: int,
) -> Tensor:
    """Construct camera-center frames from [B,V,H,W,6] camera raymaps.

    Samples pixel (0,0) in each patch, even when
    spherical RoPE positions separately use the patch-center pixel.
    """
    if raymap_cam.ndim != 5 or raymap_cam.shape[-1] != 6:
        raise ValueError("raymap_cam must have shape [B,V,H,W,6].")
    if c2ws.shape[:2] != raymap_cam.shape[:2]:
        raise ValueError(
            "c2ws and raymap_cam must have the same batch/view dimensions."
        )
    batch, cameras, height, width, _ = raymap_cam.shape
    if patch_size <= 0 or height % patch_size or width % patch_size:
        raise ValueError(
            "Raymap dimensions must be divisible by a positive patch_size."
        )
    if (height // patch_size, width // patch_size) != (patches_y, patches_x):
        raise ValueError("Raymap dimensions do not match the requested patch grid.")
    dirs_cam = F.normalize(
        raymap_cam[..., ::patch_size, ::patch_size, 3:], dim=-1, eps=1e-6
    )
    raymats = world_to_ray_mats(
        dirs_cam.reshape(batch * cameras, patches_y, patches_x, 3),
        c2ws.reshape(batch * cameras, 1, 4, 4),
    )
    return raymats.reshape(batch, cameras, patches_y, patches_x, 4, 4)
