"""Construct and sample camera ray encodings for image tokenizers."""

import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor

from .functional import Camera, camera_to_raymap, raymap_to_plucker
from .local_raymap import localray_normalize_dirs as _localray_normalize_dirs


def _validate_raymap_sampling_rate(sampling_rate: float) -> float:
    if isinstance(sampling_rate, bool):
        raise ValueError(
            f"raymap_sampling_rate must be a finite positive number, got {sampling_rate!r}."
        )
    rate = float(sampling_rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(
            f"raymap_sampling_rate must be a finite positive number, got {sampling_rate!r}."
        )
    return rate


def _scaled_ray_dimension(value: int, sampling_rate: float, *, name: str) -> int:
    rate = _validate_raymap_sampling_rate(sampling_rate)
    scaled_float = int(value) * rate
    scaled = int(round(scaled_float))
    if not math.isclose(scaled_float, scaled, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            f"raymap_sampling_rate must produce an integer {name}. "
            f"Got {value} * {rate} = {scaled_float}."
        )
    if scaled <= 0:
        raise ValueError(
            f"raymap_sampling_rate produces an empty {name}. Got {scaled}."
        )
    return scaled


def _resample_raymap_override(
    raymap: Tensor,
    sampling_rate: float,
) -> Tensor:
    """Return a tokenizer-only sampled copy of a camera-space raymap.

    The caller retains the original override for UCPE and other geometry paths.
    Pixel-center bilinear sampling with ``align_corners=False`` matches the
    sampling convention used by ``camera_to_raymap``. Directions are normalized
    again after interpolation.
    """
    rate = _validate_raymap_sampling_rate(sampling_rate)
    if rate == 1.0:
        return raymap
    if raymap.ndim != 5 or int(raymap.shape[-1]) != 6:
        raise ValueError(
            f"raymap override must have shape [B,V,H,W,6], got {tuple(raymap.shape)}."
        )

    target_h = _scaled_ray_dimension(int(raymap.shape[-3]), rate, name="raymap height")
    target_w = _scaled_ray_dimension(int(raymap.shape[-2]), rate, name="raymap width")
    flat = rearrange(raymap, "b v h w c -> (b v) c h w")
    flat = F.interpolate(
        flat,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )
    sampled = rearrange(
        flat,
        "(b v) c h w -> b v h w c",
        b=int(raymap.shape[0]),
        v=int(raymap.shape[1]),
    )
    origins = sampled[..., :3]
    directions = F.normalize(sampled[..., 3:], dim=-1, eps=1e-6)
    return torch.cat([origins, directions], dim=-1)


def _camera_to_sampled_raymap(
    *,
    Ks: Tensor,
    camtoworlds: Tensor,
    height: int,
    width: int,
    downscale: int,
    distortion: Optional[Tensor],
    sampling_rate: float,
) -> Tensor:
    """Preserve legacy downscale behavior while supporting explicit sampling."""
    rate = _validate_raymap_sampling_rate(sampling_rate)
    if rate == 1.0:
        return camera_to_raymap(
            Ks=Ks,
            camtoworlds=camtoworlds,
            height=height,
            width=width,
            downscale=downscale,
            distortion=distortion,
        )
    if int(downscale) != 1:
        raise ValueError(
            "raymap_sampling_rate cannot be combined with a non-unit legacy "
            f"img_shape/cam_shape downscale (got downscale={downscale})."
        )
    return camera_to_raymap(
        Ks=Ks,
        camtoworlds=camtoworlds,
        height=height,
        width=width,
        distortion=distortion,
        sampling_rate=rate,
    )


def create_rays(
    *,
    cams: Camera,
    ray_encoding: Literal[
        "plucker",
        "camray",
        "localray",
        "camray_localray",
        "none",
        "raymap",
    ] = "plucker",
    img_shape: Tuple[int, int, int],
    cam_shape: Tuple[int, int, int],
    patch_size: Optional[int] = None,
    shared_rays: Optional[Tensor] = None,
    raymap_override: Optional[Tensor] = None,
    enable_local_frame: bool = False,
    sampling_rate: float = 1.0,
) -> Tensor:
    """Convert cameras to raymaps.

    Args:
        cams: prope.utils.functional.Camera with batched K/camtoworld.
        ray_encoding: "raymap" returns origins+dirs; "plucker" returns Plücker; "camray" is camera-space dirs;
            "localray" is per-patch normalized camera-space dirs; "camray_localray" concatenates camray dirs with
            localray dirs (dropping the redundant 3 zero channels); "none" uses shared_rays.
        img_shape: (H, W, C) image shape used to compute downscale from cam_shape.
        cam_shape: (H, W, C) raymap shape used to compute downscale from img_shape.
        patch_size: Required when ray_encoding in {"localray", "camray_localray"}.
        shared_rays: Required when ray_encoding == "none"; base grid [H, W, C] resized to `cams.height/width` if needed.
        sampling_rate: Spatial sampling density used only to construct/tokenize
            raymaps. A rate of 2 samples each image axis twice as densely; 0.5
            samples each axis at half density.

    Returns:
        rays: [B, V, H, W, C]
    """
    batch_size, v = cams.camtoworld.shape[:2]
    cam_dtype = cams.camtoworld.dtype
    device = cams.camtoworld.device
    sampling_rate = _validate_raymap_sampling_rate(sampling_rate)

    if ray_encoding == "none":
        if sampling_rate != 1.0:
            raise ValueError(
                "raymap_sampling_rate only applies to constructed ray encodings; "
                "ray_encoding='none' requires raymap_sampling_rate=1.0."
            )
        if shared_rays is None:
            raise ValueError("shared_rays is required when ray_encoding == 'none'.")
        if shared_rays.ndim != 3:
            raise ValueError(
                "shared_rays must have shape [H, W, C]. "
                f"Got {tuple(shared_rays.shape)}."
            )
        target_h = int(cams.height)
        target_w = int(cams.width)
        if patch_size is not None and (
            (target_h % int(patch_size) != 0) or (target_w % int(patch_size) != 0)
        ):
            raise ValueError(
                "Camera H/W must be divisible by patch_size when creating rays. "
                f"Got {(target_h, target_w)} vs patch_size={int(patch_size)}."
            )

        base_h, base_w, _ = shared_rays.shape
        shared = shared_rays
        if (int(base_h), int(base_w)) != (target_h, target_w):
            # `dslr_panorama` can have mixed resolutions (DSLR context + pano target).
            # In ray_encoding='none', treat `shared_rays` as a base grid and resize
            # to match each camera resolution so patch grids align with images.
            shared_chw = shared.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
            shared_chw = F.interpolate(
                shared_chw,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )
            shared = shared_chw.squeeze(0).permute(1, 2, 0).contiguous()

        rays = repeat(shared, "h w c -> b v h w c", b=batch_size, v=v)
        return rays

    if ray_encoding == "localray":
        if patch_size is None:
            raise ValueError("patch_size is required when ray_encoding == 'localray'.")
        sampled_patch_size = _scaled_ray_dimension(
            int(patch_size),
            sampling_rate,
            name="ray patch size",
        )

        if raymap_override is not None:
            if (
                raymap_override.shape[:2] != (batch_size, v)
                or raymap_override.shape[-1] != 6
            ):
                raise ValueError(
                    "raymap_override must have shape [B, V, H, W, 6] matching cams.camtoworld. "
                    f"Got {tuple(raymap_override.shape)} vs B={batch_size} V={v}."
                )
            raymap_cam = _resample_raymap_override(raymap_override, sampling_rate)
        else:
            downscale = int(img_shape[0]) // int(cam_shape[0])
            raymap_cam = _camera_to_sampled_raymap(
                Ks=cams.K,
                camtoworlds=torch.eye(4, dtype=cam_dtype, device=device).broadcast_to(
                    cams.camtoworld.shape
                ),
                height=int(cams.height),
                width=int(cams.width),
                downscale=downscale,
                distortion=cams.distortion,
                sampling_rate=sampling_rate,
            )

        dirs_local = _localray_normalize_dirs(
            raymap_cam[..., 3:],
            patch_size=sampled_patch_size,
            enable_local_frame=bool(enable_local_frame),
        )
        # Camray-style Plücker: (dirs, zeros) since origins are in camera gauge.
        rays = torch.cat([dirs_local, torch.zeros_like(dirs_local)], dim=-1)
        return rays

    if ray_encoding == "camray_localray":
        if patch_size is None:
            raise ValueError(
                "patch_size is required when ray_encoding == 'camray_localray'."
            )
        sampled_patch_size = _scaled_ray_dimension(
            int(patch_size),
            sampling_rate,
            name="ray patch size",
        )

        if raymap_override is not None:
            if (
                raymap_override.shape[:2] != (batch_size, v)
                or raymap_override.shape[-1] != 6
            ):
                raise ValueError(
                    "raymap_override must have shape [B, V, H, W, 6] matching cams.camtoworld. "
                    f"Got {tuple(raymap_override.shape)} vs B={batch_size} V={v}."
                )
            raymap_cam = _resample_raymap_override(raymap_override, sampling_rate)
        else:
            downscale = int(img_shape[0]) // int(cam_shape[0])
            raymap_cam = _camera_to_sampled_raymap(
                Ks=cams.K,
                camtoworlds=torch.eye(4, dtype=cam_dtype, device=device).broadcast_to(
                    cams.camtoworld.shape
                ),
                height=int(cams.height),
                width=int(cams.width),
                downscale=downscale,
                distortion=cams.distortion,
                sampling_rate=sampling_rate,
            )

        dirs_cam = F.normalize(raymap_cam[..., 3:], dim=-1, eps=1e-6)
        dirs_local = _localray_normalize_dirs(
            dirs_cam,
            patch_size=sampled_patch_size,
            enable_local_frame=bool(enable_local_frame),
        )
        rays = torch.cat([dirs_cam, dirs_local], dim=-1)
        return rays

    if raymap_override is not None:
        if (
            raymap_override.shape[:2] != (batch_size, v)
            or raymap_override.shape[-1] != 6
        ):
            raise ValueError(
                "raymap_override must have shape [B, V, H, W, 6] matching cams.camtoworld. "
                f"Got {tuple(raymap_override.shape)} vs B={batch_size} V={v}."
            )
        rays = _resample_raymap_override(raymap_override, sampling_rate)
        if ray_encoding != "camray":
            # Convert camera-space raymap (origins=0, dirs in camera gauge) to world-space.
            R_cam = cams.camtoworld[..., :3, :3]  # [B,V,3,3]
            t_cam = cams.camtoworld[..., :3, 3]  # [B,V,3]
            dirs_cam = rays[..., 3:]
            dirs_world = torch.einsum("...ij,...hwj->...hwi", R_cam, dirs_cam)
            dirs_world = F.normalize(dirs_world, dim=-1, eps=1e-6)
            origins_world = torch.broadcast_to(
                t_cam[..., None, None, :], dirs_world.shape
            )
            rays = torch.cat([origins_world, dirs_world], dim=-1)
        if ray_encoding in ("plucker", "camray"):
            rays = raymap_to_plucker(rays)
        else:
            assert ray_encoding == "raymap"
        return rays

    downscale = int(img_shape[0]) // int(cam_shape[0])
    rays = _camera_to_sampled_raymap(
        Ks=cams.K,
        camtoworlds=(
            torch.eye(4, dtype=cam_dtype, device=device).broadcast_to(
                cams.camtoworld.shape
            )
            if ray_encoding == "camray"
            else cams.camtoworld
        ),
        height=int(cams.height),
        width=int(cams.width),
        downscale=downscale,
        distortion=cams.distortion,
        sampling_rate=sampling_rate,
    )
    if ray_encoding in ("plucker", "camray"):
        rays = raymap_to_plucker(rays)
    else:
        assert ray_encoding == "raymap"
    return rays
