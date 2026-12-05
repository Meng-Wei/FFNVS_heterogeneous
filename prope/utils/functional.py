import math
import time
from collections import namedtuple
from numbers import Integral
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

Camera = namedtuple("Camera", ["K", "camtoworld", "width", "height", "distortion"])
Camera.__new__.__defaults__ = (None,)


def random_SO3(batch_size: Tuple[int], device="cpu"):
    # Step 1: Generate a batch of random matrices of shape (batch_size, 3, 3)
    random_matrices = torch.randn((*batch_size, 3, 3), device=device)
    random_matrices = random_matrices.reshape(-1, 3, 3)

    # Step 2: Apply QR decomposition to each matrix in the batch
    # The `torch.linalg.qr` function works for batches of matrices in newer PyTorch versions
    q, r = torch.linalg.qr(random_matrices)
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[..., None, :]

    # Step 3: Adjust for positive determinant in each matrix
    # Compute the determinants and find indices where the determinant is negative
    det_q = torch.det(q)
    negative_det_indices = det_q < 0

    # Flip the sign of the last column where determinant is negative
    q[negative_det_indices, :, 2] *= -1
    q = q.reshape(*batch_size, 3, 3)

    return q


def random_SE3(batch_size: Tuple[int], device="cpu"):
    random_matrices = torch.eye(4, device=device).repeat(*batch_size, 1, 1)
    random_matrices[..., :3, :3] = random_SO3(batch_size, device)
    random_matrices[..., :3, 3] = torch.randn(*batch_size, 3, device=device)
    return random_matrices


def patchify(x: Tensor, patch_size: int) -> Tensor:
    """Split an image tensor into patches.

    Args:
        x: The input image tensor with shape (..., H * P, W * P, C).
        patch_size: The size of the patch.

    Returns:
        The output tensor with shape (..., H * W, P * P * C).
    """
    assert (
        x.shape[-3] % patch_size == 0
    ), "Expected height to be divisible by patch_size."
    assert (
        x.shape[-2] % patch_size == 0
    ), "Expected width to be divisible by patch_size."

    x = rearrange(
        x, "... (h ph) (w pw) c -> ... (h w) (ph pw c)", ph=patch_size, pw=patch_size
    )
    return x


def unpatchify(x: Tensor, height: int, width: int, patch_size: int) -> Tensor:
    """Combine patches into an image tensor.

    Args:
        x: The input tensor with shape (..., H * W, P * P * C).
        height: The height of the original image.
        width: The width of the original image.
        patch_size: The size of the patch.

    Returns:
        The output tensor with shape (..., H * P, W * P, C).
    """
    assert height % patch_size == 0, "Expected height to be divisible by patch_size."
    assert width % patch_size == 0, "Expected width to be divisible by patch_size."

    x = rearrange(
        x,
        "... (h w) (ph pw c) -> ... (h ph) (w pw) c",
        h=height // patch_size,
        w=width // patch_size,
        ph=patch_size,
        pw=patch_size,
    )
    return x


def camera_to_raymap(
    Ks: Tensor,
    camtoworlds: Tensor,
    height: int,
    width: int,
    downscale: int = 1,
    include_ups: bool = False,
    distortion: Optional[Tensor] = None,
    offsets: Optional[Tensor] = None,
    sampling_rate: Optional[float] = None,
):
    """Construct the raymap from the camera intrinsics and extrinsics.

    Note: This function expects OpenCV camera coordinates.

    Args:
        Ks: The camera intrinsics tensor with shape (..., 3, 3).
        camtoworlds: The camera extrinsics tensor with shape (..., 4, 4).
        height: The height of original image corresponding to intrinsics.
        width: The width of original image corresponding to intrinsics.
        downscale: Legacy integer downscale factor for the raymap. Cannot be
            combined with ``sampling_rate``.
        include_ups: Whether to include the up direction in the raymap.
        distortion: Optional OpenCV fisheye distortion coefficients (..., 4).
        sampling_rate: Number of raymap samples per input-image pixel along each
            spatial axis. For example, ``2.0`` produces a double-resolution
            raymap and ``0.5`` produces a half-resolution raymap. The scaled
            height and width must both be integers.

    Returns:
        The raymap tensor with shape (..., H, W, 6).
    """
    assert Ks.shape[-2:] == (3, 3), "Expected Ks to have shape (..., 3, 3)."
    assert camtoworlds.shape[-2:] == (
        4,
        4,
    ), "Expected camtoworlds to have shape (..., 4, 4)."
    height = int(height)
    width = int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got {(height, width)}.")

    if sampling_rate is None:
        if isinstance(downscale, bool) or not isinstance(downscale, Integral):
            raise ValueError(
                f"downscale must be a positive integer, got {downscale!r}."
            )
        downscale = int(downscale)
        if downscale <= 0:
            raise ValueError(f"downscale must be positive, got {downscale}.")
        if width % downscale != 0 or height % downscale != 0:
            raise ValueError(
                "height and width must be divisible by downscale. "
                f"Got {(height, width)} and downscale={downscale}."
            )
        effective_sampling_rate = 1.0 / float(downscale)
        sampled_height = height // downscale
        sampled_width = width // downscale
    else:
        if downscale != 1:
            raise ValueError("downscale and sampling_rate cannot be used together.")
        if isinstance(sampling_rate, bool):
            raise ValueError(
                f"sampling_rate must be a positive number, got {sampling_rate!r}."
            )
        effective_sampling_rate = float(sampling_rate)
        if not math.isfinite(effective_sampling_rate) or effective_sampling_rate <= 0.0:
            raise ValueError(
                f"sampling_rate must be a finite positive number, got {sampling_rate!r}."
            )

        sampled_height_float = height * effective_sampling_rate
        sampled_width_float = width * effective_sampling_rate
        sampled_height = int(round(sampled_height_float))
        sampled_width = int(round(sampled_width_float))
        if not math.isclose(
            sampled_height_float, sampled_height, rel_tol=0.0, abs_tol=1e-9
        ) or not math.isclose(
            sampled_width_float, sampled_width, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                "sampling_rate must produce integer raymap dimensions. "
                f"Got {(height, width)} * {effective_sampling_rate} = "
                f"({sampled_height_float}, {sampled_width_float})."
            )
        if sampled_height <= 0 or sampled_width <= 0:
            raise ValueError(
                "sampling_rate produces an empty raymap. "
                f"Got {(sampled_height, sampled_width)}."
            )

    # Scale the intrinsics into the sampled raymap's pixel coordinate system.
    Ks = torch.stack(
        [
            Ks[..., 0, :] * effective_sampling_rate,
            Ks[..., 1, :] * effective_sampling_rate,
            Ks[..., 2, :],
        ],
        dim=-2,
    )  # [..., 3, 3]
    width = sampled_width
    height = sampled_height

    # Construct pixel coordinates
    x, y = torch.meshgrid(
        torch.arange(width, device=Ks.device, dtype=Ks.dtype),
        torch.arange(height, device=Ks.device, dtype=Ks.dtype),
        indexing="xy",
    )  # [H, W]

    coords = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)], dim=-1)  # [H, W, 3]
    # To camera coordinates [..., H, W, 3]
    dirs = torch.einsum("...ij,...hwj->...hwi", Ks.inverse(), coords)

    if distortion is not None:
        if distortion.shape[-1] != 4:
            raise ValueError(
                f"distortion must have shape (..., 4), got {distortion.shape}."
            )
        dist = distortion.reshape(-1, 4)
        dist_abs = dist.abs().max(dim=1).values
        dist_zero_mask = dist_abs <= 1e-8

        if torch.all(dist_zero_mask):
            pass
        else:
            fx = Ks[..., 0, 0].reshape(-1)
            fy = Ks[..., 1, 1].reshape(-1)
            cx = Ks[..., 0, 2].reshape(-1)
            cy = Ks[..., 1, 2].reshape(-1)

            if torch.all(~dist_zero_mask):
                dirs = fisheye_unproject_grid(
                    height=height,
                    width=width,
                    fx=fx,
                    fy=fy,
                    cx=cx,
                    cy=cy,
                    dist=dist,
                    dtype=Ks.dtype,
                    device=Ks.device,
                    pixel_center_offset=0.5,
                )
                dirs = dirs.reshape(*distortion.shape[:-1], height, width, 3)
            else:
                dirs_flat = dirs.reshape(dist.shape[0], height, width, 3)
                d_fisheye = fisheye_unproject_grid(
                    height=height,
                    width=width,
                    fx=fx[~dist_zero_mask],
                    fy=fy[~dist_zero_mask],
                    cx=cx[~dist_zero_mask],
                    cy=cy[~dist_zero_mask],
                    dist=dist[~dist_zero_mask],
                    dtype=Ks.dtype,
                    device=Ks.device,
                    pixel_center_offset=0.5,
                )
                d_fisheye = d_fisheye.to(dirs_flat.dtype)
                dirs_flat[~dist_zero_mask] = d_fisheye
                dirs = dirs_flat.reshape(*distortion.shape[:-1], height, width, 3)

    # To world coordinates [..., H, W, 3]
    dirs = torch.einsum("...ij,...hwj->...hwi", camtoworlds[..., :3, :3], dirs)
    dirs = F.normalize(dirs, p=2, dim=-1)

    # Camera origin in world coordinates [..., H, W, 3]
    origins = torch.broadcast_to(camtoworlds[..., None, None, :3, -1], dirs.shape)

    if include_ups:
        # Extract the up direction (second column)
        ups = torch.broadcast_to(camtoworlds[..., None, None, :3, 1], dirs.shape)
        ups = F.normalize(ups, p=2, dim=-1)
        return torch.cat([origins, dirs, ups], dim=-1)
    else:
        return torch.cat([origins, dirs], dim=-1)


def fisheye_unproject_grid(
    *,
    height: int,
    width: int,
    fx: torch.Tensor,  # [N]
    fy: torch.Tensor,  # [N]
    cx: torch.Tensor,  # [N]
    cy: torch.Tensor,  # [N]
    dist: torch.Tensor,  # [N, 4] (k1, k2, k3, k4)
    dtype: torch.dtype,
    device: torch.device,
    pixel_center_offset: float = 0.0,
) -> torch.Tensor:
    """Unproject pixel grid to camera rays using OpenCV fisheye model."""
    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    xx = xx.unsqueeze(0) + pixel_center_offset
    yy = yy.unsqueeze(0) + pixel_center_offset

    fx = fx[:, None, None]
    fy = fy[:, None, None]
    cx = cx[:, None, None]
    cy = cy[:, None, None]

    x_d = (xx - cx) / fx
    y_d = (yy - cy) / fy
    r_d = torch.sqrt(x_d * x_d + y_d * y_d)

    k1 = dist[:, 0].reshape(-1, 1, 1)
    k2 = dist[:, 1].reshape(-1, 1, 1)
    k3 = dist[:, 2].reshape(-1, 1, 1)
    k4 = dist[:, 3].reshape(-1, 1, 1)

    theta = r_d.clone()
    for _ in range(5):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        f = theta * (1 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - r_d
        fp = 1 + 3 * k1 * t2 + 5 * k2 * t4 + 7 * k3 * t6 + 9 * k4 * t8
        theta = theta - f / torch.clamp(fp, min=1e-6)

    r = torch.tan(theta)
    scale = torch.where(
        r_d > 1e-8, r / torch.clamp(r_d, min=1e-8), torch.ones_like(r_d)
    )
    x = x_d * scale
    y = y_d * scale

    dirs = torch.stack([x, y, torch.ones_like(x)], dim=-1)
    dirs = F.normalize(dirs, dim=-1, eps=1e-6)
    return dirs


def raymap_to_plucker(raymap: Tensor) -> Tensor:
    """Convert raymap to Plücker coordinates.

    Args:
        raymap: The raymap tensor with shape (..., H, W, 6).

    Returns:
        The Plücker coordinates tensor with shape (..., H, W, 3).
    """
    assert raymap.shape[-1] == 6, "Expected raymap to have shape (..., H, W, 6)."
    ray_origins, ray_directions = torch.split(raymap, [3, 3], dim=-1)
    # Normalize ray directions to unit vectors
    ray_directions = F.normalize(ray_directions, p=2, dim=-1)
    plucker_normal = torch.cross(ray_origins, ray_directions, dim=-1)
    return torch.cat([ray_directions, plucker_normal], dim=-1)


def timeit(repeats: int, f: Callable, *args, **kwargs) -> float:
    torch.cuda.reset_peak_memory_stats()
    mem_tic = torch.cuda.max_memory_allocated() / 1024**3

    for _ in range(5):  # warmup
        f(*args, **kwargs)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeats):
        results = f(*args, **kwargs)
    torch.cuda.synchronize()
    end = time.time()

    mem = torch.cuda.max_memory_allocated() / 1024**3 - mem_tic
    return (end - start) / repeats, mem, results
