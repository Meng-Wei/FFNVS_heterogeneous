"""Patch-local ray directions, independent of datasets and camera models."""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from .functional import patchify, unpatchify


def _project_to_tangent_plane(v: Tensor, z_axis: Tensor) -> Tensor:
    """Project v onto the tangent plane orthogonal to z_axis.

    Shapes:
      v: (..., 3)
      z_axis: (..., 3) assumed unit length (or close).
    """
    return v - (v * z_axis).sum(dim=-1, keepdim=True) * z_axis


def _pick_least_aligned_axis(z_axis: Tensor) -> Tensor:
    """Pick a deterministic global axis least aligned with z_axis (batch-safe).

    Returns a unit vector with the same leading batch dims as z_axis.
    """
    # z_axis: (..., 3)
    device, dtype = z_axis.device, z_axis.dtype
    axes = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )  # [3,3]
    # dots: (..., 3)
    dots = torch.einsum("...i,ji->...j", z_axis, axes).abs()
    idx = torch.argmin(dots, dim=-1)  # (...)
    return axes[idx]


def localray_normalize_dirs(
    dirs: Tensor,
    *,
    patch_size: int,
    enable_local_frame: bool = False,
) -> Tensor:
    """Express ray directions in a per-patch local frame.

    For each patch token, pick an anchor/base ray (patch center) and build an
    orthonormal frame whose +Z axis matches that anchor ray. When
    `enable_local_frame=True`, the remaining axes (+X/+Y) are derived from
    patch-internal ray variation (finite differences within the patch), so the
    roll is fixed by the patch geometry rather than a global "up" vector.

    Args:
        dirs: (..., H, W, 3) unit ray directions in camera coordinates.
        patch_size: Patch size used for tokenization (P).
        enable_local_frame: If True, build +X/+Y from patch-internal differences
            (explicit frame). If False, use legacy global-up-based frame.

    Returns:
        (..., H, W, 3) unit ray directions in the per-patch local frame.
    """
    if dirs.shape[-1] != 3:
        raise ValueError(f"Expected dirs (..., H, W, 3), got {tuple(dirs.shape)}.")
    if patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch_size}.")

    patches = patchify(dirs, patch_size)  # [..., N, P*P*3]
    patches = rearrange(patches, "... n (p c) -> ... n p c", c=3)  # [..., N, P*P, 3]

    # Base ray = patch center (for even P, use the top-left of the 2x2 center).
    base_xy = (patch_size - 1) // 2
    base_idx = int(base_xy * patch_size + base_xy)
    base = patches[..., base_idx, :]  # [..., N, 3]
    z_axis = F.normalize(base, dim=-1, eps=1e-6)  # [..., N, 3]

    if not enable_local_frame:
        # Legacy behavior: fix roll using a global reference axis.
        up = torch.tensor([0.0, 1.0, 0.0], device=dirs.device, dtype=dirs.dtype)
        up_alt = torch.tensor([1.0, 0.0, 0.0], device=dirs.device, dtype=dirs.dtype)
        dot_up = (z_axis * up).sum(-1).abs()
        up_vec = torch.where(dot_up[..., None] > 0.999, up_alt, up)

        x_axis = F.normalize(torch.cross(up_vec, z_axis, dim=-1), dim=-1, eps=1e-6)
        y_axis = torch.cross(z_axis, x_axis, dim=-1)
    else:
        # Explicit patch-local frame:
        # - +Z = anchor ray
        # - +X derived from horizontal finite difference within the patch, projected
        #   onto the tangent plane of +Z
        # - +Y by cross product to form a right-handed frame
        #
        # patches_grid: [..., N, P, P, 3]
        patches_grid = rearrange(
            patches, "... n (py px) c -> ... n py px c", py=patch_size, px=patch_size
        )
        ay = int(base_xy)
        ax = int(base_xy)

        # Robust centered finite differences around anchor indices, falling back
        # to forward/backward differences when at a boundary (e.g., P=1 or P=2).
        lx = max(ax - 1, 0)
        rx = min(ax + 1, patch_size - 1)
        uy = max(ay - 1, 0)
        dy = min(ay + 1, patch_size - 1)

        # tx/ty: [..., N, 3]
        tx = patches_grid[..., ay, rx, :] - patches_grid[..., ay, lx, :]
        ty = patches_grid[..., dy, ax, :] - patches_grid[..., uy, ax, :]

        # Project to tangent plane of z_axis so the tangent encodes local roll.
        tx_tan = _project_to_tangent_plane(tx, z_axis)
        ty_tan = _project_to_tangent_plane(ty, z_axis)

        eps = 1e-6
        tx_norm = torch.linalg.norm(tx_tan, dim=-1, keepdim=True)
        ty_norm = torch.linalg.norm(ty_tan, dim=-1, keepdim=True)
        tx_good = tx_norm > eps
        ty_good = ty_norm > eps

        # Primary: x from horizontal tangent.
        x_from_tx = tx_tan / tx_norm.clamp_min(eps)
        y_from_tx = torch.cross(z_axis, x_from_tx, dim=-1)
        y_from_tx = y_from_tx / torch.linalg.norm(
            y_from_tx, dim=-1, keepdim=True
        ).clamp_min(eps)
        x_from_tx = torch.cross(y_from_tx, z_axis, dim=-1)
        x_from_tx = x_from_tx / torch.linalg.norm(
            x_from_tx, dim=-1, keepdim=True
        ).clamp_min(eps)

        # Fallback 1: if horizontal tangent degenerates, use vertical tangent to
        # define +Y first, then recover +X.
        y_from_ty = ty_tan / ty_norm.clamp_min(eps)
        x_from_ty = torch.cross(y_from_ty, z_axis, dim=-1)  # ensures x×y = z
        x_from_ty = x_from_ty / torch.linalg.norm(
            x_from_ty, dim=-1, keepdim=True
        ).clamp_min(eps)
        y_from_ty = torch.cross(z_axis, x_from_ty, dim=-1)
        y_from_ty = y_from_ty / torch.linalg.norm(
            y_from_ty, dim=-1, keepdim=True
        ).clamp_min(eps)
        x_from_ty = torch.cross(y_from_ty, z_axis, dim=-1)
        x_from_ty = x_from_ty / torch.linalg.norm(
            x_from_ty, dim=-1, keepdim=True
        ).clamp_min(eps)

        # Fallback 2: if both patch-derived tangents degenerate (e.g., P=1),
        # use a deterministic global axis least aligned with z_axis.
        a = _pick_least_aligned_axis(z_axis)  # [..., N, 3]
        x_raw = _project_to_tangent_plane(a, z_axis)
        x_from_a = x_raw / torch.linalg.norm(x_raw, dim=-1, keepdim=True).clamp_min(eps)
        y_from_a = torch.cross(z_axis, x_from_a, dim=-1)
        y_from_a = y_from_a / torch.linalg.norm(
            y_from_a, dim=-1, keepdim=True
        ).clamp_min(eps)
        x_from_a = torch.cross(y_from_a, z_axis, dim=-1)
        x_from_a = x_from_a / torch.linalg.norm(
            x_from_a, dim=-1, keepdim=True
        ).clamp_min(eps)

        # Select per-patch basis (batch-safe); avoid NaNs by always normalizing
        # with clamped denominators.
        use_tx = tx_good
        use_ty = (~use_tx) & ty_good
        use_a = (~use_tx) & (~ty_good)

        x_axis = torch.where(
            use_tx, x_from_tx, torch.where(use_ty, x_from_ty, x_from_a)
        )
        y_axis = torch.where(
            use_tx, y_from_tx, torch.where(use_ty, y_from_ty, y_from_a)
        )

    # Rotation with rows = (x,y,z): local = R * camera.
    R = torch.stack([x_axis, y_axis, z_axis], dim=-2)  # [..., N, 3, 3]
    patches_local = torch.einsum(
        "...nij,...npj->...npi", R, patches
    )  # [..., N, P*P, 3]
    patches_local = F.normalize(patches_local, dim=-1, eps=1e-6)

    patches_local = rearrange(patches_local, "... n p c -> ... n (p c)")
    return unpatchify(
        patches_local,
        height=int(dirs.shape[-3]),
        width=int(dirs.shape[-2]),
        patch_size=patch_size,
    )
