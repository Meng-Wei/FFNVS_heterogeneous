# MIT License
#
# Copyright (c) Authors of
# "PRoPE: Projective Positional Encoding for Multiview Transformers"
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# How to use PRoPE attention for self-attention:
#
# 1. Easiest way (fast):
#    attn = PropeDotProductAttention(...)
#    o = attn(q, k, v, viewmats, Ks)
#
# 2. More flexible way (fast):
#    attn = PropeDotProductAttention(...)
#    attn._precompute_and_cache_apply_fns(viewmats, Ks)
#    q = attn._apply_to_q(q)
#    k = attn._apply_to_k(k)
#    v = attn._apply_to_v(v)
#    o = F.scaled_dot_product_attention(q, k, v, **kwargs)
#    o = attn._apply_to_o(o)
#
# 3. The most flexible way (but slower because repeated computation of RoPE coefficients):
#    o = prope_dot_product_attention(q, k, v, ...)
#
# How to use PRoPE attention for cross-attention:
#
#    attn_src = PropeDotProductAttention(...)
#    attn_tgt = PropeDotProductAttention(...)
#    attn_src._precompute_and_cache_apply_fns(viewmats_src, Ks_src)
#    attn_tgt._precompute_and_cache_apply_fns(viewmats_tgt, Ks_tgt)
#    q_src = attn_src._apply_to_q(q_src)
#    k_tgt = attn_tgt._apply_to_k(k_tgt)
#    v_tgt = attn_tgt._apply_to_v(v_tgt)
#    o_src = F.scaled_dot_product_attention(q_src, k_tgt, v_tgt, **kwargs)
#    o_src = attn_src._apply_to_o(o_src)

from functools import partial
import math
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F


class PropeDotProductAttention(torch.nn.Module):
    """PRoPE with optional per-token, per-batch angular RoPE positions."""

    def __init__(
        self,
        head_dim,
        patches_x,
        patches_y,
        image_width,
        image_height,
        freq_base=100.0,
        freq_scale=1.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height
        self.freq_base = float(freq_base)
        self.freq_scale = float(freq_scale)
        for axis, positions in (
            ("x", torch.arange(patches_x).repeat(patches_y)),
            ("y", torch.arange(patches_y).repeat_interleave(patches_x)),
        ):
            coeffs = _rope_precompute_coeffs(
                positions, freq_base, freq_scale, head_dim // 4
            )
            for index, value in enumerate(coeffs):
                self.register_buffer(f"coeffs_{axis}_{index}", value, persistent=False)

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        state_dict = state_dict.copy()
        for name in ("coeffs_x_0", "coeffs_x_1", "coeffs_y_0", "coeffs_y_1"):
            state_dict.pop(name, None)
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def _geometry_kwargs(self):
        return dict(
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=self.image_width,
            image_height=self.image_height,
            rope_freq_base=self.freq_base,
            rope_freq_scale=self.freq_scale,
            rope_freq_base2=self.freq_base,
            rope_freq_scale2=self.freq_scale,
        )

    def forward(
        self,
        q,
        k,
        v,
        viewmats,
        Ks,
        *,
        token_positions_x=None,
        token_positions_y=None,
        token_positions_x2=None,
        token_positions_y2=None,
        rope_freq_base=None,
        rope_freq_scale=None,
        angular_rope_apply_vo=True,
        **kwargs,
    ):
        options = self._geometry_kwargs()
        if rope_freq_base is not None:
            options["rope_freq_base"] = rope_freq_base
        if rope_freq_scale is not None:
            options["rope_freq_scale"] = rope_freq_scale
        if (
            all(
                p is None
                for p in (
                    token_positions_x,
                    token_positions_y,
                    token_positions_x2,
                    token_positions_y2,
                )
            )
            and rope_freq_base is None
            and rope_freq_scale is None
        ):
            options["coeffs_x"] = (self.coeffs_x_0, self.coeffs_x_1)
            options["coeffs_y"] = (self.coeffs_y_0, self.coeffs_y_1)
        options.update(kwargs)
        return prope_dot_product_attention(
            q,
            k,
            v,
            viewmats=viewmats,
            Ks=Ks,
            token_positions_x=token_positions_x,
            token_positions_y=token_positions_y,
            token_positions_x2=token_positions_x2,
            token_positions_y2=token_positions_y2,
            angular_rope_apply_vo=angular_rope_apply_vo,
            **options,
        )

    def _precompute_and_cache_apply_fns(self, viewmats, Ks, *, seqlen=None, **kwargs):
        """Cache transforms; set seqlen for per-token matrices with length-one positions."""
        positions = kwargs.get("token_positions_x")
        inferred_seqlen = (
            positions.shape[-1]
            if positions is not None and positions.shape[-1] > 1
            else viewmats.shape[1] * self.patches_x * self.patches_y
        )
        self._cached_seqlen = inferred_seqlen if seqlen is None else seqlen
        options = self._geometry_kwargs()
        options.update(kwargs)
        self._cached_shared_kv = not (
            positions is not None and not kwargs.get("angular_rope_apply_vo", True)
        )
        self.apply_fn_q, self.apply_fn_k, self.apply_fn_v, self.apply_fn_o = (
            _prepare_positioned_apply_fns(
                self.head_dim,
                viewmats,
                Ks,
                self._cached_seqlen,
                **options,
            )
        )
        # Preserve the legacy shared K/V callable only when the transforms agree.
        self.apply_fn_kv = self.apply_fn_k if self._cached_shared_kv else None

    def _apply_cached(self, tensor, fn):
        if tensor.shape[-2:] != (self._cached_seqlen, self.head_dim):
            raise ValueError("Tensor does not match the cached geometry.")
        return fn(tensor)

    def _apply_to_q(self, q):
        return self._apply_cached(q, self.apply_fn_q)

    def _apply_to_kv(self, kv):
        if not self._cached_shared_kv:
            raise ValueError(
                "With angular_rope_apply_vo=False, use _apply_to_k and _apply_to_v separately."
            )
        return self._apply_cached(kv, self.apply_fn_kv)

    def _apply_to_k(self, k):
        return self._apply_cached(k, self.apply_fn_k)

    def _apply_to_v(self, v):
        return self._apply_cached(v, self.apply_fn_v)

    def _apply_to_o(self, o):
        return self._apply_cached(o, self.apply_fn_o)


def prope_dot_product_attention(
    q,
    k,
    v,
    *,
    viewmats,
    Ks,
    patches_x,
    patches_y,
    image_width,
    image_height,
    coeffs_x=None,
    coeffs_y=None,
    token_positions_x=None,
    token_positions_y=None,
    token_positions_x2=None,
    token_positions_y2=None,
    rope_freq_base=100.0,
    rope_freq_scale=1.0,
    rope_freq_base2=100.0,
    rope_freq_scale2=1.0,
    dual2d_rope=False,
    split_head=False,
    Ks_normalized=False,
    angular_rope_apply_vo=True,
    **kwargs,
):
    """Self-attention with PRoPE and optional ray-induced angular positions.

    Positions are [S] or [B,S] (a single position may broadcast to all tokens).
    Matrices may be per-view for equal patch grids, or per-token [B,S,4,4]
    for mixed grids. Without positions, the original image-grid RoPE is used.
    ``x2/y2`` provide circular axes, or raw-grid axes with ``dual2d_rope``.
    ``angular_rope_apply_vo=False`` leaves the angular V/O subspaces unchanged;
    Q/K, projective geometry, and secondary raw-grid axes in dual mode are retained.
    Remaining keyword arguments are passed to PyTorch SDPA.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k and v must have the same [B,H,S,D] shape.")
    batch, heads, seqlen, head_dim = q.shape
    if viewmats.shape[0] != batch or viewmats.shape[-2:] != (4, 4):
        raise ValueError("Expected viewmats with shape [B,V,4,4] or [B,S,4,4].")
    if Ks is not None and Ks.shape != (*viewmats.shape[:2], 3, 3):
        raise ValueError("Intrinsics must match the view or token matrices.")
    if (
        token_positions_x is None
        and seqlen != viewmats.shape[1] * patches_x * patches_y
    ):
        raise ValueError("Provide token positions for a nonuniform token layout.")
    if split_head and heads % 2:
        raise ValueError("split_head requires an even number of attention heads.")
    apply_q, apply_k, apply_v, apply_o = _prepare_positioned_apply_fns(
        head_dim,
        viewmats,
        Ks,
        seqlen,
        patches_x=patches_x,
        patches_y=patches_y,
        image_width=image_width,
        image_height=image_height,
        coeffs_x=coeffs_x,
        coeffs_y=coeffs_y,
        token_positions_x=token_positions_x,
        token_positions_y=token_positions_y,
        token_positions_x2=token_positions_x2,
        token_positions_y2=token_positions_y2,
        rope_freq_base=rope_freq_base,
        rope_freq_scale=rope_freq_scale,
        rope_freq_base2=rope_freq_base2,
        rope_freq_scale2=rope_freq_scale2,
        dual2d_rope=dual2d_rope,
        split_head=split_head,
        Ks_normalized=Ks_normalized,
        angular_rope_apply_vo=angular_rope_apply_vo,
    )
    return apply_o(
        F.scaled_dot_product_attention(apply_q(q), apply_k(k), apply_v(v), **kwargs)
    )


def _prepare_positioned_apply_fns(
    head_dim,
    viewmats,
    Ks,
    seqlen,
    *,
    patches_x,
    patches_y,
    image_width,
    image_height,
    coeffs_x=None,
    coeffs_y=None,
    token_positions_x=None,
    token_positions_y=None,
    token_positions_x2=None,
    token_positions_y2=None,
    rope_freq_base=100.0,
    rope_freq_scale=1.0,
    rope_freq_base2=None,
    rope_freq_scale2=None,
    dual2d_rope=False,
    split_head=False,
    Ks_normalized=False,
    angular_rope_apply_vo=True,
):
    axes = (
        token_positions_x,
        token_positions_y,
        token_positions_x2,
        token_positions_y2,
    )
    if (axes[0] is None) != (axes[1] is None) or (axes[2] is None) != (axes[3] is None):
        raise ValueError("Each pair of token position axes must be provided together.")
    second_axes = axes[2] is not None
    if second_axes and axes[0] is None:
        raise ValueError("Secondary axes require primary token positions.")
    if dual2d_rope and not second_axes:
        raise ValueError("dual2d_rope requires secondary raw-grid axes.")
    if split_head and not dual2d_rope:
        raise ValueError("split_head requires dual2d_rope=True.")
    for positions in axes:
        if positions is None:
            continue
        if positions.ndim not in (1, 2) or positions.shape[-1] not in (1, seqlen):
            raise ValueError("Positions must have shape [S] or [B,S], or length 1.")
        if positions.ndim == 2 and positions.shape[0] not in (1, viewmats.shape[0]):
            raise ValueError(
                "Position batch dimension must be 1 or match the input batch."
            )
        if positions.shape != axes[0].shape:
            raise ValueError("All token position axes must have the same shape.")
    for freq in (rope_freq_base, rope_freq_scale, rope_freq_base2, rope_freq_scale2):
        if freq is not None and (not math.isfinite(float(freq)) or float(freq) <= 0):
            raise ValueError("RoPE frequencies must be finite and positive.")
    coeffs_x2 = coeffs_y2 = None
    if axes[0] is not None:
        feat_dim = head_dim // (4 if split_head or not second_axes else 8)
        if head_dim % (8 if split_head or not second_axes else 16):
            raise ValueError(
                "Head dimension is incompatible with the selected RoPE axes."
            )
        coeffs_x = _rope_precompute_coeffs(
            axes[0], rope_freq_base, rope_freq_scale, feat_dim
        )
        coeffs_y = _rope_precompute_coeffs(
            axes[1], rope_freq_base, rope_freq_scale, feat_dim
        )
        if second_axes:
            base2 = (
                rope_freq_base
                if not dual2d_rope or rope_freq_base2 is None
                else rope_freq_base2
            )
            scale2 = (
                rope_freq_scale
                if not dual2d_rope or rope_freq_scale2 is None
                else rope_freq_scale2
            )
            coeffs_x2 = _rope_precompute_coeffs(axes[2], base2, scale2, feat_dim)
            coeffs_y2 = _rope_precompute_coeffs(axes[3], base2, scale2, feat_dim)
    options = dict(
        head_dim=head_dim,
        viewmats=viewmats,
        Ks=Ks,
        Ks_normalized=Ks_normalized,
        patches_x=patches_x,
        patches_y=patches_y,
        image_width=image_width,
        image_height=image_height,
        seqlen=seqlen,
        cameras=viewmats.shape[1],
        coeffs_x=coeffs_x,
        coeffs_y=coeffs_y,
        rope_freq_base=rope_freq_base,
        rope_freq_scale=rope_freq_scale,
        # Cached/raw-grid coordinates without explicit positions keep upstream behavior.
        rope_apply_vo=angular_rope_apply_vo or token_positions_x is None,
        rope_apply_vo2=True if dual2d_rope else angular_rope_apply_vo,
    )
    if not split_head:
        return _prepare_apply_fns(**options, coeffs_x2=coeffs_x2, coeffs_y2=coeffs_y2)
    primary = _prepare_apply_fns(**options)
    options.update(coeffs_x=coeffs_x2, coeffs_y=coeffs_y2, rope_apply_vo=True)
    secondary = _prepare_apply_fns(**options)

    def apply_split(tensor, first, second):
        if tensor.shape[1] % 2:
            raise ValueError("split_head requires an even number of attention heads.")
        middle = tensor.shape[1] // 2
        return torch.cat([first(tensor[:, :middle]), second(tensor[:, middle:])], dim=1)

    return tuple(
        partial(apply_split, first=a, second=b) for a, b in zip(primary, secondary)
    )


def _prepare_apply_fns(
    head_dim: int,  # Q/K/V will have this last dimension
    viewmats: torch.Tensor,  # (batch, cameras, 4, 4)
    Ks: Optional[torch.Tensor],  # (batch, cameras, 3, 3)
    Ks_normalized: bool,
    patches_x: int,  # How many patches wide is each image?
    patches_y: int,  # How many patches tall is each image?
    image_width: int,  # Width of the image. Used to normalize intrinsics.
    image_height: int,  # Height of the image. Used to normalize intrinsics.
    seqlen: int,  # Sequence length.
    cameras: int,  # Number of cameras in the sequence.
    coeffs_x: Optional[torch.Tensor] = None,
    coeffs_y: Optional[torch.Tensor] = None,
    coeffs_x2: Optional[torch.Tensor] = None,
    coeffs_y2: Optional[torch.Tensor] = None,
    rope_freq_base: float = 10.0,
    rope_freq_scale: float = 1.0,
    rope_apply_vo: bool = True,
    rope_apply_vo2: bool = True,
) -> Tuple[
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
    Callable[[torch.Tensor], torch.Tensor],
]:
    """Prepare transforms for PRoPE-style positional encoding."""
    device = viewmats.device
    batch, view_count, _, _ = viewmats.shape

    # Normalize camera intrinsics.
    if Ks is not None:
        if Ks_normalized:
            Ks_norm = Ks
        else:
            Ks_norm = torch.zeros_like(Ks)
            Ks_norm[..., 0, 0] = Ks[..., 0, 0] / image_width
            Ks_norm[..., 1, 1] = Ks[..., 1, 1] / image_height
            Ks_norm[..., 0, 2] = Ks[..., 0, 2] / image_width - 0.5
            Ks_norm[..., 1, 2] = Ks[..., 1, 2] / image_height - 0.5
            Ks_norm[..., 2, 2] = 1.0
            del Ks

        # Compute the camera projection matrices we use in PRoPE.
        # - K is an `image<-camera` transform.
        # - viewmats is a `camera<-world` transform.
        # - P = lift(K) @ viewmats is an `image<-world` transform.
        P = torch.einsum("...ij,...jk->...ik", _lift_K(Ks_norm), viewmats)
        P_T = P.transpose(-1, -2)
        P_inv = torch.einsum(
            "...ij,...jk->...ik",
            _invert_SE3(viewmats),
            _lift_K(_invert_K(Ks_norm)),
        )

    else:
        # GTA formula. P is `camera<-world` transform.
        P = viewmats
        P_T = P.transpose(-1, -2)
        P_inv = _invert_SE3(viewmats)

    assert P.shape == P_inv.shape == (batch, view_count, 4, 4)

    # Precompute cos/sin terms for RoPE. We use tiles/repeats for 'row-major'
    # broadcasting.
    freq_base = float(rope_freq_base)
    freq_scale = float(rope_freq_scale)
    if coeffs_x is None:
        coeffs_x = _rope_precompute_coeffs(
            torch.tile(torch.arange(patches_x, device=device), (patches_y * cameras,)),
            freq_base=freq_base,
            freq_scale=freq_scale,
            feat_dim=head_dim // 4,
        )
    if coeffs_y is None:
        coeffs_y = _rope_precompute_coeffs(
            torch.tile(
                torch.repeat_interleave(
                    torch.arange(patches_y, device=device), patches_x
                ),
                (cameras,),
            ),
            freq_base=freq_base,
            freq_scale=freq_scale,
            feat_dim=head_dim // 4,
        )

    # Block-diagonal transforms to the inputs and outputs of the attention operator.
    if head_dim % 8 != 0:
        raise ValueError(
            f"PRoPE head_dim must be divisible by 8 (projection uses 4x4 blocks; "
            f"RoPE blocks require even size). Got head_dim={head_dim}."
        )

    rope_coeffs = [coeffs_x, coeffs_y]
    circular_2d_rope = coeffs_x2 is not None or coeffs_y2 is not None
    if (coeffs_x2 is None) != (coeffs_y2 is None):
        raise ValueError("coeffs_x2 and coeffs_y2 must be provided together.")
    if circular_2d_rope:
        rope_coeffs.extend([coeffs_x2, coeffs_y2])

    rope_axes = len(rope_coeffs)
    if rope_axes not in (2, 4):
        raise ValueError(f"Invalid number of RoPE axes: {rope_axes}.")

    if circular_2d_rope and head_dim % 16 != 0:
        raise ValueError(
            "circular2DRoPE requires head_dim divisible by 16. "
            f"Got head_dim={head_dim}."
        )

    proj_dim = head_dim // 2
    rope_dim_total = head_dim - proj_dim
    if rope_dim_total % rope_axes != 0:
        raise ValueError(
            "RoPE dim must be divisible by number of axes. "
            f"Got head_dim={head_dim}, rope_dim_total={rope_dim_total}, rope_axes={rope_axes}."
        )
    rope_block_dim = rope_dim_total // rope_axes
    if rope_block_dim % 2 != 0:
        raise ValueError(
            "Each RoPE block dim must be even. "
            f"Got rope_block_dim={rope_block_dim} (head_dim={head_dim}, rope_axes={rope_axes})."
        )

    if any(c is None for c in rope_coeffs):
        raise ValueError("All coeffs for requested RoPE axes must be provided.")

    transforms_q = [(partial(_apply_tiled_projmat, matrix=P_T), proj_dim)]
    transforms_k = [(partial(_apply_tiled_projmat, matrix=P_inv), proj_dim)]
    transforms_v = [(partial(_apply_tiled_projmat, matrix=P_inv), proj_dim)]
    transforms_o = [(partial(_apply_tiled_projmat, matrix=P), proj_dim)]
    vo_axes = [rope_apply_vo, rope_apply_vo]
    if circular_2d_rope:
        vo_axes.extend([rope_apply_vo2, rope_apply_vo2])
    for coeffs, apply_vo in zip(rope_coeffs, vo_axes):
        transforms_q.append(
            (partial(_rope_apply_coeffs, coeffs=coeffs), rope_block_dim)
        )
        transforms_k.append(
            (partial(_rope_apply_coeffs, coeffs=coeffs), rope_block_dim)
        )
        transforms_v.append(
            (
                partial(_rope_apply_coeffs, coeffs=coeffs) if apply_vo else _identity,
                rope_block_dim,
            )
        )
        transforms_o.append(
            (
                (
                    partial(_rope_apply_coeffs, coeffs=coeffs, inverse=True)
                    if apply_vo
                    else _identity
                ),
                rope_block_dim,
            )
        )

    apply_fn_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_fn_k = partial(_apply_block_diagonal, func_size_pairs=transforms_k)
    apply_fn_v = partial(_apply_block_diagonal, func_size_pairs=transforms_v)
    apply_fn_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)
    return apply_fn_q, apply_fn_k, apply_fn_v, apply_fn_o


def _identity(feats: torch.Tensor) -> torch.Tensor:
    return feats


def _apply_tiled_projmat(
    feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    matrix: torch.Tensor,  # (batch, cameras, D, D) or (batch, seqlen, D, D)
) -> torch.Tensor:
    """Apply projection matrix to features."""
    # - seqlen => (cameras, patches_x * patches_y)
    # - feat_dim => (feat_dim // 4, 4)
    batch, num_heads, seqlen, feat_dim = feats.shape
    D = matrix.shape[-1]
    assert feat_dim % D == 0, f"feat_dim={feat_dim} must be divisible by D={D}"

    if matrix.shape[1] == seqlen:
        # Per-ray projection: matrix shape [B, seqlen, D, D]
        feats_ = feats.view(batch, num_heads, seqlen, feat_dim // D, D)
        out = torch.einsum("btij,bntpj->bntpi", matrix, feats_)
        return out.reshape(feats.shape)

    # Per-camera projection (original implementation)
    cameras = matrix.shape[1]
    assert seqlen > cameras and seqlen % cameras == 0
    assert matrix.shape == (batch, cameras, D, D)
    return torch.einsum(
        "bcij,bncpkj->bncpki",
        matrix,
        feats.reshape((batch, num_heads, cameras, -1, feat_dim // D, D)),
    ).reshape(feats.shape)


def _rope_precompute_coeffs(
    positions: torch.Tensor,  # (seqlen,) or (batch, seqlen)
    freq_base: float,
    freq_scale: float,
    feat_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE coefficients."""
    if positions.ndim not in (1, 2):
        raise ValueError(
            f"positions must have shape (seqlen,) or (batch, seqlen), got {tuple(positions.shape)}."
        )
    assert feat_dim % 2 == 0
    num_freqs = feat_dim // 2
    freqs = freq_scale * (
        freq_base
        ** (
            -torch.arange(num_freqs, device=positions.device)[None, None, None, :]
            / num_freqs
        )
    )
    if positions.ndim == 1:
        angles = positions[None, None, :, None] * freqs
        # Shape should be: `(batch, num_heads, seqlen, num_freqs)`; we're
        # broadcasting across `batch` and `num_heads`.
        assert angles.shape == (1, 1, positions.shape[0], num_freqs)
    else:
        angles = positions[:, None, :, None] * freqs
        assert angles.shape == (positions.shape[0], 1, positions.shape[1], num_freqs)
    return torch.cos(angles), torch.sin(angles)


def _rope_apply_coeffs(
    feats: torch.Tensor,  # (batch, num_heads, seqlen, feat_dim)
    coeffs: Tuple[torch.Tensor, torch.Tensor],
    inverse: bool = False,
) -> torch.Tensor:
    """Apply RoPE coefficients to features. We adopt a 'split' ordering
    convention. (in contrast to 'interleaved')"""
    cos, sin = coeffs
    # We allow (cos, sin) to be either with shape (1, 1, seqlen, feat_dim // 2),
    # or (1, 1, seqlen_per_image, feat_dim // 2) and we repeat it to
    # match the shape of feats.
    if cos.shape[2] != feats.shape[2]:
        n_repeats = feats.shape[2] // cos.shape[2]
        cos = cos.repeat(1, 1, n_repeats, 1)
        sin = sin.repeat(1, 1, n_repeats, 1)
    assert len(feats.shape) == len(cos.shape) == len(sin.shape) == 4
    assert cos.shape[-1] == sin.shape[-1] == feats.shape[-1] // 2
    x_in = feats[..., : feats.shape[-1] // 2]
    y_in = feats[..., feats.shape[-1] // 2 :]
    return torch.cat(
        (
            [cos * x_in + sin * y_in, -sin * x_in + cos * y_in]
            if not inverse
            else [cos * x_in - sin * y_in, sin * x_in + cos * y_in]
        ),
        dim=-1,
    )


def _apply_block_diagonal(
    feats: torch.Tensor,  # (..., dim)
    func_size_pairs: List[Tuple[Callable[[torch.Tensor], torch.Tensor], int]],
) -> torch.Tensor:
    """Apply a block-diagonal function to an input array.

    Each function is specified as a tuple with form:

        ((Tensor) -> Tensor, int)

    Where the integer is the size of the input to the function.
    """
    funcs, block_sizes = zip(*func_size_pairs)
    assert feats.shape[-1] == sum(block_sizes)
    x_blocks = torch.split(feats, block_sizes, dim=-1)
    out = torch.cat(
        [f(x_block) for f, x_block in zip(funcs, x_blocks)],
        dim=-1,
    )
    assert out.shape == feats.shape, "Input/output shapes should match."
    return out


def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_K(Ks: torch.Tensor) -> torch.Tensor:
    """Lift 3x3 matrices to homogeneous 4x4 matrices."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros(Ks.shape[:-2] + (4, 4), device=Ks.device)
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    return out


def _invert_K(Ks: torch.Tensor) -> torch.Tensor:
    """Invert 3x3 intrinsics matrices. Assumes no skew."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros_like(Ks)
    out[..., 0, 0] = 1.0 / Ks[..., 0, 0]
    out[..., 1, 1] = 1.0 / Ks[..., 1, 1]
    out[..., 0, 2] = -Ks[..., 0, 2] / Ks[..., 0, 0]
    out[..., 1, 2] = -Ks[..., 1, 2] / Ks[..., 1, 1]
    out[..., 2, 2] = 1.0
    return out
