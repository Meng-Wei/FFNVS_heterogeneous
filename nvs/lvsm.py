"""
Implementation of https://arxiv.org/abs/2410.17242
"""

from dataclasses import dataclass, field
import math
from typing import List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import Tensor

from prope.torch import PropeDotProductAttention
from prope.utils.functional import (
    Camera,
    camera_to_raymap,
    patchify,
    raymap_to_plucker,
    unpatchify,
)
from prope.utils.transformer import (
    TransformerEncoderConfig,
    TransformerEncoderLayerConfig,
)
from prope.utils.raymap import (
    _scaled_ray_dimension,
    _validate_raymap_sampling_rate,
    create_rays,
)
from prope.utils.projection_rope import patch_ray_directions, projection_rope_positions
from prope.utils.ucpe import build_ucpe_raymats, build_ucpe_raymats_from_raymap


@dataclass
class LVSMDecoderOnlyModelConfig:

    ref_views: int
    tar_views: int = 1

    encoder: TransformerEncoderConfig = field(
        default_factory=lambda: TransformerEncoderConfig(
            layer=TransformerEncoderLayerConfig(
                d_model=768,
                nhead=16,
                dim_feedforward=3072,
                dropout=0.0,
                activation=F.relu,
                layer_norm_eps=1e-5,
                batch_first=True,
                norm_first=True,
                bias=False,
                elementwise_affine=True,
                norm_type="layer_norm",
                modulation_activation=None,
                qk_norm=False,
            ),
            num_layers=6,
            input_norm=True,
            output_norm=True,
            checkpointing=False,
        ),
    )

    img_shape: Tuple[int, ...] = (256, 256, 3)
    cam_shape: Tuple[int, ...] = (256, 256, 6)
    patch_size: int = 8

    # How the input rays are encoded.
    ray_encoding: Literal[
        "plucker", "camray", "localray", "camray_localray", "none", "raymap"
    ] = "plucker"
    enable_local_frame: bool = False
    # Samples per image pixel along each axis; the RGB token grid is unchanged.
    raymap_sampling_rate: float = 1.0

    pos_enc: Literal["prope", "gta", "ucpe", "none"] = "prope"
    spherical2d_rope: bool = False
    spherical2d_rope_freq_base: float = 100.0
    spherical2d_rope_freq_scale: Optional[float] = 5.0
    # Apply angular RoPE to V and invert it on O; False keeps angular RoPE on Q/K only.
    angular_rope_apply_vo: bool = True
    circular2d_rope: bool = False
    circular2d_rope_freq_base: float = 100.0
    circular2d_rope_freq_scale: Optional[float] = 20.0
    dual2d_rope: bool = False
    split_head: bool = False
    disable2d_rope: bool = False
    # Select each patch's top-left ray instead of its center for angular positions.
    rope_sample_top_left: bool = False


class LVSMDecoderOnlyModel(nn.Module):
    def __init__(self, config: LVSMDecoderOnlyModelConfig):
        super().__init__()
        self.config = config

        self.attention = PropeDotProductAttention(
            head_dim=config.encoder.layer.d_model // config.encoder.layer.nhead,
            patches_x=config.img_shape[1] // config.patch_size,
            patches_y=config.img_shape[0] // config.patch_size,
            image_width=config.img_shape[1],
            image_height=config.img_shape[0],
        )

        assert (
            config.cam_shape[:2] == config.img_shape[:2]
        ), f"{config.cam_shape[:2]} != {config.img_shape[:2]}"
        self.raymap_sampling_rate = _validate_raymap_sampling_rate(
            config.raymap_sampling_rate
        )
        self.ray_patch_size = _scaled_ray_dimension(
            config.patch_size, self.raymap_sampling_rate, name="ray patch size"
        )
        for axis in config.cam_shape[:2]:
            _scaled_ray_dimension(
                axis, self.raymap_sampling_rate, name="configured raymap dimension"
            )
        if config.ray_encoding == "none" and self.raymap_sampling_rate != 1.0:
            raise ValueError("ray_encoding='none' requires raymap_sampling_rate=1.0.")

        if config.ray_encoding == "none":
            shared_rays = torch.randn(config.cam_shape)
            self.shared_rays = nn.Parameter(shared_rays, requires_grad=False)

        # query tokenizer encodes tar_cam
        self.query_tokenizer = nn.Linear(
            config.cam_shape[-1] * self.ray_patch_size**2,
            config.encoder.layer.d_model,
            bias=config.encoder.layer.bias,
        )
        # input tokenizer encodes ref_img and ref_cam
        self.input_tokenizer = nn.Linear(
            (
                config.img_shape[-1] * config.patch_size**2
                + config.cam_shape[-1] * self.ray_patch_size**2
            ),
            config.encoder.layer.d_model,
            bias=config.encoder.layer.bias,
        )

        self.encoder = self.config.encoder.setup()

        self.output_layer = nn.Linear(
            config.encoder.layer.d_model,
            config.img_shape[-1] * config.patch_size**2,
            bias=config.encoder.layer.bias,
        )
        self.init_weights()

    def init_weights(self):
        for idx, layer in enumerate(self.encoder.layers):
            layer.apply(self.init_layer_weights(idx))

    def init_layer_weights(self, idx):
        # LVMS Paper A.1:
        # "We initialize the model weights with a normal distribution of zero-mean
        # and standard deviation of 0.02/(2 * (idx+ 1)) ** 0.5, where idx means
        # transform layer index."
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.02 / (2 * (idx + 1)) ** 0.5)

        return _init_weights

    def create_rays(
        self, cams: Camera, *, raymap_override: Optional[Tensor] = None
    ) -> Tensor:
        """Convert cameras to raymaps.

        Returns:
            rays: [B, V, H, W, C]
        """
        return create_rays(
            cams=cams,
            ray_encoding=self.config.ray_encoding,
            img_shape=self.config.img_shape,
            cam_shape=self.config.cam_shape,
            patch_size=self.config.patch_size,
            shared_rays=getattr(self, "shared_rays", None),
            raymap_override=raymap_override,
            enable_local_frame=self.config.enable_local_frame,
            sampling_rate=self.raymap_sampling_rate,
        )

    def forward(
        self,
        ref_imgs: Tensor,
        ref_cams: Camera,
        tar_cams: Camera,
        *,
        ref_raymap_cam: Optional[Tensor] = None,
        tar_raymap_cam: Optional[Tensor] = None,
    ) -> Tensor:
        # ref_imgs: [B, V1, H, W, C]
        # tar_imgs: [B, V2, H, W, C]
        batch_size, v2 = tar_cams.camtoworld.shape[:2]
        config = self.config
        if tuple(ref_imgs.shape[-3:-1]) != (ref_cams.height, ref_cams.width):
            raise ValueError(
                "Reference image dimensions must match the camera dimensions."
            )

        # Create rays.
        # ref_rays: [B, V1, H, W, C]
        # tar_rays: [B, V2, H, W, C]
        ref_rays = self.create_rays(ref_cams, raymap_override=ref_raymap_cam)
        tar_rays = self.create_rays(tar_cams, raymap_override=tar_raymap_cam)

        # ref_imgs: [B, V1, N1, DIM1]
        ref_imgs = patchify(ref_imgs, config.patch_size)
        # ref_rays: [B, V1, N2, DIM2]
        ref_rays = patchify(ref_rays, self.ray_patch_size)
        # tar_rays: [B, V2, N2, DIM2]
        tar_rays = patchify(tar_rays, self.ray_patch_size)

        # Tokenize into
        # x: [B*V2, V1*N1, DIM1]
        # q: [B*V2, N2, DIM2]
        x = self.input_tokenizer(torch.cat([ref_imgs, ref_rays], dim=-1))
        x = repeat(x, "b v1 n d -> (b v2) (v1 n) d", v2=v2)
        q = self.query_tokenizer(tar_rays)
        q = rearrange(q, "b v2 n d -> (b v2) n d")
        q_tokens = q.shape[1]

        ref_px = int(ref_cams.width) // config.patch_size
        ref_py = int(ref_cams.height) // config.patch_size
        tar_px = int(tar_cams.width) // config.patch_size
        tar_py = int(tar_cams.height) // config.patch_size
        v1 = ref_cams.camtoworld.shape[1]
        use_token_layout = (ref_px, ref_py) != (tar_px, tar_py) or (ref_px, ref_py) != (
            self.attention.patches_x,
            self.attention.patches_y,
        )
        rope_options = {}

        def raw_positions():
            xs = torch.cat(
                [
                    torch.arange(ref_px, device=x.device).repeat(ref_py * v1),
                    torch.arange(tar_px, device=x.device).repeat(tar_py),
                ]
            ).to(torch.float32)
            ys = torch.cat(
                [
                    torch.arange(ref_py, device=x.device)
                    .repeat_interleave(ref_px)
                    .repeat(v1),
                    torch.arange(tar_py, device=x.device).repeat_interleave(tar_px),
                ]
            ).to(torch.float32)
            return xs, ys

        if config.split_head and not config.dual2d_rope:
            raise ValueError("split_head=True requires dual2d_rope=True.")
        if config.dual2d_rope and config.circular2d_rope:
            raise ValueError("dual2d_rope and circular2d_rope are incompatible.")
        if config.disable2d_rope:
            zeros = torch.zeros(x.shape[1] + q_tokens, device=x.device)
            rope_options.update(token_positions_x=zeros, token_positions_y=zeros)
        elif config.spherical2d_rope or config.circular2d_rope or config.dual2d_rope:
            mode = "circular" if config.circular2d_rope else "spherical"
            ref_axes = projection_rope_positions(
                patch_ray_directions(
                    ref_cams,
                    patch_size=config.patch_size,
                    raymap_cam=ref_raymap_cam,
                    sample_top_left=config.rope_sample_top_left,
                ),
                mode=mode,
            )
            tar_axes = projection_rope_positions(
                patch_ray_directions(
                    tar_cams,
                    patch_size=config.patch_size,
                    raymap_cam=tar_raymap_cam,
                    sample_top_left=config.rope_sample_top_left,
                ),
                mode=mode,
            )
            axes = [
                torch.cat(
                    [
                        repeat(ref, "b v h w -> (b t) (v h w)", t=v2),
                        rearrange(tar, "b t h w -> (b t) (h w)"),
                    ],
                    dim=-1,
                )
                for ref, tar in zip(ref_axes, tar_axes)
            ]
            names = (
                "token_positions_x",
                "token_positions_y",
                "token_positions_x2",
                "token_positions_y2",
            )
            rope_options.update(zip(names, axes))
            if config.circular2d_rope:
                base = config.circular2d_rope_freq_base
                scale = config.circular2d_rope_freq_scale
                fallback_scale = (
                    max(self.attention.patches_x, self.attention.patches_y) / 2.0
                )
            else:
                base = config.spherical2d_rope_freq_base
                scale = config.spherical2d_rope_freq_scale
                fallback_scale = max(
                    self.attention.patches_x, self.attention.patches_y
                ) / (2.0 * math.pi)
            rope_options.update(
                rope_freq_base=base,
                rope_freq_scale=fallback_scale if scale is None else scale,
                angular_rope_apply_vo=config.angular_rope_apply_vo,
            )
            if config.dual2d_rope:
                raw_x, raw_y = raw_positions()
                rope_options.update(
                    token_positions_x2=raw_x.expand_as(axes[0]),
                    token_positions_y2=raw_y.expand_as(axes[1]),
                    rope_freq_base2=self.attention.freq_base,
                    rope_freq_scale2=self.attention.freq_scale,
                    dual2d_rope=True,
                    split_head=config.split_head,
                )
        elif use_token_layout or config.pos_enc == "ucpe":
            raw_x, raw_y = raw_positions()
            rope_options.update(token_positions_x=raw_x, token_positions_y=raw_y)

        # --- Prepare data for geomtry-aware self-attention ---
        ref_c2ws = repeat(ref_cams.camtoworld, "b v1 x y -> (b v2) v1 x y", v2=v2)
        tar_c2ws = rearrange(tar_cams.camtoworld, "b v2 x y -> (b v2) 1 x y", v2=v2)
        c2ws = torch.cat([ref_c2ws, tar_c2ws], dim=1)  # [B, N, 4, 4] per camera
        viewmats = torch.inverse(c2ws)
        if use_token_layout:
            viewmats = torch.cat(
                [
                    viewmats[:, :v1].repeat_interleave(ref_px * ref_py, dim=1),
                    viewmats[:, v1:].repeat_interleave(tar_px * tar_py, dim=1),
                ],
                dim=1,
            )

        # PRoPE uses normalized identity intrinsics for views supplied only as rays.
        # This makes the projective block reduce to the existing GTA transform.
        def normalized_intrinsics(cams):
            if cams.K is None:
                return torch.eye(
                    3, device=x.device, dtype=cams.camtoworld.dtype
                ).expand(*cams.camtoworld.shape[:2], 3, 3)
            intrinsics = cams.K.clone()
            intrinsics[..., 0, 0] /= cams.width
            intrinsics[..., 1, 1] /= cams.height
            intrinsics[..., 0, 2] = intrinsics[..., 0, 2] / cams.width - 0.5
            intrinsics[..., 1, 2] = intrinsics[..., 1, 2] / cams.height - 0.5
            return intrinsics

        ref_Ks = repeat(normalized_intrinsics(ref_cams), "b v i j -> (b t) v i j", t=v2)
        tar_Ks = rearrange(normalized_intrinsics(tar_cams), "b t i j -> (b t) 1 i j")
        if use_token_layout:
            ref_Ks = ref_Ks.repeat_interleave(ref_px * ref_py, dim=1)
            tar_Ks = tar_Ks.repeat_interleave(tar_px * tar_py, dim=1)
        Ks = torch.cat([ref_Ks, tar_Ks], dim=1)
        rope_options["Ks_normalized"] = True

        if config.pos_enc == "ucpe":

            def ucpe_frames(cams, raymap_cam):
                patches_x = cams.width // config.patch_size
                patches_y = cams.height // config.patch_size
                if cams.K is not None:
                    return build_ucpe_raymats(
                        cams.camtoworld,
                        cams.K,
                        cams.distortion,
                        patches_x,
                        patches_y,
                        (cams.height, cams.width, config.img_shape[-1]),
                    )
                if raymap_cam is None:
                    raise ValueError(
                        "UCPE requires camera intrinsics or a camera raymap."
                    )
                return build_ucpe_raymats_from_raymap(
                    cams.camtoworld,
                    raymap_cam.to(
                        device=cams.camtoworld.device, dtype=cams.camtoworld.dtype
                    ),
                    patches_x=patches_x,
                    patches_y=patches_y,
                    patch_size=config.patch_size,
                )

            ref_frames = ucpe_frames(ref_cams, ref_raymap_cam)
            tar_frames = ucpe_frames(tar_cams, tar_raymap_cam)
            viewmats_ucpe = torch.cat(
                [
                    repeat(ref_frames, "b v h w i j -> (b t) (v h w) i j", t=v2),
                    rearrange(tar_frames, "b t h w i j -> (b t) (h w) i j"),
                ],
                dim=1,
            )

        def sdpa_fn(q, k, v, **kwargs):
            if config.pos_enc == "prope":
                return self.attention(
                    q, k, v, viewmats=viewmats, Ks=Ks, **rope_options, **kwargs
                )
            elif config.pos_enc == "gta":
                # GTA is effectively PRoPE without intrinsics.
                return self.attention(
                    q, k, v, viewmats=viewmats, Ks=None, **rope_options, **kwargs
                )
            elif config.pos_enc == "ucpe":
                return self.attention(
                    q, k, v, viewmats=viewmats_ucpe, Ks=None, **rope_options, **kwargs
                )
            elif config.pos_enc == "none":
                # Use the default attention.
                return F.scaled_dot_product_attention(q, k, v, **kwargs)
            else:
                raise ValueError(f"Invalid pos_enc: {config.pos_enc}")

        # run attentions
        xq = torch.cat([x, q], dim=1)
        xq = self.encoder(xq, sdpa_fn=sdpa_fn)
        q = xq[:, -q_tokens:, :]
        q = rearrange(q, "(b v) n d -> b v n d", b=batch_size, v=v2)

        # output layer
        o = self.output_layer(q)
        o = unpatchify(
            o,
            height=tar_cams.height,
            width=tar_cams.width,
            patch_size=config.patch_size,
        )
        return o


if __name__ == "__main__":
    # Test the model.
    import tqdm

    device = "cuda:0"
    ref_views = 2
    tar_views = 4
    batch_size = 1
    height = 256
    width = 256

    ref_imgs = torch.randn(batch_size, ref_views, height, width, 3).to(device)
    ref_cams = Camera(
        K=torch.randn(1, ref_views, 3, 3).to(device),
        camtoworld=torch.randn(1, ref_views, 4, 4).to(device),
        height=height,
        width=width,
    )
    tar_cams = Camera(
        K=torch.randn(1, tar_views, 3, 3).to(device),
        camtoworld=torch.randn(1, tar_views, 4, 4).to(device),
        height=height,
        width=width,
    )

    config = LVSMDecoderOnlyModelConfig(ref_views=2)
    model = LVSMDecoderOnlyModel(config).to(device)
    with torch.autocast("cuda"):
        for _ in tqdm.trange(100):
            y = model(ref_imgs, ref_cams, tar_cams)
        assert y.shape == (batch_size, tar_views, height, width, 3)
