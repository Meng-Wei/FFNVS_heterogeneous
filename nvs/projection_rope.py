"""Projection RoPE model configuration and checkpoint loading."""

from pathlib import Path
from typing import Optional, Tuple, Union

import torch

from prope.utils.transformer import (
    TransformerEncoderConfig,
    TransformerEncoderLayerConfig,
)
from .lvsm import LVSMDecoderOnlyModel, LVSMDecoderOnlyModelConfig


def projection_rope_model_config(
    *,
    ref_views: int = 2,
    img_shape: Tuple[int, int, int] = (256, 256, 3),
    patch_size: int = 8,
    d_model: int = 768,
    nhead: int = 16,
    dim_feedforward: int = 1024,
    num_layers: int = 6,
    qk_norm: bool = True,
    rope_freq_base: float = 100.0,
    rope_freq_scale: Optional[float] = 5.0,
    angular_rope_apply_vo: bool = True,
) -> LVSMDecoderOnlyModelConfig:
    """Configure local raymap, camera-centered UCPE, and angular RoPE."""
    return LVSMDecoderOnlyModelConfig(
        ref_views=ref_views,
        img_shape=img_shape,
        cam_shape=(*img_shape[:2], 6),
        patch_size=patch_size,
        ray_encoding="localray",
        enable_local_frame=False,
        pos_enc="ucpe",
        spherical2d_rope=True,
        spherical2d_rope_freq_base=rope_freq_base,
        spherical2d_rope_freq_scale=rope_freq_scale,
        angular_rope_apply_vo=angular_rope_apply_vo,
        encoder=TransformerEncoderConfig(
            layer=TransformerEncoderLayerConfig(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                bias=False,
                qk_norm=qk_norm,
            ),
            num_layers=num_layers,
            input_norm=True,
            output_norm=True,
            checkpointing=False,
        ),
    )


def load_projection_rope_model(
    checkpoint: Union[str, Path],
    *,
    config: Optional[LVSMDecoderOnlyModelConfig] = None,
    device: Union[str, torch.device] = "cpu",
) -> LVSMDecoderOnlyModel:
    """Strictly load a checkpoint or state dict and return an evaluation model.

    Pass a configuration matching the checkpoint architecture. The model returns
    logits; apply sigmoid for RGB values in [0,1].
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("model", payload)
    state = {name.removeprefix("_orig_mod."): value for name, value in state.items()}
    model = LVSMDecoderOnlyModel(
        projection_rope_model_config() if config is None else config
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
