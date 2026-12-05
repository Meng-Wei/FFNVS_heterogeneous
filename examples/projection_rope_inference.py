"""Run Projection RoPE inference from a checkpoint and prepared input tensors."""

import argparse

import torch

from nvs.projection_rope import (
    load_projection_rope_model,
    projection_rope_model_config,
)
from prope.utils.functional import Camera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--patch-size", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--nhead", type=int, default=16)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--rope-freq-base", type=float, default=100.0)
    parser.add_argument("--rope-freq-scale", type=float, default=5.0)
    args = parser.parse_args()
    inputs = torch.load(args.inputs, map_location="cpu", weights_only=True)
    images = inputs["ref_images"].to(device=args.device, dtype=torch.float32)

    def camera(values):
        return Camera(
            **{
                name: (
                    value.to(args.device) if isinstance(value, torch.Tensor) else value
                )
                for name, value in values.items()
            }
        )

    config = projection_rope_model_config(
        ref_views=images.shape[1],
        img_shape=tuple(images.shape[2:]),
        patch_size=args.patch_size,
        d_model=args.d_model,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
        num_layers=args.num_layers,
        qk_norm=not args.no_qk_norm,
        rope_freq_base=args.rope_freq_base,
        rope_freq_scale=args.rope_freq_scale,
    )
    model = load_projection_rope_model(
        args.checkpoint, config=config, device=args.device
    )
    geometry = {
        name: inputs[name].to(args.device)
        for name in ("ref_raymap_cam", "tar_raymap_cam")
        if name in inputs and inputs[name] is not None
    }
    with torch.inference_mode():
        prediction = model(
            images,
            camera(inputs["ref_camera"]),
            camera(inputs["tar_camera"]),
            **geometry,
        ).sigmoid()
    torch.save({"prediction": prediction.cpu()}, args.output)
    print(f"Saved prediction {tuple(prediction.shape)} to {args.output}")


if __name__ == "__main__":
    main()
