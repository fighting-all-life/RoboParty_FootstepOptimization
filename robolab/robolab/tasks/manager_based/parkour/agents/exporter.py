# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Export Parkour's full policy and separate encoder/latent actor graphs (depth & Stage-2 ExplicitBEV)."""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn

from rsl_rl.models.cnn_model import CNNModel
from rsl_rl.runners import OnPolicyRunner


class _NormalizedDepthEncoderOnnxExporter(nn.Module):
    """Float [0,1] in; uint8 quantize inside the graph (matches LIVE sim2sim)."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, depth_normalized: torch.Tensor) -> torch.Tensor:
        depth_uint8 = depth_normalized.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        return self.encoder(depth_uint8)


def export_policy(runner: OnPolicyRunner, path: str) -> None:
    """Keep standard exports and add the two graphs used by Parkour deployment."""
    runner.export_policy_to_jit(path=path, filename="policy.pt")
    try:
        runner.export_policy_to_onnx(path=path, filename="policy.onnx")
    except Exception as exc:
        print(
            f"[WARN] Skipped combined policy.onnx export ({type(exc).__name__}: {exc}); "
            "continuing with separate encoder and latent actor exports."
        )
    policy = runner.alg.get_policy()
    exported_encoders = []
    for index, name in enumerate(policy.obs_groups_2d):
        encoder = copy.deepcopy(policy.cnns[name]).cpu().eval()
        if getattr(encoder, "input_dtype", None) == "uint8":
            export_mod = _NormalizedDepthEncoderOnnxExporter(encoder).eval()
            dummy_input = torch.zeros(
                1, policy.obs_channels_2d[index], *policy.obs_dims_2d[index], dtype=torch.float32
            )
        else:
            export_mod = encoder
            dummy_input = torch.zeros(
                1, policy.obs_channels_2d[index], *policy.obs_dims_2d[index], dtype=torch.float32
            )
        enc_filename = "bev_explicit_encoder.onnx" if name == "bev" else "depth_parkour.onnx"
        torch.onnx.export(
            export_mod,
            dummy_input,
            os.path.join(path, enc_filename),
            opset_version=18,
            input_names=["input"],
            output_names=["output"],
        )
        exported_encoders.append(enc_filename)
    actor = _LatentPolicyExporter(policy).cpu().eval()
    torch.onnx.export(
        actor,
        torch.zeros(1, policy.obs_dim + policy.cnn_latent_dim),
        os.path.join(path, "parkour.onnx"),
        opset_version=18,
        input_names=["input"],
        output_names=["output"],
    )
    print(f"[INFO] Exported Parkour {', '.join(exported_encoders)} and parkour.onnx to: {path}")


class _LatentPolicyExporter(nn.Module):
    def __init__(self, model: CNNModel) -> None:
        super().__init__()
        self.vector_dim = model.obs_dim
        self.normalizer = copy.deepcopy(model.obs_normalizer)
        self.mlp = model.export_mlp() if hasattr(model, "export_mlp") else copy.deepcopy(model.mlp)
        self.output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        normalized = torch.cat(
            (self.normalizer(latent[..., : self.vector_dim]), latent[..., self.vector_dim :]), dim=-1
        )
        return self.output(self.mlp(normalized))
