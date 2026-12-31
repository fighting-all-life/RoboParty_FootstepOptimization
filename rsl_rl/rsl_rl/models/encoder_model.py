# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Parkour image / BEV encoders and mixture-of-experts heads built on the standard CNN model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.models.cnn_model import CNNModel
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.modules.moe import MoeLayer
from rsl_rl.utils import resolve_nn_activation


class Conv2dHeadModel(nn.Module):
    """The existing Parkour encoder architecture, with a 5.x model interface."""

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        channels: list[int],
        kernel_sizes: list[int],
        strides: list[int],
        hidden_sizes: list[int],
        output_size: int,
        paddings: list[int] | None = None,
        nonlinearity: str = "ReLU",
        use_maxpool: bool = False,
        last_activation: str | None = None,
        input_dtype: str | None = None,
        input_range: tuple[float, float] = (0.0, 255.0),
    ) -> None:
        super().__init__()
        self.input_dtype = input_dtype
        self.input_range = tuple(input_range)
        if input_dtype not in (None, "uint8", "float32"):
            raise ValueError("Encoder input_dtype must be uint8 or float32.")
        if len(input_range) != 2 or input_range[0] >= input_range[1]:
            raise ValueError("Encoder input_range must be increasing.")
        if input_dtype == "uint8" and self.input_range != (0.0, 255.0):
            raise ValueError("uint8 depth inputs must declare input_range=(0, 255).")
        paddings = [0] * len(channels) if paddings is None else paddings
        if not len(channels) == len(kernel_sizes) == len(strides) == len(paddings):
            raise ValueError("Encoder channels, kernels, strides and paddings must have the same length.")
        layers = []
        in_channels = [image_shape[0], *channels[:-1]]
        for in_ch, out_ch, kernel, stride, padding in zip(in_channels, channels, kernel_sizes, strides, paddings):
            layers.extend(
                [
                    nn.Conv2d(in_ch, out_ch, kernel, 1 if use_maxpool else stride, padding),
                    resolve_nn_activation(nonlinearity),
                ]
            )
            if use_maxpool and stride > 1:
                layers.append(nn.MaxPool2d(stride))
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            conv_dim = self.conv(torch.zeros(1, *image_shape)).numel()
        self.head = MLP(conv_dim, output_size, hidden_sizes, nonlinearity, last_activation=last_activation)
        self.out_features = output_size
        self.output_dim = output_size
        self.output_channels = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_dtype == "uint8" and x.dtype != torch.uint8:
            raise TypeError("Depth encoder expects uint8 input in [0, 255].")
        if self.input_dtype == "float32":
            if x.dtype != torch.float32:
                raise TypeError("Depth encoder expects float32 input.")
            x = (x - self.input_range[0]) / (self.input_range[1] - self.input_range[0])
        if x.dtype == torch.uint8:
            x = x.float().div(255.0)
        return self.head(self.conv(x).flatten(start_dim=1))


def _build_gn_conv(
    in_ch_0: int,
    channels: list[int] | tuple[int, ...],
    kernel_sizes: list[int] | tuple[int, ...],
    strides: list[int] | tuple[int, ...],
    paddings: list[int] | tuple[int, ...],
    nonlinearity: str,
    norm_type: str,
    num_groups: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_channels = [in_ch_0, *list(channels)[:-1]]
    for in_ch, out_ch, k, s, p in zip(in_channels, channels, kernel_sizes, strides, paddings):
        use_bias = norm_type == "none"
        layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=use_bias))
        if norm_type == "group":
            g = min(int(num_groups), int(out_ch))
            while out_ch % g != 0 and g > 1:
                g -= 1
            layers.append(nn.GroupNorm(g, out_ch))
        elif norm_type == "batch":
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(resolve_nn_activation(nonlinearity))
    return nn.Sequential(*layers)


class ExplicitBEVHeadModel(nn.Module):
    """Stage-2 v3 Decoupled Dual-Branch BEV Encoder (total 256 dims = 8 explicit + 248 spatial locomotion).

    Completely separates supervised explicit stair geometry from PPO spatial locomotion features:
      1. **Explicit Geometry Branch** (``explicit_conv + explicit_trunk + cls/reg/conf``, 8 dims):
         Trained SOLELY by ``terrain_aux_optimizer`` on ``L_terrain`` (never overwritten by PPO,
         and detached before feeding into the MoE Actor so auxiliary updates cause zero gradient
         conflict and zero PPO KL spikes).
         Outputs: ``[p_flat, p_up, p_down, h_step, d_step, theta_yaw, d_next_riser, sigma_conf]``.
      2. **Spatial Locomotion Branch** (``loco_conv + loco_head``, ``residual_dim=248`` dims):
         Trained 100% end-to-end by PPO locomotion gradients directly on the ``6 x 50 x 25`` BEV
         grid, preserving fine-grained 4 cm step-edge & left/right foot placement geometry without
         being washed out by global stair parameter supervision.

    Total output dimension defaults to ``8 + 248 = 256``, matching the Baseline depth encoder's
    latent bandwidth (1024-D MoE input) for seamless cross-modal warm-start from Baseline MoE experts!
    Uses GroupNorm + LayerNorm for 100% batch-size & train/eval invariance (ONNX opset-18 ready).
    """

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        channels: list[int] = (32, 64, 128),
        kernel_sizes: list[int] = (3, 3, 3),
        strides: list[int] = (2, 2, 2),
        paddings: list[int] = (1, 1, 1),
        hidden_sizes: list[int] = (256,),
        explicit_channels: list[int] = (16, 32, 64),
        explicit_hidden_dim: int = 128,
        num_classes: int = 3,
        num_reg_params: int = 4,  # h_step, d_step, theta_yaw, d_next_riser
        residual_dim: int = 248,  # 8 + 248 = 256 (matches Baseline CNN latent dim!)
        nonlinearity: str = "elu",
        norm_type: str = "group",
        num_groups: int = 8,
        detach_explicit: bool = True,
        **unused_kwargs,
    ) -> None:
        super().__init__()
        self.input_dtype = None  # float32 BEV channels already in physical metric units
        self.num_classes = int(num_classes)
        self.num_reg_params = int(num_reg_params)
        self.residual_dim = int(residual_dim)
        self.detach_explicit = bool(detach_explicit)

        # Branch A: Dedicated PPO spatial locomotion encoder (never touched by terrain_aux!)
        self.loco_conv = _build_gn_conv(
            image_shape[0], channels, kernel_sizes, strides, paddings, nonlinearity, norm_type, num_groups
        )
        with torch.no_grad():
            loco_flat_dim = self.loco_conv(torch.zeros(1, *image_shape)).numel()

        loco_layers: list[nn.Module] = []
        in_f = loco_flat_dim
        for h_dim in hidden_sizes:
            loco_layers.append(nn.Linear(in_f, int(h_dim)))
            loco_layers.append(nn.LayerNorm(int(h_dim)))
            loco_layers.append(resolve_nn_activation(nonlinearity))
            in_f = int(h_dim)
        loco_layers.append(nn.Linear(in_f, self.residual_dim))
        loco_out_norm = nn.LayerNorm(self.residual_dim)
        # Soft-init output scale (0.15) so cross-modal warm-start from Baseline MoE preserves full-stride
        # walking on iter 0 without O(1) random visual shock, while gradients flow freely from step 1.
        nn.init.constant_(loco_out_norm.weight, 0.15)
        nn.init.zeros_(loco_out_norm.bias)
        loco_layers.append(loco_out_norm)
        loco_layers.append(resolve_nn_activation(nonlinearity))
        self.loco_head = nn.Sequential(*loco_layers)

        # Branch B: Dedicated supervised explicit stair geometry estimator (owned solely by terrain_aux)
        self.explicit_conv = _build_gn_conv(
            image_shape[0], explicit_channels, kernel_sizes, strides, paddings, nonlinearity, norm_type, num_groups
        )
        with torch.no_grad():
            exp_flat_dim = self.explicit_conv(torch.zeros(1, *image_shape)).numel()
        self.explicit_trunk = nn.Sequential(
            nn.Linear(exp_flat_dim, int(explicit_hidden_dim)),
            nn.LayerNorm(int(explicit_hidden_dim)),
            resolve_nn_activation(nonlinearity),
        )
        self.cls_head = nn.Linear(int(explicit_hidden_dim), self.num_classes)
        self.reg_head = nn.Linear(int(explicit_hidden_dim), self.num_reg_params)
        self.conf_head = nn.Linear(int(explicit_hidden_dim), 1)

        self.explicit_dim = self.num_classes + self.num_reg_params + 1
        total_out = self.explicit_dim + self.residual_dim
        self.out_features = total_out
        self.output_dim = total_out
        self.output_channels = None

    def explicit_parameters(self):
        """Parameters owned solely by the supervised ``terrain_aux_optimizer``."""
        for mod in (self.explicit_conv, self.explicit_trunk, self.cls_head, self.reg_head, self.conf_head):
            yield from mod.parameters()

    def _encode_explicit_feat(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32:
            x = x.float()
        return self.explicit_trunk(self.explicit_conv(x).flatten(start_dim=1))

    def predict_explicit_raw(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (cls_logits [B,3], reg_params [B,4], conf_pred [B,1]) for supervised L_terrain."""
        feat = self._encode_explicit_feat(x)
        cls_logits = self.cls_head(feat)
        reg_raw = self.reg_head(feat)
        h_step = F.softplus(reg_raw[:, 0:1])
        d_step = F.softplus(reg_raw[:, 1:2])
        theta_yaw = 1.5707963 * torch.tanh(reg_raw[:, 2:3])
        d_next_riser = F.softplus(reg_raw[:, 3:4])
        reg_params = torch.cat((h_step, d_step, theta_yaw, d_next_riser), dim=-1)
        conf_pred = torch.sigmoid(self.conf_head(feat))
        return cls_logits, reg_params, conf_pred

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32:
            x = x.float()
        # 1. Explicit stair geometry token (8 dims, detached from PPO gradients -> zero conflict)
        exp_feat = self.explicit_trunk(self.explicit_conv(x).flatten(start_dim=1))
        cls_probs = F.softmax(self.cls_head(exp_feat), dim=-1)
        reg_raw = self.reg_head(exp_feat)
        h_step = F.softplus(reg_raw[:, 0:1])
        d_step = F.softplus(reg_raw[:, 1:2])
        theta_yaw = 1.5707963 * torch.tanh(reg_raw[:, 2:3])
        d_next_riser = F.softplus(reg_raw[:, 3:4])
        conf_pred = torch.sigmoid(self.conf_head(exp_feat))
        e_exp = torch.cat((cls_probs, h_step, d_step, theta_yaw, d_next_riser, conf_pred), dim=-1)
        if self.detach_explicit:
            e_exp = e_exp.detach()

        # 2. High-bandwidth PPO spatial locomotion features (248 dims)
        e_loco = self.loco_head(self.loco_conv(x).flatten(start_dim=1))
        return torch.cat((e_exp, e_loco), dim=-1)


class EncoderModel(CNNModel):
    """Use the original Parkour encoder with the standard observation and model interfaces."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        encoder_obs_groups: tuple[str, ...] | list[str] = ("depth_image",),
        encoder_cfg: dict | None = None,
    ) -> None:
        if encoder_cfg is None or "output_size" not in encoder_cfg:
            raise ValueError("EncoderModel requires encoder_cfg.output_size.")
        cnns = {
            group: Conv2dHeadModel(tuple(obs[group].shape[1:]), **encoder_cfg)
            for group in obs_groups[obs_set]
            if group in encoder_obs_groups
        }
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
            cnns=cnns,
        )


class EncoderMoEModel(EncoderModel):
    """Parkour model with soft mixture-of-experts in the actor or critic head."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        num_moe_experts: int = 8,
        moe_gate_hidden_dims: list[int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg, **kwargs
        )
        if self.distribution is not None and self.distribution.input_dim != self.distribution.output_dim:
            raise NotImplementedError("EncoderMoEModel requires a state-independent output distribution.")
        output_dim = self.mlp[-1].out_features
        self.mlp = MoeLayer(
            self._get_latent_dim(),
            num_moe_experts,
            output_dim,
            activation=activation,
            expert_hidden_dims=list(hidden_dims),
            gate_hidden_dims=list(moe_gate_hidden_dims or []),
        )


class ExplicitBEVEncoderMoEModel(CNNModel):
    """Stage-2 v3 Parkour MoE actor backed by decoupled ExplicitBEVHeadModel (8 explicit + 248 spatial = 256)."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 64),
        activation: str = "elu",
        obs_normalization: bool = True,
        distribution_cfg: dict | None = None,
        num_moe_experts: int = 4,
        moe_gate_hidden_dims: list[int] | None = None,
        encoder_obs_groups: tuple[str, ...] | list[str] = ("bev",),
        encoder_cfg: dict | None = None,
    ) -> None:
        enc_cfg = dict(encoder_cfg or {})
        cnns = {
            group: ExplicitBEVHeadModel(tuple(obs[group].shape[1:]), **enc_cfg)
            for group in obs_groups[obs_set]
            if group in encoder_obs_groups
        }
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
            cnns=cnns,
        )
        if self.distribution is not None and self.distribution.input_dim != self.distribution.output_dim:
            raise NotImplementedError("ExplicitBEVEncoderMoEModel requires a state-independent output distribution.")
        out_dim = self.mlp[-1].out_features
        self.mlp = MoeLayer(
            self._get_latent_dim(),
            num_moe_experts,
            out_dim,
            activation=activation,
            expert_hidden_dims=list(hidden_dims),
            gate_hidden_dims=list(moe_gate_hidden_dims or []),
        )
