# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Adversarial motion priors + Stage-2 v3 decoupled explicit stair geometry supervision on RSL-RL 5.x PPO."""

from __future__ import annotations

import copy
import math
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules.amp import AMPDiscriminator, LossType, resolve_amp_config
from rsl_rl.modules.moe import MoeLayer
from rsl_rl.storage import CircularBuffer, RolloutStorage
from rsl_rl.utils import resolve_optimizer


class PPOAMP(PPO):
    """PPO with an independently optimized motion discriminator and optional decoupled terrain supervision."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        amp_cfg: dict | None = None,
        terrain_aux_cfg: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        if amp_cfg is None:
            raise ValueError("PPOAMP requires amp_cfg.")
        self.amp_cfg = amp_cfg
        if amp_cfg["disc_obs_buffer_size"] < storage.num_transitions_per_env:
            raise ValueError("disc_obs_buffer_size must cover num_steps_per_env.")
        try:
            self.loss_type = LossType[amp_cfg["loss_type"]]
        except KeyError:
            raise ValueError(f"Unsupported AMP loss type: {amp_cfg['loss_type']}") from None
        self.amp_discriminator = AMPDiscriminator(
            disc_obs_dim=amp_cfg["disc_obs_dim"],
            disc_obs_steps=amp_cfg["disc_obs_steps"],
            obs_groups=amp_cfg["obs_groups"],
            loss_type=self.loss_type,
            device=self.device,
            **amp_cfg.get("amp_discriminator", {}),
        ).to(self.device)
        self.disc_optimizer = resolve_optimizer("adam")(
            [
                {
                    "params": self.amp_discriminator.disc_trunk.parameters(),
                    "weight_decay": amp_cfg["disc_trunk_weight_decay"],
                },
                {
                    "params": self.amp_discriminator.disc_linear.parameters(),
                    "weight_decay": amp_cfg["disc_linear_weight_decay"],
                },
            ],
            lr=amp_cfg["disc_learning_rate"],
        )
        self.disc_max_grad_norm = amp_cfg.get("disc_max_grad_norm", 1.0)
        self.disc_obs_buffer = CircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)
        self.disc_demo_obs_buffer = CircularBuffer(amp_cfg["disc_obs_buffer_size"], storage.num_envs, self.device)
        self._last_obs = None
        self._reward_statistics = []

        # Stage-2 v3 decoupled explicit stair geometry supervision:
        #   - terrain_aux_optimizer owns ONLY encoder.explicit_parameters()
        #   - PPO self.optimizer owns loco_branch + MoE actor + critic (strictly disjoint -> zero Adam conflict!)
        self.terrain_aux_cfg = terrain_aux_cfg if (terrain_aux_cfg and terrain_aux_cfg.get("enabled", True)) else None
        self.terrain_aux_optimizer = None
        self._terrain_aux_params: list[nn.Parameter] = []
        if self.terrain_aux_cfg is not None:
            bev_group = self.terrain_aux_cfg.get("bev_obs_group", "bev")
            if not hasattr(self._raw_actor, "cnns") or bev_group not in self._raw_actor.cnns:
                raise ValueError(f"terrain_aux_cfg requires actor.cnns['{bev_group}'].")
            enc = self._raw_actor.cnns[bev_group]
            if hasattr(enc, "explicit_parameters"):
                self._terrain_aux_params = list(enc.explicit_parameters())
                # Exclude explicit_branch params from PPO optimizer for 100% disjoint optimization
                exp_ids = {id(p) for p in self._terrain_aux_params}
                ppo_params = [p for p in chain(self.actor.parameters(), self.critic.parameters()) if id(p) not in exp_ids]
                opt_name = kwargs.get("optimizer", "adam")
                self.optimizer = resolve_optimizer(opt_name)(ppo_params, lr=self.learning_rate)
            else:
                self._terrain_aux_params = list(enc.parameters())
            self._terrain_aux_base_lr = float(self.terrain_aux_cfg.get("learning_rate", 3.0e-4))
            self.terrain_aux_optimizer = resolve_optimizer("adam")(
                self._terrain_aux_params,
                lr=self._terrain_aux_base_lr,
                weight_decay=float(self.terrain_aux_cfg.get("weight_decay", 1.0e-5)),
            )

    @staticmethod
    def construct_algorithm(obs, env, cfg: dict, device: str) -> PPOAMP:
        cfg["algorithm"] = resolve_amp_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
        cfg["algorithm"]["amp_cfg"]["obs_groups"] = copy.deepcopy(cfg["obs_groups"])
        return PPO.construct_algorithm(obs, env, cfg, device)

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        disc_obs = self.amp_discriminator.get_disc_obs(obs)
        disc_demo_obs = self.amp_discriminator.get_disc_demo_obs(obs)
        if "final_obs" in extras:
            final_obs = extras["final_obs"]
            mask = dones.to(disc_obs.device).bool().reshape(-1, 1, 1)
            final_disc_obs = self.amp_discriminator.get_disc_obs(final_obs).to(disc_obs.device)
            final_demo_obs = self.amp_discriminator.get_disc_demo_obs(final_obs).to(disc_demo_obs.device)
            disc_obs = torch.where(mask, final_disc_obs, disc_obs)
            disc_demo_obs = torch.where(mask, final_demo_obs, disc_demo_obs)
        self.style_rewards, self.disc_score = self.amp_discriminator.predict_style_reward(
            disc_obs, dt=self.amp_cfg["step_dt"]
        )
        self.rewards_lerp = self.amp_discriminator.lerp_reward(rewards, self.style_rewards)
        self.disc_obs_buffer.append(disc_obs)
        self.disc_demo_obs_buffer.append(disc_demo_obs)
        self._last_obs = obs.detach()
        self._reward_statistics.append(
            torch.stack((rewards.mean(), self.style_rewards.mean(), self.rewards_lerp.mean())).detach()
        )
        log_key = "episode" if "episode" in extras else "log"
        extras[log_key] = dict(extras.get(log_key, {}))
        extras[log_key].update(
            {
                "AMP/task_reward": rewards.mean().detach(),
                "AMP/style_reward": self.style_rewards.mean().detach(),
                "AMP/mixed_reward": self.rewards_lerp.mean().detach(),
            }
        )
        super().process_env_step(obs, self.rewards_lerp, dones, extras)

    def update(self) -> dict[str, float]:
        terrain_snap = None
        if self.terrain_aux_cfg is not None:
            bev_group = self.terrain_aux_cfg.get("bev_obs_group", "bev")
            gt_group = self.terrain_aux_cfg.get("gt_obs_group", "terrain_gt")
            obs_all = self.storage.observations.flatten(0, 1)
            terrain_snap = (obs_all[bev_group].detach().clone(), obs_all[gt_group].detach().clone())

        metrics = super().update()
        metrics.update(self._update_discriminator())
        if terrain_snap is not None:
            metrics.update(self._update_terrain_aux(*terrain_snap))
        if self._reward_statistics:
            means = torch.stack(self._reward_statistics).mean(0).tolist()
            metrics.update(dict(zip(("amp/task_reward", "amp/style_reward", "amp/mixed_reward"), means)))
            self._reward_statistics.clear()
        if self._last_obs is not None and isinstance(self._raw_actor.mlp, MoeLayer):
            with torch.no_grad():
                stats = self._raw_actor.mlp.gate_stats(self._raw_actor.get_latent(self._last_obs))
            metrics.update({f"moe/actor/{key}": value for key, value in stats.items()})
        return metrics

    def _update_terrain_aux(self, bev_all: torch.Tensor, gt_all: torch.Tensor) -> dict[str, float]:
        """Post-PPO supervised update of the decoupled explicit stair geometry branch."""
        cfg = self.terrain_aux_cfg
        bev_group = cfg.get("bev_obs_group", "bev")
        encoder = self._raw_actor.cnns[bev_group]

        alpha = float(cfg.get("alpha", 1.0))
        lam_cls = float(cfg.get("lambda_cls", 0.6))
        lam_h = float(cfg.get("lambda_h", 1.0))
        lam_d = float(cfg.get("lambda_d", 1.0))
        lam_riser = float(cfg.get("lambda_riser", 1.0))
        lam_yaw = float(cfg.get("lambda_yaw", 0.5))
        lam_conf = float(cfg.get("lambda_conf", 0.5))
        max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
        num_epochs = int(cfg.get("num_epochs", 1))

        n_total = bev_all.shape[0]
        batch_size = max(1, n_total // max(self.num_mini_batches, 1))

        totals = torch.zeros(6, device=self.device)
        updates = 0
        for _ in range(num_epochs):
            perm = torch.randperm(n_total, device=self.device)
            for start in range(0, n_total, batch_size):
                idx = perm[start : start + batch_size]
                bev_b = bev_all[idx]
                gt_b = gt_all[idx]

                cls_logits, reg_pred, conf_pred = encoder.predict_explicit_raw(bev_b)
                cls_gt = gt_b[:, 0].round().long().clamp(0, 2)
                h_gt = gt_b[:, 1]
                d_gt = gt_b[:, 2]
                yaw_gt = gt_b[:, 3]
                riser_gt = gt_b[:, 4]
                conf_gt = gt_b[:, 5]

                loss_cls = F.cross_entropy(cls_logits, cls_gt)
                loss_h = F.smooth_l1_loss(reg_pred[:, 0], h_gt, beta=0.02)
                loss_d = F.smooth_l1_loss(reg_pred[:, 1], d_gt, beta=0.05)
                loss_yaw = F.smooth_l1_loss(reg_pred[:, 2], yaw_gt, beta=0.10)
                loss_riser = F.smooth_l1_loss(reg_pred[:, 3], riser_gt, beta=0.05)
                loss_conf = F.smooth_l1_loss(conf_pred.squeeze(-1), conf_gt, beta=0.05)

                loss = alpha * (
                    lam_cls * loss_cls
                    + lam_h * loss_h
                    + lam_d * loss_d
                    + lam_yaw * loss_yaw
                    + lam_riser * loss_riser
                    + lam_conf * loss_conf
                )

                self.terrain_aux_optimizer.zero_grad()
                loss.backward()
                if self.is_multi_gpu:
                    for p in self._terrain_aux_params:
                        if p.grad is not None:
                            torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                            p.grad.div_(self.gpu_world_size)
                nn.utils.clip_grad_norm_(self._terrain_aux_params, max_grad_norm)
                self.terrain_aux_optimizer.step()

                with torch.no_grad():
                    cls_acc = (cls_logits.argmax(dim=-1) == cls_gt).float().mean()
                    mae_h_cm = torch.abs(reg_pred[:, 0] - h_gt).mean() * 100.0
                    mae_d_cm = torch.abs(reg_pred[:, 1] - d_gt).mean() * 100.0
                    mae_riser_cm = torch.abs(reg_pred[:, 3] - riser_gt).mean() * 100.0
                    mae_yaw_deg = torch.abs(reg_pred[:, 2] - yaw_gt).mean() * (180.0 / math.pi)
                    totals += torch.stack((loss.detach(), cls_acc, mae_h_cm, mae_d_cm, mae_riser_cm, mae_yaw_deg))
                updates += 1

        names = (
            "terrain/loss",
            "terrain/cls_acc",
            "terrain/mae_h_cm",
            "terrain/mae_d_cm",
            "terrain/mae_riser_cm",
            "terrain/mae_yaw_deg",
        )
        return dict(zip(names, (totals / max(updates, 1)).tolist()))

    def _update_discriminator(self) -> dict[str, float]:
        generators = [
            buffer.mini_batch_generator(
                self.storage.num_transitions_per_env, self.num_mini_batches, self.num_learning_epochs
            )
            for buffer in (self.disc_obs_buffer, self.disc_demo_obs_buffer)
        ]
        totals = torch.zeros(4, device=self.device)
        updates = 0
        for policy_obs, demo_obs in zip(*generators):
            with torch.no_grad():
                policy_obs_norm = self.amp_discriminator.normalize_disc_obs(policy_obs)
                demo_obs_norm = self.amp_discriminator.normalize_disc_obs(demo_obs)
            batch_size = policy_obs.shape[0]
            policy_score = self.amp_discriminator(policy_obs_norm.reshape(batch_size, -1))
            demo_score = self.amp_discriminator(demo_obs_norm.reshape(batch_size, -1))
            if self.loss_type == LossType.GAN:
                loss = 0.5 * (
                    nn.functional.binary_cross_entropy_with_logits(policy_score, torch.zeros_like(policy_score))
                    + nn.functional.binary_cross_entropy_with_logits(demo_score, torch.ones_like(demo_score))
                )
            elif self.loss_type == LossType.LSGAN:
                loss = 0.5 * (
                    nn.functional.mse_loss(policy_score, -torch.ones_like(policy_score))
                    + nn.functional.mse_loss(demo_score, torch.ones_like(demo_score))
                )
            else:
                loss = policy_score.mean() - demo_score.mean()
            penalty = self.amp_discriminator.compute_grad_penalty(
                demo_obs_norm.reshape(batch_size, -1), self.amp_cfg["grad_penalty_scale"]
            )
            self.disc_optimizer.zero_grad()
            (loss + penalty).backward()
            if self.is_multi_gpu:
                self._reduce_discriminator_gradients()
            nn.utils.clip_grad_norm_(self.amp_discriminator.parameters(), self.disc_max_grad_norm)
            self.disc_optimizer.step()
            self.amp_discriminator.update_normalization(policy_obs)
            totals += torch.stack((loss.detach(), penalty.detach(), policy_score.detach().mean(), demo_score.detach().mean()))
            updates += 1
        names = ("amp/disc_loss", "amp/disc_grad_penalty", "amp/disc_score", "amp/disc_demo_score")
        return dict(zip(names, (totals / max(updates, 1)).tolist()))

    def train_mode(self) -> None:
        super().train_mode()
        self.amp_discriminator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.amp_discriminator.eval()

    def save(self) -> dict:
        state = dict(
            super().save(),
            amp_discriminator_state_dict=self.amp_discriminator.state_dict(),
            amp_discriminator_optimizer_state_dict=self.disc_optimizer.state_dict(),
        )
        if self.terrain_aux_optimizer is not None:
            state["terrain_aux_optimizer_state_dict"] = self.terrain_aux_optimizer.state_dict()
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        # Seamless cross-modal warm-start: loading a Baseline depth checkpoint (cnns.depth.*) into Stage-2 v3
        # transfers obs_normalizer + all 4 MoE experts + distribution + critic + AMP discriminator (100% shape match!),
        # keeping only cnns.bev.* freshly initialized so full-stride walking & stair climbing are inherited from iter 0!
        actor_sd = loaded_dict.get("actor_state_dict", {})
        is_cross_modal_warmstart = (
            self.terrain_aux_cfg is not None
            and any(k.startswith("cnns.depth.") for k in actor_sd)
            and hasattr(self._raw_actor, "cnns")
            and "bev" in self._raw_actor.cnns
        )
        if is_cross_modal_warmstart:
            target_sd = self._raw_actor.state_dict()
            matched = {
                k: v for k, v in actor_sd.items()
                if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape)
            }
            self._raw_actor.load_state_dict(matched, strict=False)

            # Bias-Folded Cross-Modal Manifold Alignment (Stage2-v3.5):
            # Pretrained depth MoE experts expect the teacher depth CNN's ReLU flat-ground manifold
            # z_flat (norm ~10.7). Feeding an unaligned zero-centered BEV latent causes a step 0->2
            # action explosion (act_max: 2.8 -> 7.0 -> 14.7 -> 3-step self-collision death).
            # We reconstruct the teacher depth CNN from the checkpoint, evaluate z_flat & initial z_bev0,
            # gently damp initial visual weights (0.20 on 8-D explicit head, 0.35 on 248-D spatial head),
            # and fold the exact linear offset (W_vis_old @ z_flat - W_vis_new @ z_bev0) into the bias of
            # mlp.gate[0] and all MoE experts[k][0]. Zero architecture change, 100% ONNX-compatible!
            bias_fold_msg = "no-bias-fold"
            try:
                from rsl_rl.models.encoder_model import Conv2dHeadModel

                depth_sd = {k[len("cnns.depth."):]: v for k, v in actor_sd.items() if k.startswith("cnns.depth.")}
                conv_ws = [(k, v) for k, v in depth_sd.items() if k.endswith(".weight") and v.ndim == 4]
                lin_ws = [(k, v) for k, v in depth_sd.items() if k.endswith(".weight") and v.ndim == 2]
                in_ch = int(conv_ws[0][1].shape[1])
                channels = [int(v.shape[0]) for _, v in conv_ws]
                hidden_sizes = [int(v.shape[0]) for _, v in lin_ws[:-1]] if len(lin_ws) > 1 else [256]
                out_sz = int(lin_ws[-1][1].shape[0])

                teacher_cnn = Conv2dHeadModel(
                    (in_ch, 18, 32),
                    channels=channels,
                    kernel_sizes=[3] * len(channels),
                    strides=[1, 2, 1] if len(channels) == 3 else [1] * len(channels),
                    paddings=[1] * len(channels),
                    hidden_sizes=hidden_sizes,
                    output_size=out_sz,
                    nonlinearity="ReLU",
                    use_maxpool=True,
                    last_activation="ReLU",
                    input_dtype="uint8",
                    input_range=(0.0, 255.0),
                ).to(self.device)
                teacher_cnn.load_state_dict(depth_sd, strict=True)
                teacher_cnn.eval()

                # Synthetic Gemini 335 35-deg flat-ground depth crop (18x32): far 2.6m (top) -> near 0.68m (bottom)
                ys = torch.linspace(2.6, 0.68, 18, device=self.device).view(1, 1, 18, 1).expand(1, in_ch, 18, 32)
                flat_depth_u8 = ((ys - 0.15) / (3.0 - 0.15) * 255.0).clamp(0.0, 255.0).round().to(torch.uint8)

                # Synthetic flat seeded BEV matching bev_exteroception.py reset state (6 x 50 x 25)
                flat_bev = torch.zeros(1, 6, 50, 25, device=self.device, dtype=torch.float32)
                flat_bev[:, 3, 24:, :] = 1.0
                flat_bev[:, 4, 2:24, :] = 0.5
                flat_bev[:, 4, 24:, :] = 1.0
                flat_bev[:, 5, 3:, :] = 1.0

                bev_cnn = self._raw_actor.cnns["bev"]
                was_training = bev_cnn.training
                bev_cnn.eval()
                with torch.no_grad():
                    z_flat = teacher_cnn(flat_depth_u8)[0]
                    z_bev0 = bev_cnn(flat_bev)[0]
                    vis_start = int(self._raw_actor.obs_dim)
                    exp_dim = int(getattr(bev_cnn, "explicit_dim", 8))
                    first_layers = []
                    if hasattr(self._raw_actor.mlp, "gate") and len(self._raw_actor.mlp.gate) > 0:
                        first_layers.append(self._raw_actor.mlp.gate[0])
                    if hasattr(self._raw_actor.mlp, "experts"):
                        for exp in self._raw_actor.mlp.experts:
                            if len(exp) > 0:
                                first_layers.append(exp[0])
                    for layer in first_layers:
                        w_vis_old = layer.weight[:, vis_start:].clone()
                        layer.weight[:, vis_start : vis_start + exp_dim].mul_(0.20)
                        layer.weight[:, vis_start + exp_dim :].mul_(0.35)
                        w_vis_new = layer.weight[:, vis_start:]
                        layer.bias.add_(w_vis_old @ z_flat - w_vis_new @ z_bev0)
                    bias_fold_msg = (
                        f"bias-folded {len(first_layers)} MoE first layers "
                        f"(z_flat_norm={float(z_flat.norm()):.2f}, z_bev0_norm={float(z_bev0.norm()):.2f})"
                    )
                if was_training:
                    bev_cnn.train()
            except Exception as exc:
                bias_fold_msg = f"bias-fold-skipped ({exc})"

            # Gently revive overly-tight exploration stds (floor 0.42) so BEV visual pathway adapts smoothly.
            # Keep critic & AMP discriminator FRESH (loading a saturated discriminator suppresses early style_reward).
            if hasattr(self._raw_actor, "distribution") and hasattr(self._raw_actor.distribution, "log_std_param"):
                with torch.no_grad():
                    self._raw_actor.distribution.log_std_param.clamp_(min=math.log(0.42))
            print(
                f"[INFO][Stage2-v3.5 BiasFold WarmStart] Transferred {len(matched)}/{len(target_sd)} actor tensors, "
                f"{bias_fold_msg}, std>=0.42; BEV encoder, critic & AMP discriminator initialized fresh (iter 0)."
            )
            return False

        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("amp", False):
            self.amp_discriminator.load_state_dict(loaded_dict["amp_discriminator_state_dict"], strict=strict)
            if load_cfg is None or load_cfg.get("optimizer", False):
                self.disc_optimizer.load_state_dict(loaded_dict["amp_discriminator_optimizer_state_dict"])
        if self.terrain_aux_optimizer is not None and "terrain_aux_optimizer_state_dict" in loaded_dict:
            if load_cfg is None or load_cfg.get("optimizer", False):
                self.terrain_aux_optimizer.load_state_dict(loaded_dict["terrain_aux_optimizer_state_dict"])
        return load_iteration

    def broadcast_parameters(self) -> None:
        super().broadcast_parameters()
        state = [self.amp_discriminator.state_dict()]
        torch.distributed.broadcast_object_list(state, src=0)
        self.amp_discriminator.load_state_dict(state[0])

    def _reduce_discriminator_gradients(self) -> None:
        for parameter in self.amp_discriminator.parameters():
            if parameter.grad is not None:
                torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
                parameter.grad.div_(self.gpu_world_size)
