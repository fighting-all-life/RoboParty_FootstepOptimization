# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Parkour AMP environment wiring MultiRewardCfg and optional training-time CBF-RL safety filter."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import VecEnvStepReturn

from robolab.tasks.manager_based.amp.amp_env import AmpEnv
from robolab.tasks.manager_based.parkour.managers import DummyRewardCfg, MultiRewardCfg, MultiRewardManager


def _reward_dict_to_vector(rew: dict[str, torch.Tensor]) -> torch.Tensor:
    """Stack multi-group rewards for RSL-RL, which expects a tensor (usually one column)."""
    tensors = tuple(rew.values())
    if not tensors:
        raise ValueError("MultiRewardManager produced an empty reward dict.")
    out = torch.stack(tensors, dim=-1)
    return out.squeeze(-1) if out.shape[-1] == 1 else out


class ParkourEnv(AmpEnv):
    """Parkour AMP environment with MultiRewardManager and optional training-time closed-form CBF filter.

    When ``cfg.cbf_filter`` is present and ``cfg.cbf_filter.enabled`` is True, applies the
    closed-form single-constraint CBF-QP safety filter (arXiv:2510.14959v6 Eq. 20) strictly to
    the 6-DoF swing leg during training, while leaving the stance leg and upper body untouched
    and preserving the unfiltered policy action in the caller's buffer for PPO updates.
    """

    def load_managers(self):
        reward_group_cfg = None
        if isinstance(self.cfg.rewards, MultiRewardCfg):
            reward_group_cfg = self.cfg.rewards
            self.cfg.rewards = DummyRewardCfg()

        super().load_managers()

        if reward_group_cfg is not None:
            self.cfg.rewards = reward_group_cfg
            self.reward_manager = MultiRewardManager(self.cfg.rewards, self)
            print("[INFO] Multi Reward Manager: ", self.reward_manager)

        self._cbf_reward_buf: torch.Tensor | None = None
        self._cbf_initialized: bool = False
        self._cbf_leg_specs: list[dict] = []

    def _init_cbf_filter(self) -> None:
        """Resolve swing-leg joint/body indices and local axes once on first step."""
        self._cbf_initialized = True
        cbf_cfg = getattr(self.cfg, "cbf_filter", None)
        if cbf_cfg is None or not getattr(cbf_cfg, "enabled", False):
            return

        asset = self.scene["robot"]
        vol_sensor = self.scene.sensors[cbf_cfg.volume_sensor_name]
        contact_sensor = self.scene.sensors[cbf_cfg.contact_sensor_name]
        action_term = self.action_manager.get_term("joint_pos")

        # Map joint name -> action column index
        action_joint_names = list(action_term._joint_names) if hasattr(action_term, "_joint_names") else list(asset.joint_names)
        action_idx_map = {name: i for i, name in enumerate(action_joint_names)}
        sim_joint_idx_map = {name: i for i, name in enumerate(asset.joint_names)}
        sim_body_idx_map = {name: i for i, name in enumerate(asset.body_names)}
        vol_body_idx_map = {name: i for i, name in enumerate(vol_sensor.body_names)}
        contact_body_idx_map = {name: i for i, name in enumerate(contact_sensor.body_names)}

        self._cbf_leg_specs = []
        for leg_cfg in cbf_cfg.legs:
            foot_body = leg_cfg["foot_body"]
            joint_names = leg_cfg["joint_names"]
            body_names = leg_cfg["body_names"]
            axes_local = torch.tensor(leg_cfg["local_axes"], device=self.device, dtype=torch.float32)  # (6, 3)

            self._cbf_leg_specs.append(
                {
                    "vol_body_idx": vol_body_idx_map[foot_body],
                    "contact_body_idx": contact_body_idx_map[foot_body],
                    "action_ids": torch.tensor(
                        [action_idx_map[n] for n in joint_names], device=self.device, dtype=torch.long
                    ),
                    "sim_joint_ids": torch.tensor(
                        [sim_joint_idx_map[n] for n in joint_names], device=self.device, dtype=torch.long
                    ),
                    "sim_body_ids": torch.tensor(
                        [sim_body_idx_map[n] for n in body_names], device=self.device, dtype=torch.long
                    ),
                    "axes_local": axes_local,
                }
            )
        self._cbf_reward_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        print(
            f"[INFO] CBF-RL swing-leg training filter enabled: "
            f"r_cyl={cbf_cfg.cylinder_radius:.3f}m, margin_xy={cbf_cfg.margin_xy:.3f}m, "
            f"margin_z={cbf_cfg.margin_z:.3f}m, tau_res={cbf_cfg.tau_res:.3f}s, alpha={cbf_cfg.alpha:.1f}"
        )

    def _apply_swing_cbf_filter(self, action: torch.Tensor) -> torch.Tensor:
        """Apply closed-form CBF-QP projection to swing leg joints and cache bounded CBF reward."""
        cbf_cfg = getattr(self.cfg, "cbf_filter", None)
        if cbf_cfg is None or not getattr(cbf_cfg, "enabled", False):
            self._cbf_reward_buf = None
            return action

        if not self._cbf_initialized:
            self._init_cbf_filter()
        if not self._cbf_leg_specs:
            self._cbf_reward_buf = None
            return action

        asset = self.scene["robot"]
        vol_sensor = self.scene.sensors[cbf_cfg.volume_sensor_name]
        contact_sensor = self.scene.sensors[cbf_cfg.contact_sensor_name]
        action_term = self.action_manager.get_term("joint_pos")

        # Never mutate caller's action tensor (PPO stores unfiltered policy action per CBF-RL Alg. 1)
        action_exec = action.clone()
        r_cbf_total = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

        pen_off_all = vol_sensor.data.penetration_offset  # (N, B, P, 3)
        pts_pos_all = vol_sensor.data.points_pos_w  # (N, B, P, 3)
        pts_vel_all = vol_sensor.data.points_vel_w  # (N, B, P, 3)
        contact_forces_all = contact_sensor.data.net_normal_forces_w.torch  # (N, B_all, 3)

        body_pos_w = asset.data.body_pos_w.torch  # (N, B_robot, 3)
        body_quat_w = asset.data.body_quat_w.torch  # (N, B_robot, 4)
        joint_pos = asset.data.joint_pos.torch  # (N, J_robot)

        # Action scale and default offset (supports scalar or tensor _scale/_offset)
        scale_raw = action_term._scale
        offset_raw = action_term._offset
        step_dt = float(self.step_dt)

        for spec in self._cbf_leg_specs:
            v_idx = spec["vol_body_idx"]
            c_idx = spec["contact_body_idx"]
            a_ids = spec["action_ids"]
            j_ids = spec["sim_joint_ids"]
            b_ids = spec["sim_body_ids"]
            axes_local = spec["axes_local"]  # (6, 3)

            pen_off = pen_off_all[:, v_idx, :, :]  # (N, P, 3)
            pen_depth = torch.norm(pen_off, dim=-1)  # (N, P)
            max_pen, crit_idx = pen_depth.max(dim=-1)  # (N,)

            in_contact = torch.norm(contact_forces_all[:, c_idx, :], dim=-1) > cbf_cfg.contact_threshold
            active = (max_pen > 1e-4) & (~in_contact)  # Only filter SWING leg near an edge
            min_lvl = int(getattr(cbf_cfg, "min_terrain_level", 0))
            if min_lvl > 0 and hasattr(self.scene.terrain, "terrain_levels"):
                active = active & (self.scene.terrain.terrain_levels >= min_lvl)
            if not torch.any(active):
                continue

            idx_exp = crit_idx.view(-1, 1, 1).expand(-1, 1, 3)
            crit_off = torch.gather(pen_off, dim=1, index=idx_exp).squeeze(1)  # (N, 3)
            crit_pos = torch.gather(pts_pos_all[:, v_idx, :, :], dim=1, index=idx_exp).squeeze(1)  # (N, 3)
            crit_vel = torch.gather(pts_vel_all[:, v_idx, :, :], dim=1, index=idx_exp).squeeze(1)  # (N, 3)

            # Outward safe unit normal (kernels.py defines penetration_offset pointing from point -> edge)
            n_safe = -crit_off / (max_pen.unsqueeze(-1) + 1e-8)  # (N, 3)
            dist_edge = cbf_cfg.cylinder_radius - max_pen  # (N,)

            # RSS-corrected dynamic safety margin (35-deg projection + residual latency term)
            n_xy = torch.norm(n_safe[:, :2], dim=-1)
            n_z = torch.abs(n_safe[:, 2])
            base_margin = torch.sqrt(
                (cbf_cfg.margin_xy * n_xy).square() + (cbf_cfg.margin_z * n_z).square() + 1e-10
            )
            approach_speed = torch.clamp(-torch.sum(crit_vel * n_safe, dim=-1), min=0.0)
            dyn_margin = torch.clamp(
                base_margin + approach_speed * cbf_cfg.tau_res,
                min=cbf_cfg.min_margin,
                max=cbf_cfg.max_margin,
            )
            h_val = dist_edge - dyn_margin  # (N,)

            # Exact 6-DoF leg geometric Jacobian: J_j = w_j x (p_crit - p_j)
            p_j = body_pos_w[:, b_ids, :]  # (N, 6, 3)
            q_j = body_quat_w[:, b_ids, :]  # (N, 6, 3->4)
            axes_exp = axes_local.unsqueeze(0).expand(self.num_envs, -1, -1)
            w_j = math_utils.quat_apply(q_j.reshape(-1, 4), axes_exp.reshape(-1, 3)).view(self.num_envs, 6, 3)
            r_j = crit_pos.unsqueeze(1) - p_j  # (N, 6, 3)
            jac_lin = torch.linalg.cross(w_j, r_j, dim=-1)  # (N, 6, 3)

            # Barrier gradient in 6-DoF joint space: a_k = n_safe^T @ J
            a_k = torch.sum(jac_lin * n_safe.unsqueeze(1), dim=-1)  # (N, 6)
            a_norm_sq = torch.sum(a_k.square(), dim=-1)  # (N,)

            # Proposed joint target & velocity from policy action
            if isinstance(scale_raw, torch.Tensor):
                a_scale = scale_raw[:, a_ids] if scale_raw.ndim == 2 else scale_raw[a_ids].unsqueeze(0)
            else:
                a_scale = float(scale_raw)
            if isinstance(offset_raw, torch.Tensor):
                q_off = offset_raw[:, a_ids] if offset_raw.ndim == 2 else offset_raw[a_ids].unsqueeze(0)
            else:
                q_off = float(offset_raw)

            q_des_policy = q_off + a_scale * action[:, a_ids]
            v_policy = (q_des_policy - joint_pos[:, j_ids]) / step_dt  # (N, 6)

            # CBF condition: c_k = a_k^T v_policy + alpha * h >= 0
            c_k = torch.sum(a_k * v_policy, dim=-1) + cbf_cfg.alpha * h_val  # (N,)
            viol = active & (c_k < 0.0) & (a_norm_sq > 1e-6)

            # Closed-form minimum-norm projection (CBF-RL Eq. 20)
            step_gain = torch.where(viol, -c_k / (a_norm_sq + 1e-4), torch.zeros_like(c_k))
            delta_q = torch.clamp(
                (step_gain.unsqueeze(-1) * a_k) * step_dt,
                min=-cbf_cfg.max_joint_correction,
                max=cbf_cfg.max_joint_correction,
            )  # (N, 6)

            if cbf_cfg.apply_action_filter and torch.any(viol):
                action_exec[:, a_ids] = action_exec[:, a_ids] + delta_q / a_scale

            # Bounded CBF-RL reward (Eq. 22-23): violation + exp(-||dq||^2 / sigma^2) - 1
            c_pen = torch.clamp(torch.minimum(c_k, torch.zeros_like(c_k)), min=-2.0, max=0.0)
            dq_norm_sq = torch.sum(delta_q.square(), dim=-1)
            corr_pen = torch.exp(-dq_norm_sq / (cbf_cfg.reward_sigma**2)) - 1.0
            r_cbf_total = r_cbf_total + (c_pen + corr_pen) * active.float()

        self._cbf_reward_buf = r_cbf_total
        return action_exec

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        action_exec = self._apply_swing_cbf_filter(action)
        obs, rew, terminated, truncated, extras = super().step(action_exec)
        if isinstance(rew, dict):
            rew = _reward_dict_to_vector(rew)
            self.reward_buf = rew
        return obs, rew, terminated, truncated, extras
