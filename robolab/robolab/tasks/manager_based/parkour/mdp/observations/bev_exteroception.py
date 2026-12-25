# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-2 GPU-vectorized Orbbec Gemini 335 depth -> gravity-aligned 2.5D local BEV observation.

Features:
  - Exact calibrated Gemini 335 pinhole back-projection into torso_link using nominal T_torso_depth
    (matching G1_EDU_Gemini335_相机参数.md; simulated extrinsic perturbations naturally create
    realistic calibration noise for Sim2Real robustness).
  - Gravity alignment via IMU roll/pitch (decouples torso sway from elevation) and lowest-foot
    proprioceptive sole zeroing (flat stance floor is always z = 0.0 m).
  - Short-term sliding-window memory (~0.8 s via F.grid_sample + exponential decay) to fill the
    0.67 m near-field blind spot directly under the head-mounted 35-deg camera without LiDAR.
  - 6-channel output F_BEV in R^{6 x H_x x W_y}:
      [max_z, min_z, mean_z, range_z, valid_density, eroded_safe_tread (PolygMap-inspired)].
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# Exact calibrated T_torso_color and factory T_color_depth from G1_EDU_Gemini335_相机参数.md
_T_TORSO_COLOR = (
    (0.0, -0.5735761644, 0.8191522347, 0.101633),
    (-1.0, 0.0, 0.0, 0.0),
    (0.0, -0.8191522347, -0.5735761644, 0.402900),
    (0.0, 0.0, 0.0, 1.0),
)
_T_COLOR_DEPTH = (
    (0.999992490, 0.000836696, -0.003780913, -0.014053206),
    (-0.000841403, 0.999998868, -0.001243481, 0.000026480),
    (0.003779868, 0.001246653, 0.999992073, -0.001867472),
    (0.0, 0.0, 0.0, 1.0),
)


def _camera_output_tensor(sensor, data_type: str) -> torch.Tensor:
    output = sensor.data.output[data_type]
    return output.torch if hasattr(output, "torch") else output


def _quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """Create world-Z yaw quaternions matching IsaacLab's (w, x, y, z) or (x, y, z, w) via quat_from_euler_xyz."""
    zeros = torch.zeros_like(yaw)
    return math_utils.quat_from_euler_xyz(zeros, zeros, yaw)


class gemini335_local_bev(ManagerTermBase):
    """Robot-centric gravity-aligned 2.5D BEV grid with short-term sliding-window memory."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.sensor_cfg: SceneEntityCfg = params.get("sensor_cfg", SceneEntityCfg("camera"))
        self.asset_cfg: SceneEntityCfg = params.get("asset_cfg", SceneEntityCfg("robot"))
        self.data_type: str = params.get("data_type", "distance_to_image_plane_noised_history")
        self.camera_mode: str = params.get("camera_mode", "raw_depth")
        self.depth_min: float = float(params.get("depth_min", 0.15))
        self.depth_max: float = float(params.get("depth_max", 3.0))
        self.delayed_frame_ranges: tuple[int, int] = tuple(params.get("delayed_frame_ranges", (1, 3)))

        # BEV grid geometry: x forward [-0.30, +1.70] m (50 cells), y left [-0.50, +0.50] m (25 cells)
        self.x_min: float = float(params.get("x_min", -0.30))
        self.x_max: float = float(params.get("x_max", 1.70))
        self.y_min: float = float(params.get("y_min", -0.50))
        self.y_max: float = float(params.get("y_max", 0.50))
        self.resolution: float = float(params.get("resolution", 0.04))
        self.nx: int = int(round((self.x_max - self.x_min) / self.resolution))
        self.ny: int = int(round((self.y_max - self.y_min) / self.resolution))
        self.z_clip: float = float(params.get("z_clip", 0.80))
        self.foot_height_offset: float = float(params.get("foot_height_offset", 0.035))

        # Sliding-window memory decay (0.94^40 ~= 0.08 -> ~0.8 s effective window at 50 Hz)
        self.memory_decay: float = float(params.get("memory_decay", 0.94))
        self.odom_noise_std_xy: float = float(params.get("odom_noise_std_xy", 0.002))
        self.odom_noise_std_yaw: float = float(params.get("odom_noise_std_yaw", 0.003))
        self.flat_range_thresh: float = float(params.get("flat_range_thresh", 0.025))
        self.flat_grad_thresh: float = float(params.get("flat_grad_thresh", 0.025))

        sensor = env.scene.sensors[self.sensor_cfg.name]
        pat = sensor.cfg.pattern_cfg
        self.img_h: int = int(pat.height)
        self.img_w: int = int(pat.width)
        h_ap = float(pat.horizontal_aperture)
        v_ap = float(pat.vertical_aperture)

        # Build calibrated optical -> torso transform
        t_tc = torch.tensor(_T_TORSO_COLOR, device=self.device, dtype=torch.float32)
        if self.camera_mode == "raw_depth":
            t_cd = torch.tensor(_T_COLOR_DEPTH, device=self.device, dtype=torch.float32)
            t_cam = t_tc @ t_cd
        else:
            t_cam = t_tc
        rot_cam = t_cam[:3, :3]  # (3, 3)
        trans_cam = t_cam[:3, 3]  # (3,)

        # Precompute unit rays in torso frame for every (v, u) pixel: p_torso = d * dir_torso + trans_cam
        u = (torch.arange(self.img_w, device=self.device, dtype=torch.float32) + 0.5) / self.img_w - 0.5
        v = (torch.arange(self.img_h, device=self.device, dtype=torch.float32) + 0.5) / self.img_h - 0.5
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        rays_opt = torch.stack((uu * h_ap, vv * v_ap, torch.ones_like(uu)), dim=-1).reshape(-1, 3)  # (HW, 3)
        self._ray_dirs_torso = rays_opt @ rot_cam.T  # (HW, 3)
        self._cam_trans_torso = trans_cam.view(1, 1, 3)  # (1, 1, 3)

        # Resolve torso and foot body indices
        asset = env.scene[self.asset_cfg.name]
        body_map = {name: i for i, name in enumerate(asset.body_names)}
        self._torso_idx = body_map["torso_link"]
        self._lfoot_idx = body_map["left_ankle_roll_link"]
        self._rfoot_idx = body_map["right_ankle_roll_link"]

        # Precompute BEV cell center coordinates in robot-centric frame (H=nx, W=ny)
        xs = self.x_min + (torch.arange(self.nx, device=self.device, dtype=torch.float32) + 0.5) * self.resolution
        # Note: y_idx=0 -> y_max (left), y_idx=ny-1 -> y_min (right) so torch.flip(dims=(-1,)) mirrors left<->right cleanly!
        ys = self.y_max - (torch.arange(self.ny, device=self.device, dtype=torch.float32) + 0.5) * self.resolution
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")  # (nx, ny)
        self._grid_x = grid_x  # (nx, ny)
        self._grid_y = grid_y  # (nx, ny)

        # Persistent per-env memory buffers: [max_z, min_z, mean_z, weight]
        self._mem = torch.zeros((self.num_envs, 4, self.nx, self.ny), device=self.device, dtype=torch.float32)
        self._prev_pos_w = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self._prev_yaw = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._prev_foot_z = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self._has_prev = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._frame_delays = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Forward corridor mask for ground-truth BEV validity confidence (x in [0.0, 1.2] m, |y| <= 0.30 m)
        self._fwd_corr_mask = (
            (self._grid_x >= 0.0) & (self._grid_x <= 1.2) & (torch.abs(self._grid_y) <= 0.30)
        )  # (nx, ny)

        self.reset()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._mem[env_ids] = 0.0
        self._has_prev[env_ids] = False
        lo, hi = self.delayed_frame_ranges
        if hi > lo:
            self._frame_delays[env_ids] = torch.randint(lo, hi + 1, (len(env_ids),), device=self.device)
        else:
            self._frame_delays[env_ids] = lo

    def _warp_memory(
        self,
        cur_pos_w: torch.Tensor,
        cur_yaw: torch.Tensor,
        cur_foot_z: torch.Tensor,
    ) -> None:
        """Transform previous local BEV memory into current robot-centric frame via grid_sample."""
        valid_prev = self._has_prev
        if not torch.any(valid_prev):
            return

        # Displacement from previous robot frame to current robot frame
        dp_w = cur_pos_w - self._prev_pos_w  # (N, 3)
        dyaw = cur_yaw - self._prev_yaw
        if self.odom_noise_std_xy > 0.0:
            dp_w = dp_w + torch.randn_like(dp_w) * self.odom_noise_std_xy
        if self.odom_noise_std_yaw > 0.0:
            dyaw = dyaw + torch.randn_like(dyaw) * self.odom_noise_std_yaw

        # Express current cell centers (grid_x, grid_y) in previous robot frame
        # p_world = cur_pos + R(cur_yaw) p_cur
        # p_prev  = R(-prev_yaw) (p_world - prev_pos) = R(-prev_yaw) dp_w + R(dyaw) p_cur
        cos_p = torch.cos(self._prev_yaw)
        sin_p = torch.sin(self._prev_yaw)
        t_prev_x = (cos_p * dp_w[:, 0] + sin_p * dp_w[:, 1]).view(-1, 1, 1)
        t_prev_y = (-sin_p * dp_w[:, 0] + cos_p * dp_w[:, 1]).view(-1, 1, 1)

        cos_d = torch.cos(dyaw).view(-1, 1, 1)
        sin_d = torch.sin(dyaw).view(-1, 1, 1)
        gx = self._grid_x.unsqueeze(0)  # (1, nx, ny)
        gy = self._grid_y.unsqueeze(0)  # (1, nx, ny)

        x_in_prev = t_prev_x + cos_d * gx - sin_d * gy
        y_in_prev = t_prev_y + sin_d * gx + cos_d * gy

        # Map (x_in_prev, y_in_prev) to normalized grid_sample coords (u_norm along W=ny/y, v_norm along H=nx/x)
        # Recall: y_idx=0 -> y_max, y_idx=ny-1 -> y_min
        u_norm = 2.0 * (self.y_max - y_in_prev) / (self.y_max - self.y_min) - 1.0
        v_norm = 2.0 * (x_in_prev - self.x_min) / (self.x_max - self.x_min) - 1.0
        sample_grid = torch.stack((u_norm, v_norm), dim=-1)  # (N, nx, ny, 2)

        warped = F.grid_sample(
            self._mem,
            sample_grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )
        # Shift stored heights by change in foot-plane reference height
        dz_ref = (self._prev_foot_z - cur_foot_z).view(-1, 1, 1, 1)
        has_w = (warped[:, 3:4] > 1e-3).float()
        warped[:, 0:3] = (warped[:, 0:3] + dz_ref).clamp(-self.z_clip, self.z_clip) * has_w
        warped[:, 3:4] = warped[:, 3:4] * self.memory_decay

        mask = valid_prev.view(-1, 1, 1, 1)
        self._mem = torch.where(mask, warped, torch.zeros_like(self._mem))

    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        data_type: str = "distance_to_image_plane_noised_history",
        camera_mode: str = "raw_depth",
        depth_min: float = 0.15,
        depth_max: float = 3.0,
        delayed_frame_ranges: tuple[int, int] = (1, 3),
        x_min: float = -0.30,
        x_max: float = 1.70,
        y_min: float = -0.50,
        y_max: float = 0.50,
        resolution: float = 0.04,
        z_clip: float = 0.80,
        foot_height_offset: float = 0.035,
        memory_decay: float = 0.94,
        odom_noise_std_xy: float = 0.002,
        odom_noise_std_yaw: float = 0.003,
        flat_range_thresh: float = 0.025,
        flat_grad_thresh: float = 0.025,
    ) -> torch.Tensor:
        sensor = env.scene.sensors[self.sensor_cfg.name]
        asset = env.scene[self.asset_cfg.name]

        # 1. Fetch metric depth frame (with per-env frame delay if history is used)
        if self.data_type.endswith("_history"):
            hist = _camera_output_tensor(sensor, self.data_type)  # (N, T, H, W) or (N, T, H, W, 1)
            if hist.ndim == 5:
                hist = hist.squeeze(-1)
            t_len = hist.shape[1]
            frame_idx = (t_len - 1 - self._frame_delays).clamp(0, t_len - 1)
            env_idx = torch.arange(self.num_envs, device=self.device)
            depth = hist[env_idx, frame_idx]  # (N, H, W)
        else:
            depth = _camera_output_tensor(sensor, self.data_type)
            if depth.ndim == 4:
                depth = depth.squeeze(-1)

        # 2. Compute current gravity-aligned torso pose and foot-plane reference height
        torso_pos_w = asset.data.body_pos_w.torch[:, self._torso_idx, :]  # (N, 3)
        torso_quat_w = asset.data.body_quat_w.torch[:, self._torso_idx, :]  # (N, 4)
        lfoot_z = asset.data.body_pos_w.torch[:, self._lfoot_idx, 2] - self.foot_height_offset
        rfoot_z = asset.data.body_pos_w.torch[:, self._rfoot_idx, 2] - self.foot_height_offset
        foot_ref_z = torch.minimum(lfoot_z, rfoot_z)  # (N,)

        ex = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        ex[:, 0] = 1.0
        fwd_w = math_utils.quat_apply(torso_quat_w, ex)
        torso_yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])  # (N,)

        # Warp previous short-term memory into current robot frame
        self._warp_memory(torso_pos_w, torso_yaw, foot_ref_z)

        # 3. Back-project valid depth pixels into gravity-aligned robot frame (origin at torso XY, z=0 at lowest foot sole)
        d_flat = depth.reshape(self.num_envs, -1)  # (N, HW)
        valid = torch.isfinite(d_flat) & (d_flat > self.depth_min + 0.01) & (d_flat < self.depth_max - 0.02)

        pts_torso = d_flat.unsqueeze(-1) * self._ray_dirs_torso.unsqueeze(0) + self._cam_trans_torso  # (N, HW, 3)
        q_yaw_inv = math_utils.quat_inv(_quat_from_yaw(torso_yaw))
        q_rp = math_utils.quat_mul(q_yaw_inv, torso_quat_w)  # strips world yaw, retains exact roll & pitch
        q_rp_exp = q_rp.unsqueeze(1).expand(-1, pts_torso.shape[1], -1)
        pts_aligned = math_utils.quat_apply(q_rp_exp.reshape(-1, 4), pts_torso.reshape(-1, 3)).view_as(pts_torso)

        px = pts_aligned[..., 0]
        py = pts_aligned[..., 1]
        pz = (pts_aligned[..., 2] + (torso_pos_w[:, 2] - foot_ref_z).unsqueeze(-1)).clamp(-self.z_clip, self.z_clip)

        # 4. Rasterize onto (nx, ny) BEV grid using vectorized scatter_reduce
        ix = torch.floor((px - self.x_min) / self.resolution).long()
        iy = torch.floor((self.y_max - py) / self.resolution).long()
        in_bounds = valid & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

        num_cells = self.nx * self.ny
        cell_idx = (ix.clamp(0, self.nx - 1) * self.ny + iy.clamp(0, self.ny - 1))  # (N, HW)

        cur_count = torch.zeros((self.num_envs, num_cells), device=self.device, dtype=torch.float32)
        cur_sum = torch.zeros((self.num_envs, num_cells), device=self.device, dtype=torch.float32)
        cur_max = torch.full((self.num_envs, num_cells), -10.0, device=self.device, dtype=torch.float32)
        cur_min = torch.full((self.num_envs, num_cells), 10.0, device=self.device, dtype=torch.float32)

        in_f = in_bounds.float()
        cur_count.scatter_add_(1, cell_idx, in_f)
        cur_sum.scatter_add_(1, cell_idx, pz * in_f)
        cur_max.scatter_reduce_(1, cell_idx, torch.where(in_bounds, pz, torch.full_like(pz, -10.0)), reduce="amax", include_self=True)
        cur_min.scatter_reduce_(1, cell_idx, torch.where(in_bounds, pz, torch.full_like(pz, 10.0)), reduce="amin", include_self=True)

        cur_count = cur_count.view(self.num_envs, self.nx, self.ny)
        cur_sum = cur_sum.view(self.num_envs, self.nx, self.ny)
        cur_max = cur_max.view(self.num_envs, self.nx, self.ny)
        cur_min = cur_min.view(self.num_envs, self.nx, self.ny)
        has_cur = cur_count > 0.5
        cur_mean = torch.where(has_cur, cur_sum / cur_count.clamp(min=1.0), torch.zeros_like(cur_sum))

        # 5. Fuse current observation with warped memory
        mem_max = self._mem[:, 0]
        mem_min = self._mem[:, 1]
        mem_mean = self._mem[:, 2]
        mem_w = self._mem[:, 3]
        has_mem = mem_w > 0.05

        fused_w = mem_w + cur_count
        fused_mean = torch.where(
            has_cur & has_mem,
            (mem_mean * mem_w + cur_sum) / fused_w.clamp(min=1e-4),
            torch.where(has_cur, cur_mean, mem_mean),
        )
        fused_max = torch.where(
            has_cur & has_mem,
            torch.maximum(cur_max, mem_max),
            torch.where(has_cur, cur_max, mem_max),
        )
        fused_min = torch.where(
            has_cur & has_mem,
            torch.minimum(cur_min, mem_min),
            torch.where(has_cur, cur_min, mem_min),
        )
        has_any = has_cur | has_mem
        fused_max = torch.where(has_any, fused_max, torch.zeros_like(fused_max))
        fused_min = torch.where(has_any, fused_min, torch.zeros_like(fused_min))
        fused_mean = torch.where(has_any, fused_mean, torch.zeros_like(fused_mean))

        self._mem[:, 0] = fused_max
        self._mem[:, 1] = fused_min
        self._mem[:, 2] = fused_mean
        self._mem[:, 3] = fused_w.clamp(max=12.0)

        self._prev_pos_w = torso_pos_w.clone()
        self._prev_yaw = torso_yaw.clone()
        self._prev_foot_z = foot_ref_z.clone()
        self._has_prev[:] = True

        # 6. Assemble 6-channel BEV tensor + PolygMap morphological safe-tread erosion channel
        range_z = (fused_max - fused_min).clamp(0.0, 0.5) * has_any.float()
        valid_density = (fused_w / 6.0).clamp(0.0, 1.0)

        # Local elevation gradient (3x3 max - min on fused_mean) + 3x3 morphological erosion
        mean_4d = fused_mean.unsqueeze(1)
        nb_max = F.max_pool2d(mean_4d, kernel_size=3, stride=1, padding=1)
        nb_min = -F.max_pool2d(-mean_4d, kernel_size=3, stride=1, padding=1)
        local_grad = (nb_max - nb_min).squeeze(1)

        flat_cell = (
            (valid_density > 0.15)
            & (range_z < self.flat_range_thresh)
            & (local_grad < self.flat_grad_thresh)
        ).float().unsqueeze(1)
        # 3x3 min-pool erosion -> shrinks unsafe borders inward by 1 cell (~4 cm)
        eroded_safe = (-F.max_pool2d(-flat_cell, kernel_size=3, stride=1, padding=1)).squeeze(1)

        # Cache forward-corridor BEV confidence for terrain_gt supervision
        corr_mask = self._fwd_corr_mask.unsqueeze(0).float()
        env._bev_valid_conf = (
            (valid_density * corr_mask).sum(dim=(1, 2)) / corr_mask.sum().clamp(min=1.0)
        ).detach()

        return torch.stack((fused_max, fused_min, fused_mean, range_z, valid_density, eroded_safe), dim=1)
