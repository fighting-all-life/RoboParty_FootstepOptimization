# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-2 GPU-vectorized Orbbec Gemini 335 depth -> Spatially Rolling Local 2.5D Elevation Map.

Replaces the legacy fixed-time-window (0.8 s) memory with a lightweight, drift-resilient
spatially rolling local elevation map (50 x 25 cells @ 4 cm, x in [-0.30, +1.70] m,
y in [-0.50, +0.50] m) maintaining only 3 per-env caches:
  1. ``bev_z_mem``  [N, 50, 25]: fused local elevation map in gravity-aligned pelvis frame.
  2. ``bev_conf``   [N, 50, 25]: per-cell confidence in [0, 1] (1.0 in FOV, distance-decayed in blind spot).
  3. ``prev_odom``  [N, 4]     : previous gravity-aligned pelvis pose (x, y, z, yaw).

Per-step 4-stage update pipeline:
  1. Single-step pelvis pose delta (dx, dy, dz, dyaw) + realistic short-horizon odometry noise
     (1.5% proportional translation drift + +/-0.2 deg yaw jitter during training; 0 in play).
  2. Stationary freeze gate: ds = sqrt(dx^2 + dy^2 + dz^2) + 0.3 * |dyaw|.
     If ds < 2 mm, skip map rolling/resampling and freeze blind-spot confidence (prevents 50 Hz
     blurring of sharp stair edges and forgetting under-foot stairs while standing still).
  3. Spatial rolling & fusion (when ds >= 2 mm):
     - Warp (bev_z_mem, bev_conf) by (-dx, -dy, -dyaw) with ``grid_sample(..., mode="nearest",
       padding_mode="zeros")`` to keep crisp step risers and auto-evict cells behind x < -0.30 m;
       subtract dz uniformly from valid heights.
     - Current-frame valid cells: blend 0.7 * new + 0.3 * old if |new - old| < 3 cm, else
       immediately overwrite with new observation (prevents ghosting); set bev_conf = 1.0.
     - Blind-spot cells: retain warped elevation and decay confidence by travel distance
       ``bev_conf *= exp(-ds / 1.5)`` (still ~0.61 after 0.75 m of forward walking).
  4. Post-processing into 6 x 50 x 25 BEV (foot-sole zeroed):
     - Valid-aware 3x3 median filter on bev_z_mem to remove isolated bad depth pixels;
     - Local flatness mask (|dz| <= 1.8 cm & bev_conf > 0.15) -> 3x3 morphological erosion
       (Channel 5 safe tread core);
     - Stack [z_local_max, z_local_min, z_median, local_dz, bev_conf, eroded_safe].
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
    """Create world-Z yaw quaternions via IsaacLab's quat_from_euler_xyz."""
    zeros = torch.zeros_like(yaw)
    return math_utils.quat_from_euler_xyz(zeros, zeros, yaw)


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angle in radians to [-pi, pi]."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _valid_aware_3x3_stats(
    z_grid: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 3x3 valid-only median, max, and min without empty-cell contamination.

    Args:
        z_grid: Elevation tensor of shape ``(N, H, W)``.
        valid_mask: Boolean validity mask of shape ``(N, H, W)``.

    Returns:
        ``(z_med, z_max, z_min)`` each of shape ``(N, H, W)``, zeroed where ``~valid_mask``.
    """
    bsz, h, w = z_grid.shape
    z_pad = F.pad(z_grid.unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0)
    v_pad = F.pad(valid_mask.float().unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0)

    patches_z = F.unfold(z_pad, kernel_size=3).view(bsz, 9, h, w)
    patches_v = F.unfold(v_pad, kernel_size=3).view(bsz, 9, h, w) > 0.5

    # Exact median over valid neighbors only: push invalid cells to +inf and pick floor((count - 1) / 2)
    z_for_med = torch.where(patches_v, patches_z, torch.full_like(patches_z, 1e4))
    z_sorted, _ = torch.sort(z_for_med, dim=1)
    valid_cnt = patches_v.sum(dim=1, keepdim=True)  # (N, 1, H, W)
    med_idx = torch.div((valid_cnt - 1).clamp(min=0), 2, rounding_mode="floor")
    z_med = torch.gather(z_sorted, dim=1, index=med_idx).squeeze(1)

    z_max = torch.where(patches_v, patches_z, torch.full_like(patches_z, -1e4)).amax(dim=1)
    z_min = torch.where(patches_v, patches_z, torch.full_like(patches_z, 1e4)).amin(dim=1)

    z_med = torch.where(valid_mask, z_med, torch.zeros_like(z_med))
    z_max = torch.where(valid_mask, z_max, torch.zeros_like(z_max))
    z_min = torch.where(valid_mask, z_min, torch.zeros_like(z_min))
    return z_med, z_max, z_min


class gemini335_local_bev(ManagerTermBase):
    """Robot-centric gravity-aligned 2.5D BEV backed by a spatially rolling local elevation map."""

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

        # Spatial rolling elevation map parameters
        self.freeze_ds_thresh: float = float(params.get("freeze_ds_thresh", 0.002))  # 2 mm stationary freeze gate
        self.yaw_ds_weight: float = float(params.get("yaw_ds_weight", 0.3))          # ds = |dp| + 0.3 * |dyaw|
        self.conf_decay_dist: float = float(params.get("conf_decay_dist", 1.5))      # exp(-ds / 1.5) -> ~0.61 @ 0.75 m
        self.fuse_diff_thresh: float = float(params.get("fuse_diff_thresh", 0.03))   # 3 cm anti-ghosting threshold
        self.fuse_alpha_new: float = float(params.get("fuse_alpha_new", 0.7))        # 0.7 * new + 0.3 * old
        self.odom_trans_drift_ratio: float = float(params.get("odom_trans_drift_ratio", 0.015))  # 1.5% drift
        self.odom_yaw_noise_deg: float = float(params.get("odom_yaw_noise_deg", 0.2))            # +/-0.2 deg
        self.flat_grad_thresh: float = float(params.get("flat_grad_thresh", 0.018))  # |dz| <= 1.8 cm
        self.flat_conf_thresh: float = float(params.get("flat_conf_thresh", 0.15))
        # Self-body occlusion rejection & proprioceptive under-foot reset seeding (100% Sim2Real consistent)
        self.max_terrain_z: float = float(params.get("max_terrain_z", 0.55))
        self.self_mask_x_max: float = float(params.get("self_mask_x_max", 0.25))
        self.self_mask_y_half: float = float(params.get("self_mask_y_half", 0.28))
        self.self_mask_z_min: float = float(params.get("self_mask_z_min", 0.22))
        self.foot_seed_conf: float = float(params.get("foot_seed_conf", 0.65))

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

        # Resolve pelvis, torso, and foot body indices
        asset = env.scene[self.asset_cfg.name]
        body_map = {name: i for i, name in enumerate(asset.body_names)}
        self._pelvis_idx = body_map["pelvis"]
        self._torso_idx = body_map["torso_link"]
        self._lfoot_idx = body_map["left_ankle_roll_link"]
        self._rfoot_idx = body_map["right_ankle_roll_link"]

        # Precompute BEV cell center coordinates in robot-centric frame (H=nx, W=ny)
        xs = self.x_min + (torch.arange(self.nx, device=self.device, dtype=torch.float32) + 0.5) * self.resolution
        # y_idx=0 -> y_max (left), y_idx=ny-1 -> y_min (right) so torch.flip(dims=(-1,)) mirrors left<->right cleanly
        ys = self.y_max - (torch.arange(self.ny, device=self.device, dtype=torch.float32) + 0.5) * self.resolution
        grid_x, grid_y = torch.meshgrid(xs, ys, indexing="ij")  # (nx, ny)
        self._grid_x = grid_x
        self._grid_y = grid_y

        # === 3 Lightweight Spatial Rolling Map Caches ===
        # 1. bev_z_mem: fused elevation relative to pelvis z [N, 50, 25]
        self.bev_z_mem = torch.zeros((self.num_envs, self.nx, self.ny), device=self.device, dtype=torch.float32)
        # 2. bev_conf: per-cell confidence in [0, 1] [N, 50, 25]
        self.bev_conf = torch.zeros((self.num_envs, self.nx, self.ny), device=self.device, dtype=torch.float32)
        # 3. prev_odom: previous gravity-aligned pelvis pose (x, y, z, yaw) [N, 4]
        self.prev_odom = torch.zeros((self.num_envs, 4), device=self.device, dtype=torch.float32)

        self._has_prev = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._frame_delays = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Forward corridor mask for ground-truth BEV validity confidence (x in [0.0, 1.2] m, |y| <= 0.30 m)
        self._fwd_corr_mask = (
            (self._grid_x >= 0.0) & (self._grid_x <= 1.2) & (torch.abs(self._grid_y) <= 0.30)
        )
        # Proprioceptive reset ground seeding across full 0.67 m near-field blind zone (x in [-0.20, +0.72] m)
        # Eliminates the 0.25-0.67 m startup black hole on steps 1-2; live camera immediately overwrites at conf=1.0.
        self._foot_seed_mask = (
            (self._grid_x >= -0.20) & (self._grid_x <= 0.72) & (torch.abs(self._grid_y) <= 0.30)
        )

        self.reset()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)
        self.bev_z_mem[env_ids] = 0.0
        self.bev_conf[env_ids] = 0.0
        self.prev_odom[env_ids] = 0.0
        self._has_prev[env_ids] = False
        lo, hi = self.delayed_frame_ranges
        if hi > lo:
            self._frame_delays[env_ids] = torch.randint(lo, hi + 1, (len(env_ids),), device=self.device)
        else:
            self._frame_delays[env_ids] = lo

    def _roll_spatial_memory(
        self,
        cur_odom: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute Steps 1-3a: pose delta + stationary freeze gate + nearest-neighbor rolling warp.

        Args:
            cur_odom: Current gravity-aligned pelvis pose ``(x, y, z, yaw)`` of shape ``(N, 4)``.

        Returns:
            ``(warped_z, warped_conf, moved_mask, ds)``:
              - ``warped_z``    [N, nx, ny]: rolled & dz-compensated history height (frozen if ``~moved``).
              - ``warped_conf`` [N, nx, ny]: rolled history confidence (NOT yet distance-decayed).
              - ``moved_mask``  [N]        : True for envs with valid history and ``ds >= freeze_ds_thresh``.
              - ``ds``          [N]        : equivalent step motion (meters) for distance-based decay.
        """
        valid_prev = self._has_prev
        if not torch.any(valid_prev):
            self.prev_odom.copy_(cur_odom)
            self._has_prev[:] = True
            zeros_m = torch.zeros_like(self.bev_z_mem)
            return (
                zeros_m,
                zeros_m,
                torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
                torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
            )

        # 1. Compute true pelvis pose increment in previous gravity-aligned robot frame
        dp_w = cur_odom[:, :3] - self.prev_odom[:, :3]  # (N, 3)
        prev_yaw = self.prev_odom[:, 3]
        dyaw_true = _wrap_angle(cur_odom[:, 3] - prev_yaw)

        cos_p = torch.cos(prev_yaw)
        sin_p = torch.sin(prev_yaw)
        dx_b = cos_p * dp_w[:, 0] + sin_p * dp_w[:, 1]
        dy_b = -sin_p * dp_w[:, 0] + cos_p * dp_w[:, 1]
        dz_b = dp_w[:, 2]

        trans_norm = torch.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b + 1e-12)
        ds_true = trans_norm + self.yaw_ds_weight * torch.abs(dyaw_true)

        # 2. Stationary freeze gate: skip rolling & preserve anchor prev_odom when ds < 2 mm
        #    (keeping prev_odom anchored avoids losing sub-threshold slow walking while freezing stand-still)
        moved = valid_prev & (ds_true >= self.freeze_ds_thresh)

        warped_z = self.bev_z_mem
        warped_conf = self.bev_conf
        ds_used = torch.zeros_like(ds_true)

        if torch.any(moved):
            dx_use = dx_b
            dy_use = dy_b
            dz_use = dz_b
            dyaw_use = dyaw_true

            # Superimpose realistic short-horizon leg-odometry noise during training:
            # 1.5% proportional translation drift + +/-0.2 deg yaw jitter
            if self.odom_trans_drift_ratio > 0.0:
                r = self.odom_trans_drift_ratio
                scale_x = 1.0 + (2.0 * torch.rand_like(dx_use) - 1.0) * r
                scale_y = 1.0 + (2.0 * torch.rand_like(dy_use) - 1.0) * r
                scale_z = 1.0 + (2.0 * torch.rand_like(dz_use) - 1.0) * r
                # Small isotropic proportional cross-axis drift bounded within +/-0.5*r * |dp|
                cross = (2.0 * torch.rand((self.num_envs, 3), device=self.device) - 1.0) * (0.5 * r) * trans_norm.unsqueeze(-1)
                dx_use = dx_use * scale_x + cross[:, 0]
                dy_use = dy_use * scale_y + cross[:, 1]
                dz_use = dz_use * scale_z + cross[:, 2]
            if self.odom_yaw_noise_deg > 0.0:
                yaw_rad = math.radians(self.odom_yaw_noise_deg)
                dyaw_use = dyaw_use + (2.0 * torch.rand_like(dyaw_use) - 1.0) * yaw_rad

            ds_used = torch.sqrt(dx_use * dx_use + dy_use * dy_use + dz_use * dz_use + 1e-12) + (
                self.yaw_ds_weight * torch.abs(dyaw_use)
            )

            # 3a. Inverse warp via grid_sample(..., mode="nearest", padding_mode="zeros"):
            #     p_prev = (dx_b, dy_b) + R(dyaw) * p_cur
            cos_d = torch.cos(dyaw_use).view(-1, 1, 1)
            sin_d = torch.sin(dyaw_use).view(-1, 1, 1)
            gx = self._grid_x.unsqueeze(0)
            gy = self._grid_y.unsqueeze(0)

            x_in_prev = dx_use.view(-1, 1, 1) + cos_d * gx - sin_d * gy
            y_in_prev = dy_use.view(-1, 1, 1) + sin_d * gx + cos_d * gy

            u_norm = 2.0 * (self.y_max - y_in_prev) / (self.y_max - self.y_min) - 1.0
            v_norm = 2.0 * (x_in_prev - self.x_min) / (self.x_max - self.x_min) - 1.0
            sample_grid = torch.stack((u_norm, v_norm), dim=-1)  # (N, nx, ny, 2)

            stacked = torch.stack((self.bev_z_mem, self.bev_conf), dim=1)  # (N, 2, nx, ny)
            rolled = F.grid_sample(
                stacked,
                sample_grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            )
            rolled_z = rolled[:, 0]
            rolled_conf = rolled[:, 1]
            # Uniformly subtract dz on valid rolled cells; keep unseen/evicted cells strictly 0
            has_rolled = rolled_conf > 1e-4
            rolled_z = torch.where(has_rolled, (rolled_z - dz_use.view(-1, 1, 1)).clamp(-1.5, 1.5), torch.zeros_like(rolled_z))

            m3 = moved.view(-1, 1, 1)
            warped_z = torch.where(m3, rolled_z, self.bev_z_mem)
            warped_conf = torch.where(m3, rolled_conf, self.bev_conf)

        # Freshly reset envs (~valid_prev) start clean and anchor prev_odom; moved envs advance prev_odom
        vp3 = valid_prev.view(-1, 1, 1)
        warped_z = torch.where(vp3, warped_z, torch.zeros_like(warped_z))
        warped_conf = torch.where(vp3, warped_conf, torch.zeros_like(warped_conf))

        update_anchor = (~valid_prev) | moved
        self.prev_odom = torch.where(update_anchor.unsqueeze(-1), cur_odom, self.prev_odom)
        self._has_prev[:] = True
        return warped_z, warped_conf, moved, torch.where(moved, ds_used, torch.zeros_like(ds_used))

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
        freeze_ds_thresh: float = 0.002,
        yaw_ds_weight: float = 0.3,
        conf_decay_dist: float = 1.5,
        fuse_diff_thresh: float = 0.03,
        fuse_alpha_new: float = 0.7,
        odom_trans_drift_ratio: float = 0.015,
        odom_yaw_noise_deg: float = 0.2,
        flat_grad_thresh: float = 0.018,
        flat_conf_thresh: float = 0.15,
        max_terrain_z: float = 0.55,
        self_mask_x_max: float = 0.25,
        self_mask_y_half: float = 0.28,
        self_mask_z_min: float = 0.22,
        foot_seed_conf: float = 0.65,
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

        # 2. Extract pelvis gravity-aligned odometry pose (x, y, z, yaw), torso pose, and lowest foot sole z
        body_pos_w = asset.data.body_pos_w.torch
        body_quat_w = asset.data.body_quat_w.torch
        pelvis_pos_w = body_pos_w[:, self._pelvis_idx, :]   # (N, 3)
        pelvis_quat_w = body_quat_w[:, self._pelvis_idx, :]  # (N, 4)
        torso_pos_w = body_pos_w[:, self._torso_idx, :]     # (N, 3)
        torso_quat_w = body_quat_w[:, self._torso_idx, :]    # (N, 4)

        lfoot_z = body_pos_w[:, self._lfoot_idx, 2] - self.foot_height_offset
        rfoot_z = body_pos_w[:, self._rfoot_idx, 2] - self.foot_height_offset
        foot_ref_z = torch.minimum(lfoot_z, rfoot_z)  # (N,)

        ex = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        ex[:, 0] = 1.0
        pelvis_fwd_w = math_utils.quat_apply(pelvis_quat_w, ex)
        pelvis_yaw = torch.atan2(pelvis_fwd_w[:, 1], pelvis_fwd_w[:, 0])  # (N,)
        cur_odom = torch.cat((pelvis_pos_w, pelvis_yaw.unsqueeze(-1)), dim=-1)  # (N, 4)

        # Track freshly reset envs BEFORE _roll_spatial_memory sets _has_prev=True
        just_reset = ~self._has_prev
        pelvis_above_sole = (pelvis_pos_w[:, 2] - foot_ref_z).view(-1, 1, 1)

        # Roll spatial memory (with stationary freeze gate when ds < 2 mm)
        warped_z, warped_conf, moved, ds = self._roll_spatial_memory(cur_odom)

        # Proprioceptive foot-sole seeding on reset (solid stance floor under feet from frame 0!)
        if self.foot_seed_conf > 0.0 and torch.any(just_reset):
            seed_m = just_reset.view(-1, 1, 1) & self._foot_seed_mask.unsqueeze(0)
            warped_z = torch.where(seed_m, (-pelvis_above_sole).expand_as(warped_z), warped_z)
            warped_conf = torch.where(seed_m, torch.full_like(warped_conf, self.foot_seed_conf), warped_conf)

        # 3. Back-project valid depth pixels from torso camera -> world -> gravity-aligned pelvis frame
        d_flat = depth.reshape(self.num_envs, -1)  # (N, HW)
        valid = torch.isfinite(d_flat) & (d_flat > self.depth_min + 0.01) & (d_flat < self.depth_max - 0.02)

        pts_torso = d_flat.unsqueeze(-1) * self._ray_dirs_torso.unsqueeze(0) + self._cam_trans_torso  # (N, HW, 3)
        n_pts = pts_torso.shape[1]
        torso_q_exp = torso_quat_w.unsqueeze(1).expand(-1, n_pts, -1).reshape(-1, 4)
        pts_w = math_utils.quat_apply(torso_q_exp, pts_torso.reshape(-1, 3)).view_as(pts_torso) + torso_pos_w.unsqueeze(1)
        pts_rel_w = pts_w - pelvis_pos_w.unsqueeze(1)

        q_yaw_inv = math_utils.quat_inv(_quat_from_yaw(pelvis_yaw))
        q_yaw_inv_exp = q_yaw_inv.unsqueeze(1).expand(-1, n_pts, -1).reshape(-1, 4)
        pts_aligned = math_utils.quat_apply(q_yaw_inv_exp, pts_rel_w.reshape(-1, 3)).view_as(pts_rel_w)

        px = pts_aligned[..., 0]
        py = pts_aligned[..., 1]
        pz = pts_aligned[..., 2].clamp(-1.5, 1.5)  # pelvis-relative gravity-aligned elevation

        # Rasterize current frame onto (nx, ny) grid
        ix = torch.floor((px - self.x_min) / self.resolution).long()
        iy = torch.floor((self.y_max - py) / self.resolution).long()
        # Self-body exclusion (rejects raised knees/shins/arms near torso so lifting legs never writes phantom walls)
        z_foot_pt = pz + (pelvis_pos_w[:, 2] - foot_ref_z).unsqueeze(-1)
        near_knee_self = (px < self.self_mask_x_max) & (torch.abs(py) < self.self_mask_y_half) & (z_foot_pt > self.self_mask_z_min)
        near_arm_self = (px < 0.45) & (torch.abs(py) < 0.35) & (z_foot_pt > self.max_terrain_z)
        not_self = (~near_knee_self) & (~near_arm_self) & (z_foot_pt <= self.z_clip)
        in_bounds = valid & not_self & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

        num_cells = self.nx * self.ny
        cell_idx = ix.clamp(0, self.nx - 1) * self.ny + iy.clamp(0, self.ny - 1)
        cur_count = torch.zeros((self.num_envs, num_cells), device=self.device, dtype=torch.float32)
        cur_sum = torch.zeros((self.num_envs, num_cells), device=self.device, dtype=torch.float32)
        in_f = in_bounds.float()
        cur_count.scatter_add_(1, cell_idx, in_f)
        cur_sum.scatter_add_(1, cell_idx, pz * in_f)

        cur_count = cur_count.view(self.num_envs, self.nx, self.ny)
        cur_sum = cur_sum.view(self.num_envs, self.nx, self.ny)
        curr_valid = cur_count > 0.5
        curr_z = torch.where(curr_valid, cur_sum / cur_count.clamp(min=1.0), torch.zeros_like(cur_sum))

        # 3b. Fuse current frame with rolled history:
        #     - Visible cells: 0.7*new + 0.3*old if |new - old| < 3 cm, else immediate overwrite; conf = 1.0
        #     - Blind-spot cells: retain warped_z; decay conf by exp(-ds / 1.5) ONLY when moved (frozen if stationary)
        has_hist = warped_conf > 1e-4
        close_to_hist = has_hist & (torch.abs(curr_z - warped_z) < self.fuse_diff_thresh)
        vis_z = torch.where(
            close_to_hist,
            self.fuse_alpha_new * curr_z + (1.0 - self.fuse_alpha_new) * warped_z,
            curr_z,
        )

        decay_factor = torch.where(
            moved,
            torch.exp(-ds / max(self.conf_decay_dist, 1e-3)),
            torch.ones_like(ds),
        ).view(-1, 1, 1)
        blind_conf = warped_conf * decay_factor
        blind_conf = torch.where(blind_conf > 1e-3, blind_conf, torch.zeros_like(blind_conf))
        blind_z = torch.where(blind_conf > 1e-3, warped_z, torch.zeros_like(warped_z))

        self.bev_z_mem = torch.where(curr_valid, vis_z, blind_z)
        self.bev_conf = torch.where(curr_valid, torch.ones_like(warped_conf), blind_conf)

        # 4. Post-process into 6 x 50 x 25 BEV (convert to foot-sole-zeroed elevation at output)
        valid_any = self.bev_conf > 1e-3
        z_foot_raw = torch.where(
            valid_any,
            (self.bev_z_mem + pelvis_above_sole).clamp(-self.z_clip, self.z_clip),
            torch.zeros_like(self.bev_z_mem),
        )

        # Valid-aware 3x3 median filter (wipes isolated single-pixel bad points without border erosion)
        z_med, _, _ = _valid_aware_3x3_stats(z_foot_raw, valid_any)
        # Local 3x3 max/min on median-filtered surface -> crisp riser gradient |dz|
        _, z_local_max, z_local_min = _valid_aware_3x3_stats(z_med, valid_any)
        local_dz = torch.where(valid_any, (z_local_max - z_local_min).clamp(0.0, 0.5), torch.zeros_like(z_med))

        # Local flatness mask (|dz| <= 1.8 cm & conf > 0.15) -> 3x3 morphological erosion (Channel 5 safe tread)
        flat_mask = (self.bev_conf > self.flat_conf_thresh) & (local_dz <= self.flat_grad_thresh)
        eroded_safe = (-F.max_pool2d(-flat_mask.float().unsqueeze(1), kernel_size=3, stride=1, padding=1)).squeeze(1)

        # Cache forward-corridor BEV confidence for terrain_gt supervision
        corr_mask = self._fwd_corr_mask.unsqueeze(0).float()
        env._bev_valid_conf = (
            (self.bev_conf * corr_mask).sum(dim=(1, 2)) / corr_mask.sum().clamp(min=1.0)
        ).detach()

        return torch.stack((z_local_max, z_local_min, z_med, local_dz, self.bev_conf, eroded_safe), dim=1)
