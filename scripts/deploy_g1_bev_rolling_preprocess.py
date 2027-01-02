#!/usr/bin/env python3
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Real-robot & Sim2Sim Stage-2 Spatially Rolling Local Elevation Map Preprocessor for Unitree G1 + Gemini 335.

Zero IsaacLab dependency — runs standalone on Jetson Orin NX / x86 with PyTorch + NumPy
(and optional ONNX Runtime for direct ``bev_explicit_encoder.onnx`` inference).

Architecture matches ``robolab/.../mdp/observations/bev_exteroception.py`` bit-for-bit:
  - 3 lightweight caches (50 x 25 @ 4 cm, x in [-0.30, +1.70] m, y in [-0.50, +0.50] m):
      1. ``bev_z_mem``  [1, 50, 25]
      2. ``bev_conf``   [1, 50, 25]
      3. ``prev_odom``  [1, 4]      (x, y, z, yaw)
  - Real-robot odometry: IMU (roll, pitch, yaw) + Stance-Foot Forward Kinematics (Leg Odometry):
      Selects the stance foot with the largest vertical contact force as a temporary fixed world
      anchor and infers pelvis increment ``dp = -(p_foot_g,t - p_foot_g,t-1)`` with jump-free
      anchor switching.
  - Stationary freeze gate (``ds < 2 mm``), ``grid_sample(..., mode="nearest", padding_mode="zeros")``,
    anti-ghosting fusion (``< 3 cm`` -> ``0.7*new + 0.3*old``, ``>= 3 cm`` -> immediate overwrite),
    distance-based blind-spot decay ``exp(-ds / 1.5)``, valid-aware 3x3 median filter,
    ``|dz| <= 1.8 cm`` flatness mask + 3x3 morphological erosion -> ``6 x 50 x 25`` float32 BEV.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

# Exact calibrated Gemini 335 intrinsics (848x480) & extrinsics from G1_EDU_Gemini335_相机参数.md
GEMINI335_INTRINSICS_848x480 = {
    "raw_depth": (411.457367, 411.457367, 423.006256, 239.337524, 848, 480),
    "d2c_depth": (459.826782, 460.041077, 425.798218, 239.922607, 848, 480),
}

_T_TORSO_COLOR = np.array(
    [
        [0.0, -0.5735761644, 0.8191522347, 0.101633],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -0.8191522347, -0.5735761644, 0.402900],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_T_COLOR_DEPTH = np.array(
    [
        [0.999992490, 0.000836696, -0.003780913, -0.014053206],
        [-0.000841403, 0.999998868, -0.001243481, 0.000026480],
        [0.003779868, 0.001246653, 0.999992073, -0.001867472],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_yaw(R: np.ndarray) -> float:
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def _wrap_angle_scalar(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# Exact Unitree G1 29-DoF static link offsets & fixed body quats from g1_29dof.xml
_R_HIP_ROLL_FIXED = _quat_wxyz_to_rot(np.array([0.996179, 0.0, -0.0873386, 0.0]))
_R_KNEE_FIXED = _quat_wxyz_to_rot(np.array([0.996179, 0.0, 0.0873386, 0.0]))


def g1_leg_fk_pelvis(q_leg: np.ndarray, side: Literal["left", "right"], sole_offset_z: float = 0.035) -> np.ndarray:
    """Exact Unitree G1 29-DoF forward kinematics from ``pelvis`` to foot sole center.

    Args:
        q_leg: 6 leg joint angles ``[hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]`` (rad).
        side: ``"left"`` or ``"right"``.
        sole_offset_z: Vertical distance from ``ankle_roll_link`` origin down to sole bottom (0.035 m).

    Returns:
        3-D foot sole center position ``p_sole`` expressed in the ``pelvis`` frame (meters).
    """
    sgn = 1.0 if side == "left" else -1.0
    hp, hr, hy, kn, ap, ar = (float(q_leg[i]) for i in range(6))

    # pelvis -> hip_pitch_link
    p = np.array([0.0, sgn * 0.064452, -0.1027], dtype=np.float64)
    R = _rot_y(hp)

    # -> hip_roll_link
    p = p + R @ np.array([0.0, sgn * 0.052, -0.030465], dtype=np.float64)
    R = R @ _R_HIP_ROLL_FIXED @ _rot_x(hr)

    # -> hip_yaw_link
    p = p + R @ np.array([0.025001, 0.0, -0.12412], dtype=np.float64)
    R = R @ _rot_z(hy)

    # -> knee_link
    p = p + R @ np.array([-0.078273, sgn * 0.0021489, -0.17734], dtype=np.float64)
    R = R @ _R_KNEE_FIXED @ _rot_y(kn)

    # -> ankle_pitch_link
    p = p + R @ np.array([0.0, -sgn * 9.4445e-05, -0.30001], dtype=np.float64)
    R = R @ _rot_y(ap)

    # -> ankle_roll_link -> sole center
    p = p + R @ np.array([0.0, 0.0, -0.017558], dtype=np.float64)
    R = R @ _rot_x(ar)
    p_sole = p + R @ np.array([0.0, 0.0, -sole_offset_z], dtype=np.float64)
    return p_sole


def g1_torso_fk_pelvis(q_waist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Unitree G1 29-DoF forward kinematics from ``pelvis`` to ``torso_link``.

    Args:
        q_waist: 3 waist joint angles ``[waist_yaw, waist_roll, waist_pitch]`` (rad).

    Returns:
        ``(R_pelvis_torso [3,3], p_pelvis_torso [3])``.
    """
    wy, wr, wp = float(q_waist[0]), float(q_waist[1]), float(q_waist[2])
    R = _rot_z(wy)
    p = R @ np.array([-0.0039635, 0.0, 0.035], dtype=np.float64)
    R = R @ _rot_x(wr)
    p = p + R @ np.array([0.0, 0.0, 0.019], dtype=np.float64)
    R = R @ _rot_y(wp)
    return R, p


def _valid_aware_3x3_stats(
    z_grid: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, h, w = z_grid.shape
    z_pad = F.pad(z_grid.unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0)
    v_pad = F.pad(valid_mask.float().unsqueeze(1), (1, 1, 1, 1), mode="constant", value=0.0)
    patches_z = F.unfold(z_pad, kernel_size=3).view(bsz, 9, h, w)
    patches_v = F.unfold(v_pad, kernel_size=3).view(bsz, 9, h, w) > 0.5

    z_for_med = torch.where(patches_v, patches_z, torch.full_like(patches_z, 1e4))
    z_sorted, _ = torch.sort(z_for_med, dim=1)
    valid_cnt = patches_v.sum(dim=1, keepdim=True)
    med_idx = torch.div((valid_cnt - 1).clamp(min=0), 2, rounding_mode="floor")
    z_med = torch.gather(z_sorted, dim=1, index=med_idx).squeeze(1)

    z_max = torch.where(patches_v, patches_z, torch.full_like(patches_z, -1e4)).amax(dim=1)
    z_min = torch.where(patches_v, patches_z, torch.full_like(patches_z, 1e4)).amin(dim=1)

    z_med = torch.where(valid_mask, z_med, torch.zeros_like(z_med))
    z_max = torch.where(valid_mask, z_max, torch.zeros_like(z_max))
    z_min = torch.where(valid_mask, z_min, torch.zeros_like(z_min))
    return z_med, z_max, z_min


@dataclass
class RollingBEVConfig:
    camera_mode: Literal["raw_depth", "d2c_depth"] = "raw_depth"
    depth_min: float = 0.15
    depth_max: float = 3.0
    x_min: float = -0.30
    x_max: float = 1.70
    y_min: float = -0.50
    y_max: float = 0.50
    resolution: float = 0.04
    z_clip: float = 0.80
    foot_height_offset: float = 0.035
    freeze_ds_thresh: float = 0.002    # 2 mm stationary freeze gate
    yaw_ds_weight: float = 0.3         # ds = |dp| + 0.3 * |dyaw|
    conf_decay_dist: float = 1.5       # exp(-ds / 1.5) -> ~0.61 at 0.75 m
    fuse_diff_thresh: float = 0.03     # < 3 cm: 0.7*new + 0.3*old; >= 3 cm: immediate overwrite
    fuse_alpha_new: float = 0.7
    flat_grad_thresh: float = 0.018    # |dz| <= 1.8 cm flatness mask
    flat_conf_thresh: float = 0.15
    contact_force_thresh: float = 20.0  # N minimum stance force for leg odometry anchor
    anchor_hysteresis: float = 15.0     # N hysteresis before switching stance anchor foot
    max_terrain_z: float = 0.55         # Reject raised arms/chest/high knees (>55 cm above sole)
    self_mask_x_max: float = 0.25       # Self-body box x < 0.25 m
    self_mask_y_half: float = 0.28      # Self-body box |y| < 0.28 m
    self_mask_z_min: float = 0.22       # Self-body box z > 0.22 m
    foot_seed_conf: float = 0.50        # Proprioceptive stance-sole prior confidence on reset
    hole_fill_radius: int = 2           # Radius-2 background-priority hole filling (5x5 max-valid) for riser IR shadows
    device: str = "cpu"


class G1RollingBEVPreprocessor:
    """Real-robot / Sim2Sim spatially rolling local elevation map node with IMU + Leg Odometry."""

    def __init__(self, cfg: RollingBEVConfig | None = None) -> None:
        self.cfg = cfg or RollingBEVConfig()
        self.device = torch.device(self.cfg.device)
        self.nx = int(round((self.cfg.x_max - self.cfg.x_min) / self.cfg.resolution))
        self.ny = int(round((self.cfg.y_max - self.cfg.y_min) / self.cfg.resolution))

        # Calibrated camera optical -> torso_link transform
        t_cam = _T_TORSO_COLOR @ _T_COLOR_DEPTH if self.cfg.camera_mode == "raw_depth" else _T_TORSO_COLOR
        self._R_torso_cam = torch.tensor(t_cam[:3, :3], device=self.device, dtype=torch.float32)
        self._t_torso_cam = torch.tensor(t_cam[:3, 3], device=self.device, dtype=torch.float32)

        # Precompute BEV grid cell centers (H=nx, W=ny)
        xs = self.cfg.x_min + (torch.arange(self.nx, device=self.device, dtype=torch.float32) + 0.5) * self.cfg.resolution
        ys = self.cfg.y_max - (torch.arange(self.ny, device=self.device, dtype=torch.float32) + 0.5) * self.cfg.resolution
        self._grid_x, self._grid_y = torch.meshgrid(xs, ys, indexing="ij")
        self._foot_seed_mask = (self._grid_x >= -0.20) & (self._grid_x <= 0.72) & (torch.abs(self._grid_y) <= 0.30)

        # Ray cache keyed by (img_h, img_w) so any downsampled resolution works seamlessly
        self._ray_cache: dict[tuple[int, int], torch.Tensor] = {}

        # === 3 Lightweight Persistent Caches ===
        self.bev_z_mem = torch.zeros((1, self.nx, self.ny), device=self.device, dtype=torch.float32)
        self.bev_conf = torch.zeros((1, self.nx, self.ny), device=self.device, dtype=torch.float32)
        self.prev_odom = torch.zeros((1, 4), device=self.device, dtype=torch.float32)

        # Internal leg-odometry state (running world-frame pelvis estimate + previous foot vectors)
        self._odom_est = np.zeros(4, dtype=np.float64)
        self._prev_foot_g: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._prev_contact: dict[str, bool] = {"left": False, "right": False}
        self._anchor_side: Literal["left", "right"] = "left"
        self._initialized = False

    def reset(self) -> None:
        self.bev_z_mem.zero_()
        self.bev_conf.zero_()
        self.prev_odom.zero_()
        self._odom_est[:] = 0.0
        self._prev_foot_g = {"left": None, "right": None}
        self._prev_contact = {"left": False, "right": False}
        self._anchor_side = "left"
        self._initialized = False

    def _get_ray_dirs_torso(self, img_h: int, img_w: int) -> torch.Tensor:
        key = (img_h, img_w)
        if key not in self._ray_cache:
            fx0, fy0, cx0, cy0, w0, h0 = GEMINI335_INTRINSICS_848x480[self.cfg.camera_mode]
            sx = img_w / float(w0)
            sy = img_h / float(h0)
            fx, fy, cx, cy = fx0 * sx, fy0 * sy, cx0 * sx, cy0 * sy
            u = torch.arange(img_w, device=self.device, dtype=torch.float32) + 0.5
            v = torch.arange(img_h, device=self.device, dtype=torch.float32) + 0.5
            vv, uu = torch.meshgrid(v, u, indexing="ij")
            rays_opt = torch.stack(((uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu)), dim=-1).reshape(-1, 3)
            self._ray_cache[key] = rays_opt @ self._R_torso_cam.T  # (HW, 3)
        return self._ray_cache[key]

    def _update_leg_odometry(
        self,
        R_world_pelvis: np.ndarray,
        q_left_6: np.ndarray,
        q_right_6: np.ndarray,
        foot_forces_z: tuple[float, float] | None,
    ) -> tuple[np.ndarray, float]:
        """Update pelvis (x, y, z, yaw) via IMU yaw + Stance-Foot FK Leg Odometry.

        Picks the stance foot with largest vertical contact force (with hysteresis) as a fixed
        world anchor and infers pelvis increment ``dp_w = -(p_foot_g,t - p_foot_g,t-1)``.
        Returns ``(cur_odom_4, pelvis_above_sole_m)``.
        """
        cur_yaw = _rot_to_yaw(R_world_pelvis)
        p_l_pelvis = g1_leg_fk_pelvis(q_left_6, "left", self.cfg.foot_height_offset)
        p_r_pelvis = g1_leg_fk_pelvis(q_right_6, "right", self.cfg.foot_height_offset)

        # Rotate pelvis->foot vectors into world gravity-aligned frame (using IMU orientation)
        p_l_g = R_world_pelvis @ p_l_pelvis
        p_r_g = R_world_pelvis @ p_r_pelvis
        pelvis_above_sole = float(-min(p_l_g[2], p_r_g[2]))

        # Determine stance contacts & anchor foot (largest contact force; fallback to lower foot if no force sensor)
        if foot_forces_z is not None:
            fl, fr = float(foot_forces_z[0]), float(foot_forces_z[1])
            c_left = fl >= self.cfg.contact_force_thresh
            c_right = fr >= self.cfg.contact_force_thresh
            if c_left and c_right:
                if self._anchor_side == "left" and (fr - fl) > self.cfg.anchor_hysteresis:
                    self._anchor_side = "right"
                elif self._anchor_side == "right" and (fl - fr) > self.cfg.anchor_hysteresis:
                    self._anchor_side = "left"
            elif c_left:
                self._anchor_side = "left"
            elif c_right:
                self._anchor_side = "right"
        else:
            # Kinematic stance fallback: lower foot in gravity frame is assumed grounded
            c_left = p_l_g[2] <= p_r_g[2] + 0.015
            c_right = p_r_g[2] <= p_l_g[2] + 0.015
            self._anchor_side = "left" if p_l_g[2] <= p_r_g[2] else "right"

        cur_feet = {"left": p_l_g, "right": p_r_g}
        cur_contact = {"left": c_left, "right": c_right}

        if not self._initialized:
            self._odom_est[:] = np.array([0.0, 0.0, pelvis_above_sole, cur_yaw], dtype=np.float64)
        else:
            # Prefer current anchor foot if it was already grounded on the previous step (zero switch jump);
            # otherwise fall back to the other foot if continuously grounded during transition.
            dp_w = np.zeros(3, dtype=np.float64)
            other = "right" if self._anchor_side == "left" else "left"
            if cur_contact[self._anchor_side] and self._prev_contact[self._anchor_side] and self._prev_foot_g[self._anchor_side] is not None:
                dp_w = -(cur_feet[self._anchor_side] - self._prev_foot_g[self._anchor_side])
            elif cur_contact[other] and self._prev_contact[other] and self._prev_foot_g[other] is not None:
                dp_w = -(cur_feet[other] - self._prev_foot_g[other])
            self._odom_est[:3] += dp_w
            self._odom_est[3] = cur_yaw

        self._prev_foot_g["left"] = p_l_g
        self._prev_foot_g["right"] = p_r_g
        self._prev_contact["left"] = c_left
        self._prev_contact["right"] = c_right
        return self._odom_est.copy(), pelvis_above_sole

    @torch.no_grad()
    def step(
        self,
        depth_m: np.ndarray,
        imu_quat_wxyz: np.ndarray,
        q_left_6: np.ndarray,
        q_right_6: np.ndarray,
        q_waist_3: np.ndarray | None = None,
        foot_forces_z: tuple[float, float] | None = None,
        external_odom: np.ndarray | None = None,
    ) -> np.ndarray:
        """Process one 50 Hz frame and return the ``(6, 50, 25)`` float32 BEV tensor for ``bev_explicit_encoder.onnx``.

        Args:
            depth_m: Metric depth map ``(H, W)`` in meters (0 / NaN = invalid).
            imu_quat_wxyz: Pelvis IMU quaternion ``(w, x, y, z)``.
            q_left_6: Left leg 6 joint angles ``[hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]``.
            q_right_6: Right leg 6 joint angles (same order).
            q_waist_3: Optional waist 3 joint angles ``[waist_yaw, waist_roll, waist_pitch]`` (zeros if omitted).
            foot_forces_z: Optional ``(left_fz_N, right_fz_N)`` vertical contact forces for stance anchor selection.
            external_odom: Optional override ``(x, y, z, yaw)`` (e.g., Point-LIO / ground-truth in Sim2Sim).
        """
        R_world_pelvis = _quat_wxyz_to_rot(imu_quat_wxyz)
        q_waist = np.zeros(3, dtype=np.float64) if q_waist_3 is None else np.asarray(q_waist_3, dtype=np.float64)

        cur_odom_np, pelvis_above_sole = self._update_leg_odometry(
            R_world_pelvis,
            np.asarray(q_left_6, dtype=np.float64),
            np.asarray(q_right_6, dtype=np.float64),
            foot_forces_z,
        )
        if external_odom is not None:
            cur_odom_np = np.asarray(external_odom, dtype=np.float64)
        cur_odom = torch.tensor(cur_odom_np, device=self.device, dtype=torch.float32).unsqueeze(0)  # (1, 4)

        # Steps 1-3a: Stationary freeze gate (ds < 2 mm) & nearest-neighbor spatial rolling
        moved = False
        ds = 0.0
        if not self._initialized:
            self.prev_odom.copy_(cur_odom)
            self._initialized = True
            warped_z = torch.zeros_like(self.bev_z_mem)
            warped_conf = torch.zeros_like(self.bev_conf)
            if self.cfg.foot_seed_conf > 0.0:
                sm = self._foot_seed_mask.unsqueeze(0)
                warped_z = torch.where(sm, torch.full_like(warped_z, -float(pelvis_above_sole)), warped_z)
                warped_conf = torch.where(sm, torch.full_like(warped_conf, self.cfg.foot_seed_conf), warped_conf)
        else:
            dp_w = cur_odom[0, :3] - self.prev_odom[0, :3]
            prev_yaw = float(self.prev_odom[0, 3].item())
            dyaw = _wrap_angle_scalar(float(cur_odom[0, 3].item()) - prev_yaw)
            c_p, s_p = math.cos(prev_yaw), math.sin(prev_yaw)
            dx_b = c_p * float(dp_w[0].item()) + s_p * float(dp_w[1].item())
            dy_b = -s_p * float(dp_w[0].item()) + c_p * float(dp_w[1].item())
            dz_b = float(dp_w[2].item())
            ds = math.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b) + self.cfg.yaw_ds_weight * abs(dyaw)

            if ds >= self.cfg.freeze_ds_thresh:
                moved = True
                c_d, s_d = math.cos(dyaw), math.sin(dyaw)
                x_in_prev = dx_b + c_d * self._grid_x - s_d * self._grid_y
                y_in_prev = dy_b + s_d * self._grid_x + c_d * self._grid_y
                u_norm = 2.0 * (self.cfg.y_max - y_in_prev) / (self.cfg.y_max - self.cfg.y_min) - 1.0
                v_norm = 2.0 * (x_in_prev - self.cfg.x_min) / (self.cfg.x_max - self.cfg.x_min) - 1.0
                sample_grid = torch.stack((u_norm, v_norm), dim=-1).unsqueeze(0)  # (1, nx, ny, 2)

                stacked = torch.stack((self.bev_z_mem, self.bev_conf), dim=1)  # (1, 2, nx, ny)
                rolled = F.grid_sample(stacked, sample_grid, mode="nearest", padding_mode="zeros", align_corners=False)
                warped_z = rolled[:, 0]
                warped_conf = rolled[:, 1]
                has_rolled = warped_conf > 1e-4
                warped_z = torch.where(has_rolled, (warped_z - dz_b).clamp(-1.5, 1.5), torch.zeros_like(warped_z))
                self.prev_odom.copy_(cur_odom)
            else:
                # Stationary freeze: skip warp, keep prev_odom anchored, freeze blind-spot confidence!
                warped_z = self.bev_z_mem
                warped_conf = self.bev_conf

        # Step 3b: Radius-2 background-priority hole filling (prevents riser depth=0 shadow bands from creating phantom walls)
        depth_t = torch.as_tensor(depth_m, device=self.device, dtype=torch.float32)
        img_h, img_w = int(depth_t.shape[0]), int(depth_t.shape[1])
        if self.cfg.hole_fill_radius > 0:
            r = int(self.cfg.hole_fill_radius)
            v_raw = torch.isfinite(depth_t) & (depth_t > self.cfg.depth_min + 0.01) & (depth_t < self.cfg.depth_max - 0.02)
            if not bool(v_raw.all()):
                work = torch.where(v_raw, depth_t, torch.full_like(depth_t, -1.0)).unsqueeze(0).unsqueeze(0)
                bg_max = F.max_pool2d(work, kernel_size=2 * r + 1, stride=1, padding=r).squeeze(0).squeeze(0)
                # Fill only holes that have at least one valid neighbor within radius r (leave large blind regions invalid)
                depth_t = torch.where(v_raw, depth_t, torch.where(bg_max > 0.0, bg_max, depth_t))
        rays_torso = self._get_ray_dirs_torso(img_h, img_w)  # (HW, 3)

        d_flat = depth_t.reshape(-1)
        valid = torch.isfinite(d_flat) & (d_flat > self.cfg.depth_min + 0.01) & (d_flat < self.cfg.depth_max - 0.02)
        pts_torso = d_flat.unsqueeze(-1) * rays_torso + self._t_torso_cam.unsqueeze(0)  # (HW, 3)

        R_pt_np, t_pt_np = g1_torso_fk_pelvis(q_waist)
        # Strip world yaw from R_world_pelvis -> retain exact gravity-aligned roll & pitch
        cur_yaw = _rot_to_yaw(R_world_pelvis)
        R_rp_np = _rot_z(-cur_yaw) @ R_world_pelvis

        R_rp_torso = torch.tensor(R_rp_np @ R_pt_np, device=self.device, dtype=torch.float32)
        t_rp_torso = torch.tensor(R_rp_np @ t_pt_np, device=self.device, dtype=torch.float32)
        pts_aligned = pts_torso @ R_rp_torso.T + t_rp_torso.unsqueeze(0)  # (HW, 3)

        px, py, pz = pts_aligned[:, 0], pts_aligned[:, 1], pts_aligned[:, 2].clamp(-1.5, 1.5)
        ix = torch.floor((px - self.cfg.x_min) / self.cfg.resolution).long()
        iy = torch.floor((self.cfg.y_max - py) / self.cfg.resolution).long()
        z_foot_pt = pz + float(pelvis_above_sole)
        near_knee_self = (px < self.cfg.self_mask_x_max) & (torch.abs(py) < self.cfg.self_mask_y_half) & (z_foot_pt > self.cfg.self_mask_z_min)
        near_arm_self = (px < 0.45) & (torch.abs(py) < 0.35) & (z_foot_pt > self.cfg.max_terrain_z)
        not_self = (~near_knee_self) & (~near_arm_self) & (z_foot_pt <= self.cfg.z_clip)
        in_bounds = valid & not_self & (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

        num_cells = self.nx * self.ny
        cell_idx = ix.clamp(0, self.nx - 1) * self.ny + iy.clamp(0, self.ny - 1)
        cur_count = torch.zeros(num_cells, device=self.device, dtype=torch.float32)
        cur_sum = torch.zeros(num_cells, device=self.device, dtype=torch.float32)
        in_f = in_bounds.float()
        cur_count.scatter_add_(0, cell_idx, in_f)
        cur_sum.scatter_add_(0, cell_idx, pz * in_f)

        cur_count = cur_count.view(1, self.nx, self.ny)
        cur_sum = cur_sum.view(1, self.nx, self.ny)
        curr_valid = cur_count > 0.5
        curr_z = torch.where(curr_valid, cur_sum / cur_count.clamp(min=1.0), torch.zeros_like(cur_sum))

        # Anti-ghosting fusion & distance-based blind-spot confidence decay
        has_hist = warped_conf > 1e-4
        close_to_hist = has_hist & (torch.abs(curr_z - warped_z) < self.cfg.fuse_diff_thresh)
        vis_z = torch.where(
            close_to_hist,
            self.cfg.fuse_alpha_new * curr_z + (1.0 - self.cfg.fuse_alpha_new) * warped_z,
            curr_z,
        )
        decay = math.exp(-ds / max(self.cfg.conf_decay_dist, 1e-3)) if moved else 1.0
        blind_conf = warped_conf * decay
        blind_conf = torch.where(blind_conf > 1e-3, blind_conf, torch.zeros_like(blind_conf))
        blind_z = torch.where(blind_conf > 1e-3, warped_z, torch.zeros_like(warped_z))

        self.bev_z_mem = torch.where(curr_valid, vis_z, blind_z)
        self.bev_conf = torch.where(curr_valid, torch.ones_like(warped_conf), blind_conf)

        # Step 4: Valid-aware 3x3 median denoising -> 1.8 cm flatness mask -> 3x3 erosion -> 6x50x25 BEV
        valid_any = self.bev_conf > 1e-3
        z_foot_raw = torch.where(
            valid_any,
            (self.bev_z_mem + pelvis_above_sole).clamp(-self.cfg.z_clip, self.cfg.z_clip),
            torch.zeros_like(self.bev_z_mem),
        )
        z_med, _, _ = _valid_aware_3x3_stats(z_foot_raw, valid_any)
        _, z_local_max, z_local_min = _valid_aware_3x3_stats(z_med, valid_any)
        local_dz = torch.where(valid_any, (z_local_max - z_local_min).clamp(0.0, 0.5), torch.zeros_like(z_med))

        flat_mask = (self.bev_conf > self.cfg.flat_conf_thresh) & (local_dz <= self.cfg.flat_grad_thresh)
        eroded_safe = (-F.max_pool2d(-flat_mask.float().unsqueeze(1), kernel_size=3, stride=1, padding=1)).squeeze(1)

        bev = torch.stack((z_local_max, z_local_min, z_med, local_dz, self.bev_conf, eroded_safe), dim=1)  # (1, 6, 50, 25)
        return bev[0].cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    import time

    pre = G1RollingBEVPreprocessor()
    depth_dummy = np.full((36, 64), 1.4, dtype=np.float32)
    imu_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ql = np.zeros(6, dtype=np.float64)
    qr = np.zeros(6, dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(50):
        out = pre.step(depth_dummy, imu_q, ql, qr, foot_forces_z=(200.0, 180.0))
    ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(f"G1RollingBEVPreprocessor OK: shape={out.shape}, dtype={out.dtype}, avg_step={ms:.2f} ms")
