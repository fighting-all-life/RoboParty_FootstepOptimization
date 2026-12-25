# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Privileged automatic stair geometry ground-truth extractor (arXiv:2605.09944 + phase/confidence).

Extracts a 6-D supervision target per environment from the privileged forward corridor height scanner:
  [0] state_cls    : 0.0 = flat, 1.0 = stairs_up, 2.0 = stairs_down
  [1] h_step       : mean riser height (m), 0.0 on flat
  [2] d_step       : mean tread depth between consecutive risers (m), 0.0 on flat
  [3] theta_yaw    : stair edge yaw relative to robot heading (rad, [-pi/2, pi/2]), 0.0 on flat
  [4] d_next_riser : forward distance to nearest step riser ahead (m, [0.0, x_span]), x_span on flat
  [5] sigma_gt     : BEV forward-corridor validity confidence in [0, 1]
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def explicit_stair_geometry_gt(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("stair_gt_scanner"),
    step_dz_threshold: float = 0.038,
    default_tread_depth: float = 0.30,
) -> torch.Tensor:
    """Automatically extract 6-D explicit stair geometry ground truth from a forward corridor ray scanner."""
    scanner = env.scene[sensor_cfg.name]
    pat = scanner.cfg.pattern_cfg
    res = float(pat.resolution)
    sx, sy = float(pat.size[0]), float(pat.size[1])
    nx = int(torch.arange(-sx / 2, sx / 2 + 1.0e-9, res).numel())
    ny = int(torch.arange(-sy / 2, sy / 2 + 1.0e-9, res).numel())
    x_offset = float(scanner.cfg.offset.pos[0])  # scanner center ahead of pelvis (e.g., 0.75 m)

    ray_z = scanner.data.ray_hits_w.torch[..., 2]  # (N, ny*nx) with ordering='xy'
    valid = torch.isfinite(ray_z)
    z_clean = torch.where(valid, ray_z, torch.zeros_like(ray_z))
    # GridPatternCfg(ordering="xy"): x varies fastest -> reshape (N, ny, nx)
    z_grid = z_clean.view(env.num_envs, ny, nx)  # (N, ny, nx)

    # Central corridor median profile along x
    z_prof = z_grid.median(dim=1).values  # (N, nx)
    dz = z_prof[:, 1:] - z_prof[:, :-1]  # (N, nx - 1)

    up_mask = dz > step_dz_threshold
    down_mask = dz < -step_dz_threshold
    riser_mask = up_mask | down_mask  # (N, nx - 1)

    # Non-maximum suppression across adjacent cells so a 1-cell sloped edge isn't double-counted
    abs_dz = torch.abs(dz)
    left_pad = torch.cat((torch.zeros_like(abs_dz[:, :1]), abs_dz[:, :-1]), dim=1)
    right_pad = torch.cat((abs_dz[:, 1:], torch.zeros_like(abs_dz[:, :1])), dim=1)
    is_peak = riser_mask & (abs_dz >= left_pad) & (abs_dz > right_pad - 1e-6)

    up_count = (is_peak & up_mask).sum(dim=1)
    down_count = (is_peak & down_mask).sum(dim=1)
    total_peaks = up_count + down_count

    # [0] Terrain class: 0=flat, 1=stairs_up, 2=stairs_down
    state_cls = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    state_cls = torch.where((total_peaks > 0) & (up_count >= down_count), torch.ones_like(state_cls), state_cls)
    state_cls = torch.where((total_peaks > 0) & (down_count > up_count), torch.full_like(state_cls, 2.0), state_cls)

    # [1] Mean step height h_step
    sum_h = (abs_dz * is_peak.float()).sum(dim=1)
    h_step = torch.where(
        total_peaks > 0,
        (sum_h / total_peaks.clamp(min=1).float()).clamp(0.0, 0.35),
        torch.zeros_like(sum_h),
    )

    # X coordinates of each dz transition in pelvis frame
    x_centers = (x_offset - sx / 2.0) + (torch.arange(nx - 1, device=env.device, dtype=torch.float32) + 0.5) * res
    x_grid_1d = x_centers.unsqueeze(0).expand(env.num_envs, -1)  # (N, nx - 1)

    # [4] Nearest riser distance d_next_riser ahead
    x_span = x_offset + sx / 2.0
    x_masked_min = torch.where(is_peak, x_grid_1d, torch.full_like(x_grid_1d, x_span))
    d_next_riser, nearest_idx = x_masked_min.min(dim=1)  # (N,), (N,)

    # [2] Mean tread depth d_step from span between first and last detected riser
    x_masked_max = torch.where(is_peak, x_grid_1d, torch.full_like(x_grid_1d, -1.0))
    x_last = x_masked_max.max(dim=1).values
    multi_riser = total_peaks >= 2
    d_step_multi = ((x_last - d_next_riser) / (total_peaks - 1).clamp(min=1).float()).clamp(0.15, 0.60)
    d_step = torch.where(
        multi_riser,
        d_step_multi,
        torch.where(total_peaks == 1, torch.full_like(h_step, default_tread_depth), torch.zeros_like(h_step)),
    )

    # [3] Stair edge yaw relative to robot heading from 2D elevation gradient at nearest riser
    # gx = dZ/dx, gy = dZ/dy -> edge normal points along (gx, gy), so yaw mismatch = atan2(gy, gx)
    gx_grid = (z_grid[:, 1:-1, 2:] - z_grid[:, 1:-1, :-2]) / (2.0 * res)  # (N, ny-2, nx-2)
    gy_grid = (z_grid[:, 2:, 1:-1] - z_grid[:, :-2, 1:-1]) / (2.0 * res)  # (N, ny-2, nx-2)
    col_idx = (nearest_idx - 1).clamp(0, nx - 3)  # (N,)
    col_exp = col_idx.view(-1, 1, 1).expand(-1, ny - 2, 1)
    gx_near = torch.gather(gx_grid, dim=2, index=col_exp).squeeze(-1).mean(dim=1)  # (N,)
    gy_near = torch.gather(gy_grid, dim=2, index=col_exp).squeeze(-1).mean(dim=1)  # (N,)
    grad_mag = torch.hypot(gx_near, gy_near)
    # Use sign of gx so normal faces forward (+x) -> angle in [-pi/2, pi/2]
    sign_x = torch.where(gx_near >= 0.0, torch.ones_like(gx_near), -torch.ones_like(gx_near))
    raw_yaw = torch.atan2(gy_near * sign_x, torch.abs(gx_near) + 1e-6).clamp(-math.pi / 2.0, math.pi / 2.0)
    theta_yaw = torch.where((total_peaks > 0) & (grad_mag > 0.2), raw_yaw, torch.zeros_like(raw_yaw))

    # [5] BEV validity confidence (cached by gemini335_local_bev, fallback 1.0)
    sigma_gt = getattr(env, "_bev_valid_conf", None)
    if sigma_gt is None or sigma_gt.shape[0] != env.num_envs:
        sigma_gt = torch.ones(env.num_envs, device=env.device, dtype=torch.float32)

    return torch.stack((state_cls, h_step, d_step, theta_yaw, d_next_riser, sigma_gt), dim=-1)
