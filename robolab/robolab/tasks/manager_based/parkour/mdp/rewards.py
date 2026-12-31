from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse
import isaaclab.utils.math as math_utils
from robolab.sensors.volume_points import VolumePoints
from robolab.sensors.volume_points.points_generator import grid3d_points_generator
from robolab.sensors.volume_points.points_generator_cfg import Grid3dPointsGeneratorCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_z_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize vertical base velocity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b.torch[:, 2])


def action_rate_l2(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    """Penalize action changes."""
    return torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action),
        dim=1,
    )


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    joint_pos_weight: float = 0.6,
    joint_vel_weight: float = 0.05,
    body_vel_weight: float = 0.35,
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    asset = env.scene["robot"]
    cmd = (
        torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1)
        + torch.abs(env.command_manager.get_command(command_name)[:, 2])
    )
    body_lin_vel = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1)
    body_ang_vel = torch.abs(asset.data.root_ang_vel_b.torch[:, 2])
    body_vel = body_ang_vel + body_lin_vel
    pos_reward = joint_pos_weight * torch.sum(
        torch.abs(asset.data.joint_pos.torch - asset.data.default_joint_pos.torch), dim=1
    )
    vel_reward = joint_vel_weight * torch.sum(torch.abs(asset.data.joint_vel.torch), dim=1)
    body_vel_reward = body_vel_weight * body_vel
    reward = torch.where(
        cmd > 0.1,
        0.0,
        pos_reward + vel_reward + body_vel_reward,
    )
    return reward


def joint_deviation_l1(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize joint positions that deviate from the default one."""
    asset = env.scene[asset_cfg.name]
    angle = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    return torch.sum(torch.abs(angle), dim=1)


def joint_deviation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale: float = 1.0,
) -> torch.Tensor:
    """Penalize squared joint deviation from default, optionally scaling the offset first."""
    asset = env.scene[asset_cfg.name]
    angle = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    return torch.sum(torch.square(scale * angle), dim=1)


def link_close_y_gauss(
    env: ManagerBasedRLEnv, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), std: float = 0.1
) -> torch.Tensor:
    """Penalize when two links are too close together in the heading-frame y distance."""
    asset = env.scene[asset_cfg.name]
    left_xy = asset.data.body_pos_w.torch[:, asset_cfg.body_ids[0], :2]
    right_xy = asset.data.body_pos_w.torch[:, asset_cfg.body_ids[1], :2]
    heading_w = asset.data.heading_w.torch
    cos_heading = torch.cos(heading_w)
    sin_heading = torch.sin(heading_w)
    left_y = -sin_heading * left_xy[:, 0] + cos_heading * left_xy[:, 1]
    right_y = -sin_heading * right_xy[:, 0] + cos_heading * right_xy[:, 1]
    distance_y = torch.abs(left_y - right_y)
    return 1 - torch.exp(-torch.clamp(threshold - distance_y, min=0.0) / std**2)


def sound_suppression_acc_per_foot(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize vertical foot velocity and acceleration during ground contact."""
    asset = env.scene["robot"]
    body_ids = sensor_cfg.body_ids
    foot_vel_z = asset.data.body_vel_w.torch[:, body_ids, 2]
    foot_acc_z = asset.data.body_acc_w.torch[:, body_ids, 2]
    contact_force_z = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w.torch[:, body_ids, 2]
    in_contact = torch.abs(contact_force_z) > 0.0
    penalty = ((foot_vel_z.square() + foot_acc_z.square()) * in_contact.float()).sum(dim=1)
    return penalty


def heading_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Compute the heading error between the robot's current heading and the goal heading."""
    ang_vel_cmd = torch.abs(env.command_manager.get_command(command_name)[:, 2])
    return ang_vel_cmd


def dont_wait(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize standing still when there is a forward velocity command."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_cmd_x = env.command_manager.get_command(command_name)[:, 0]
    lin_vel_x = asset.data.root_lin_vel_b.torch[:, 0]
    return (lin_vel_cmd_x > 0.3) * (
        (lin_vel_x < 0.15).float() + (lin_vel_x < 0).float() + (lin_vel_x < -0.15).float()
    )


def feet_at_plane(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
    ref_num_rays: float | None = None,
) -> torch.Tensor:
    """Penalize hanging sole while feet are in contact (optionally ray-count normalized for enlarged patches)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    is_contact = (
        torch.norm(
            contact_sensor.data.net_normal_forces_w.torch[:, contact_sensor_cfg.body_ids],
            dim=-1,
        )
        > 1
    )
    left_sensor = env.scene[left_height_scanner_cfg.name]
    right_sensor = env.scene[right_height_scanner_cfg.name]
    left_ray = left_sensor.data.ray_hits_w.torch[..., 2]
    right_ray = right_sensor.data.ray_hits_w.torch[..., 2]
    left_heights = torch.where(torch.isinf(left_ray), 0.0, left_ray)
    right_heights = torch.where(torch.isinf(right_ray), 0.0, right_ray)
    left_foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids[0], 2]
    right_foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids[1], 2]
    left_clear = (
        torch.clamp(left_foot_z.unsqueeze(-1) - left_heights - height_offset, min=0.0, max=0.3)
        * is_contact[:, 0:1].float()
    )
    right_clear = (
        torch.clamp(right_foot_z.unsqueeze(-1) - right_heights - height_offset, min=0.0, max=0.3)
        * is_contact[:, 1:2].float()
    )
    total = torch.sum(left_clear, dim=-1) + torch.sum(right_clear, dim=-1)
    if ref_num_rays is not None and left_ray.shape[-1] > 0:
        total = total * (float(ref_num_rays) / float(left_ray.shape[-1]))
    return total


def feet_tread_safe_margin(
    env: ManagerBasedRLEnv,
    contact_sensor_cfg: SceneEntityCfg,
    left_height_scanner_cfg: SceneEntityCfg,
    right_height_scanner_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
    flat_tolerance: float = 0.025,
    min_flat_ratio: float = 0.82,
    contact_threshold: float = 15.0,
    sole_x_bounds: tuple[float, float] = (-0.055, 0.125),
    core_x_bounds: tuple[float, float] = (-0.035, 0.070),
    coverage_penalty_scale: float = 1.5,
    max_walkable_slope: float = 0.35,
    toe_riser_guard_x: tuple[float, float] | None = None,
    toe_riser_dz_thresh: float = 0.04,
    toe_riser_penalty_scale: float = 2.5,
) -> torch.Tensor:
    """Terrain-relative safe tread margin penalty (Cipriano R1 + PolygMap core, ZERO flat/ramp false positive).

    Fits a clamped walkable terrain plane ``z_plane = z_ref + clamp(slope_x, +/-max_walkable_slope) * (x - x_ref)``
    purely to the terrain rays under the stance foot core (decoupled from ankle pitch / height):
      - Flat ground (ANY ankle roll, heel-strike, or brisk toe-off push-off): exact 0.0000 penalty!
      - Smooth walkable ramps (slope <= ~19.3 deg) & mild Perlin roughness (<= 2.5 cm): exact 0.0000 penalty!
      - Stair edge heel/ankle overhang, toe jammed into vertical riser, or stepping over a gap:
        large terrain discontinuity >> flat_tolerance -> strong, clean anti-overhang gradient!
    Returns a non-negative penalty (use with a negative reward weight).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    is_contact = (
        torch.norm(
            contact_sensor.data.net_normal_forces_w.torch[:, contact_sensor_cfg.body_ids],
            dim=-1,
        )
        > contact_threshold
    )

    sensors = (
        env.scene[left_height_scanner_cfg.name],
        env.scene[right_height_scanner_cfg.name],
    )
    ex = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)
    ex[:, 0] = 1.0

    total_penalty = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    for idx, sensor in enumerate(sensors):
        body_id = asset_cfg.body_ids[idx]
        foot_pos_w = asset.data.body_pos_w.torch[:, body_id, :]  # (N, 3)
        foot_quat_w = asset.data.body_quat_w.torch[:, body_id, :]  # (N, 4)
        ray_hits_w = sensor.data.ray_hits_w.torch  # (N, R, 3)

        ray_z = ray_hits_w[..., 2]
        valid_ray = torch.isfinite(ray_z)
        z_fallback = (foot_pos_w[:, 2] - height_offset).unsqueeze(-1) - 0.30
        ray_z_safe = torch.where(valid_ray, ray_z, z_fallback)

        # Project ray offsets onto foot heading forward axis (roll/pitch invariant)
        fwd_w = quat_apply(foot_quat_w, ex)  # (N, 3)
        fwd_xy = fwd_w[:, :2]
        fwd_xy = fwd_xy / (torch.norm(fwd_xy, dim=-1, keepdim=True) + 1e-6)
        delta_xy = ray_hits_w[..., :2] - foot_pos_w[:, None, :2]
        x_local = delta_xy[..., 0] * fwd_xy[:, 0:1] + delta_xy[..., 1] * fwd_xy[:, 1:2]

        in_sole = (x_local >= sole_x_bounds[0]) & (x_local <= sole_x_bounds[1])
        in_core = (x_local >= core_x_bounds[0]) & (x_local <= core_x_bounds[1])

        # Fit walkable linear terrain plane strictly on valid core rays (fallback to all valid rays)
        core_w = (valid_ray & in_core).float()
        fit_w = torch.where(core_w.sum(dim=-1, keepdim=True) >= 1.0, core_w, valid_ray.float())
        fit_sum = fit_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
        x_ref = (fit_w * x_local).sum(dim=-1, keepdim=True) / fit_sum
        z_ref = (fit_w * ray_z_safe).sum(dim=-1, keepdim=True) / fit_sum
        dx = x_local - x_ref
        cov_xz = (fit_w * dx * (ray_z_safe - z_ref)).sum(dim=-1, keepdim=True)
        var_x = (fit_w * dx.square()).sum(dim=-1, keepdim=True)
        slope_x = (cov_xz / (var_x + 1e-4)).clamp(min=-max_walkable_slope, max=max_walkable_slope)
        z_plane = z_ref + slope_x * dx

        # Ankle/midfoot core gets highest weight (1.5), toe/heel sole gets 1.0, outer halo gets 0.45
        ray_weights = torch.where(
            in_core,
            torch.full_like(x_local, 1.5),
            torch.where(in_sole, torch.full_like(x_local, 1.0), torch.full_like(x_local, 0.45)),
        )

        # Pure terrain discontinuity deviation (0.0 on flat ground & walkable ramps, huge on step edges / risers)
        height_dev = torch.abs(ray_z_safe - z_plane)
        excess_dev = torch.clamp(height_dev - flat_tolerance, min=0.0, max=0.25)
        weighted_dev = torch.sum(ray_weights * excess_dev, dim=-1) / (
            torch.sum(ray_weights, dim=-1) + 1e-6
        )

        # Physical sole flat coverage ratio (Cipriano R1 criterion)
        flat_mask = (height_dev <= flat_tolerance) & valid_ray & in_sole
        sole_count = torch.sum(in_sole.float(), dim=-1).clamp(min=1.0)
        flat_ratio = torch.sum(flat_mask.float(), dim=-1) / sole_count
        coverage_deficit = torch.clamp(min_flat_ratio - flat_ratio, min=0.0)

        # Optional front toe-to-riser clearance guard: prevents stepping too deep on a tread
        # with the toe tip kissing the next vertical riser (exact 0.0 on flat ground & smooth ramps).
        toe_riser_pen = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        if toe_riser_guard_x is not None:
            x0, x1 = toe_riser_guard_x
            in_toe_guard = valid_ray & (x_local > x0) & (x_local <= x1)
            up_step = (ray_z_safe - z_plane) > toe_riser_dz_thresh
            span = max(x1 - x0, 1e-4)
            prox = (1.0 - (x_local - x0) / span).clamp(min=0.0, max=1.0)
            guard_count = in_toe_guard.float().sum(dim=-1).clamp(min=1.0)
            toe_riser_pen = (in_toe_guard & up_step).float().mul(prox).sum(dim=-1) / guard_count

        foot_pen = (
            weighted_dev * 10.0
            + coverage_penalty_scale * coverage_deficit
            + toe_riser_penalty_scale * toe_riser_pen
        ) * is_contact[:, idx].float()
        total_penalty = total_penalty + foot_pen

    return total_penalty


def swing_toe_riser_cbf_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("leg_volume_points"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
    cylinder_radius: float = 0.08,
    margin_xy: float = 0.032,
    margin_z: float = 0.026,
    tau_res: float = 0.015,
    max_margin: float = 0.058,
    cbf_alpha: float = 10.0,
) -> torch.Tensor:
    """CBF-RL bounded safety reward (Eq. 22-23 of arXiv:2510.14959v6) for swing-foot edge clearance.

    When ``ParkourEnv`` has ``enable_train_cbf_filter=True``, reads the precomputed dual CBF
    reward cached right before applying the closed-form swing-leg safety filter (matching Alg. 1).
    Otherwise computes the reward-only discrete CBF violation term directly from ``leg_volume_points``
    so evaluation / play / reward-only ablations work seamlessly.
    Returns values in ``<= 0`` (use with a positive reward weight).
    """
    cached = getattr(env, "_cbf_reward_buf", None)
    if cached is not None:
        return cached

    # Fallback (play / eval / reward-only mode without active filter)
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]

    pen_off = volume_sensor.data.penetration_offset  # (N, B, P, 3)
    pts_vel = volume_sensor.data.points_vel_w  # (N, B, P, 3)
    pen_depth = torch.norm(pen_off, dim=-1)  # (N, B, P)

    max_pen, crit_idx = pen_depth.max(dim=-1)  # (N, B)
    idx_exp = crit_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 3)
    crit_off = torch.gather(pen_off, dim=2, index=idx_exp).squeeze(2)  # (N, B, 3)
    crit_vel = torch.gather(pts_vel, dim=2, index=idx_exp).squeeze(2)  # (N, B, 3)

    n_safe = -crit_off / (max_pen.unsqueeze(-1) + 1e-8)
    dist_edge = cylinder_radius - max_pen

    n_xy = torch.norm(n_safe[..., :2], dim=-1)
    n_z = torch.abs(n_safe[..., 2])
    base_margin = torch.sqrt((margin_xy * n_xy).square() + (margin_z * n_z).square() + 1e-10)
    h_dot = torch.sum(crit_vel * n_safe, dim=-1)
    approach_speed = torch.clamp(-h_dot, min=0.0)
    dyn_margin = torch.clamp(base_margin + approach_speed * tau_res, min=0.022, max=max_margin)

    h_val = dist_edge - dyn_margin
    cbf_cond = h_dot + cbf_alpha * h_val

    in_contact = (
        torch.norm(contact_sensor.data.net_normal_forces_w.torch[:, contact_sensor_cfg.body_ids], dim=-1)
        > 1.0
    )
    active = (max_pen > 1e-4) & (~in_contact)
    r_term = torch.clamp(torch.minimum(cbf_cond, torch.zeros_like(cbf_cond)), min=-2.0, max=0.0)
    return torch.sum(r_term * active.float(), dim=-1)


def swing_foot_clearance_stair(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
    height_scanner_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
    height_offset: float = 0.035,
    ahead_x_range: tuple[float, float] = (0.10, 0.45),
    ahead_y_half: float = 0.25,
    step_trigger_dz: float = 0.04,
    target_clearance: float = 0.045,
    std: float = 0.05,
) -> torch.Tensor:
    """Stair-adaptive swing foot clearance reward (inspired by CBF-RL Sec. IV-A).

    When an upward step (> step_trigger_dz) is detected ahead via the privileged pelvis height scanner,
    rewards lifting the swing foot sole to at least ``z_ahead_max + target_clearance``.
    Returns values in ``[0, 1]`` (use with a positive reward weight).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    scanner = env.scene[height_scanner_cfg.name]

    forces = contact_sensor.data.net_normal_forces_w.torch[:, contact_sensor_cfg.body_ids]
    in_contact = torch.norm(forces, dim=-1) > 1.0  # (N, 2)
    single_stance = torch.sum(in_contact.int(), dim=-1) == 1  # (N,)

    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - height_offset  # (N, 2)
    # Identify swing and stance foot sole heights in single-stance frames
    stance_z = torch.where(in_contact[:, 0], foot_z[:, 0], foot_z[:, 1])
    swing_z = torch.where(in_contact[:, 0], foot_z[:, 1], foot_z[:, 0])

    # Project height_scanner hits into pelvis heading frame
    ray_hits_w = scanner.data.ray_hits_w.torch  # (N, R, 3)
    pelvis_xy = asset.data.root_pos_w.torch[:, :2]  # (N, 2)
    heading_w = asset.data.heading_w.torch
    cos_h = torch.cos(heading_w).unsqueeze(-1)
    sin_h = torch.sin(heading_w).unsqueeze(-1)
    dx = ray_hits_w[..., 0] - pelvis_xy[:, 0:1]
    dy = ray_hits_w[..., 1] - pelvis_xy[:, 1:2]
    x_rel = cos_h * dx + sin_h * dy
    y_rel = -sin_h * dx + cos_h * dy
    ray_z = ray_hits_w[..., 2]

    ahead_mask = (
        torch.isfinite(ray_z)
        & (x_rel >= ahead_x_range[0])
        & (x_rel <= ahead_x_range[1])
        & (torch.abs(y_rel) <= ahead_y_half)
    )
    ray_z_masked = torch.where(ahead_mask, ray_z, torch.full_like(ray_z, -1e3))
    z_ahead_max = ray_z_masked.max(dim=-1).values
    has_step_up = (z_ahead_max - stance_z) > step_trigger_dz

    z_target = z_ahead_max + target_clearance
    deficit = torch.clamp(z_target - swing_z, min=0.0)
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, 0] > 0.10)
    active = single_stance & has_step_up & moving
    return torch.exp(-torch.square(deficit) / (std**2)) * active.float()


def flat_swing_foot_clearance(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
    height_scanner_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
    height_offset: float = 0.035,
    ahead_x_range: tuple[float, float] = (0.10, 0.45),
    ahead_y_half: float = 0.25,
    step_trigger_dz: float = 0.045,
    target_clearance: float = 0.115,
    std: float = 0.045,
    v_ref: float = 0.8,
) -> torch.Tensor:
    """Velocity-weighted flat-ground swing foot clearance reward (eliminates low flat-ground shuffling).

    Activates ONLY during single-stance walking on flat / mildly rough ground (no stair step up OR
    down > step_trigger_dz ahead). Weighting by swing-foot XY speed ``clamp(v_xy / v_ref, 0, 1)``
    keeps lift-off and touchdown completely unperturbed while rewarding a crisp human-like mid-swing
    arc at ``target_clearance`` (11.5 cm sole height ~ 15.0 cm ankle height).
    Returns values in ``[0, 1]`` (use with a positive reward weight).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    scanner = env.scene[height_scanner_cfg.name]

    forces = contact_sensor.data.net_normal_forces_w.torch[:, contact_sensor_cfg.body_ids]
    in_contact = torch.norm(forces, dim=-1) > 1.0  # (N, 2)
    single_stance = torch.sum(in_contact.int(), dim=-1) == 1  # (N,)

    foot_z = asset.data.body_pos_w.torch[:, asset_cfg.body_ids, 2] - height_offset  # (N, 2)
    foot_vxy = torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=-1)  # (N, 2)
    stance_z = torch.where(in_contact[:, 0], foot_z[:, 0], foot_z[:, 1])
    swing_z = torch.where(in_contact[:, 0], foot_z[:, 1], foot_z[:, 0])
    swing_vxy = torch.where(in_contact[:, 0], foot_vxy[:, 1], foot_vxy[:, 0])

    ray_hits_w = scanner.data.ray_hits_w.torch  # (N, R, 3)
    pelvis_xy = asset.data.root_pos_w.torch[:, :2]
    heading_w = asset.data.heading_w.torch
    cos_h = torch.cos(heading_w).unsqueeze(-1)
    sin_h = torch.sin(heading_w).unsqueeze(-1)
    dx = ray_hits_w[..., 0] - pelvis_xy[:, 0:1]
    dy = ray_hits_w[..., 1] - pelvis_xy[:, 1:2]
    x_rel = cos_h * dx + sin_h * dy
    y_rel = -sin_h * dx + cos_h * dy
    ray_z = ray_hits_w[..., 2]

    ahead_mask = (
        torch.isfinite(ray_z)
        & (x_rel >= ahead_x_range[0])
        & (x_rel <= ahead_x_range[1])
        & (torch.abs(y_rel) <= ahead_y_half)
    )
    z_ahead_max = torch.where(ahead_mask, ray_z, torch.full_like(ray_z, -1e3)).max(dim=-1).values
    z_ahead_min = torch.where(ahead_mask, ray_z, torch.full_like(ray_z, +1e3)).min(dim=-1).values
    has_valid_ahead = ahead_mask.any(dim=-1)
    is_flat_ahead = (
        has_valid_ahead
        & ((z_ahead_max - stance_z) <= step_trigger_dz)
        & ((stance_z - z_ahead_min) <= step_trigger_dz)
    )

    cmd = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(cmd[:, :2], dim=-1) > 0.12
    v_weight = torch.clamp(swing_vxy / max(v_ref, 1e-4), min=0.0, max=1.0)
    z_target = stance_z + target_clearance
    height_score = torch.exp(-torch.square(swing_z - z_target) / (std**2))
    active = single_stance & is_flat_ahead & moving
    return height_score * v_weight * active.float()


def swing_foot_orientation_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
    deadband_rad: float = 0.18,
    v_ref: float = 0.6,
) -> torch.Tensor:
    """Penalize excessive mid-swing foot pitch/roll tilt (toe-droop or sideways foot twist) beyond deadband.

    Allows natural +-10.3 deg (0.18 rad) ankle articulation at zero cost while suppressing ugly toe-droop
    scraping on flat ground and improving toe-to-edge clearance on stairs.
    Returns non-negative penalty (use with a negative reward weight).
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[contact_sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w.torch[:, contact_sensor_cfg.body_ids]
    in_contact = torch.norm(forces, dim=-1) > 1.0  # (N, 2)
    single_stance = torch.sum(in_contact.int(), dim=-1) == 1  # (N,)

    gravity_w = torch.nn.functional.normalize(asset.data.GRAVITY_VEC_W.torch, dim=-1)
    deadband_sin = float(torch.sin(torch.tensor(deadband_rad)).item())
    cmd = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(cmd[:, :2], dim=-1) > 0.10

    total_pen = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    for idx, body_id in enumerate(asset_cfg.body_ids):
        foot_quat = asset.data.body_quat_w.torch[:, body_id, :]
        g_foot = quat_apply_inverse(foot_quat, gravity_w)  # (N, 3)
        excess_xy = torch.clamp(torch.abs(g_foot[:, :2]) - deadband_sin, min=0.0)
        foot_vxy = torch.linalg.norm(asset.data.body_lin_vel_w.torch[:, body_id, :2], dim=-1)
        v_weight = torch.clamp(foot_vxy / max(v_ref, 1e-4), min=0.0, max=1.0)
        swing_mask = single_stance & (~in_contact[:, idx]) & moving
        total_pen = total_pen + torch.sum(torch.square(excess_xy), dim=-1) * v_weight * swing_mask.float()
    return total_pen


def base_lin_vel_y_sway_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cmd_y_deadband: float = 0.05,
) -> torch.Tensor:
    """Penalize unwanted lateral base velocity (side-to-side waddle) during straight walking."""
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd_y = torch.abs(env.command_manager.get_command(command_name)[:, 1])
    straight = (cmd_y < cmd_y_deadband).float()
    return torch.square(asset.data.root_lin_vel_b.torch[:, 1]) * straight


def link_orientation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize non-flat link orientation using L2 squared kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    link_quat = asset.data.body_quat_w.torch[:, asset_cfg.body_ids[0], :]
    gravity_w = torch.nn.functional.normalize(asset.data.GRAVITY_VEC_W.torch, dim=-1)
    link_projected_gravity = quat_apply_inverse(link_quat, gravity_w)

    return torch.sum(torch.square(link_projected_gravity[:, :2]), dim=1)


def link_ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize xy angular velocity of specified link(s) in world frame using L2 squared kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    link_ang_vel_xy = asset.data.body_ang_vel_w.torch[:, asset_cfg.body_ids, :2]
    return torch.sum(torch.square(link_ang_vel_xy), dim=(1, 2))


def feet_stumble(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_ratio: float = 4.0,
    continuous_xy_threshold: float | None = None,
    continuous_xy_scale: float = 100.0,
) -> torch.Tensor:
    """Penalize feet hitting vertical surfaces (risers)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, :2], dim=2)
    reward = torch.any(forces_xy > force_ratio * forces_z, dim=1).float()
    if continuous_xy_threshold is not None:
        oblique_or_swing = (forces_xy > force_ratio * forces_z) | (forces_z < 5.0)
        excess_xy = torch.clamp(forces_xy - continuous_xy_threshold, min=0.0) * oblique_or_swing.float()
        reward = reward + torch.sum(excess_xy, dim=1) / continuous_xy_scale
    return reward


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) using exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b.torch[:, :2]),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) using exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b.torch[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)


def volume_points_penetration(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    tolerance: float = 0.0,
    static_vel_floor: float = 0.0,
    subtract_tolerance: bool = False,
) -> torch.Tensor:
    """Penalize the penetration of volume points into the environment."""
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    penetration = volume_sensor.data.penetration_offset  # (N, B_, P_, 3)
    penetration = penetration.flatten(1, 2)
    penetration_depth = torch.norm(penetration, dim=-1)
    in_obstacle = (penetration_depth > tolerance).float()
    eff_depth = torch.clamp(penetration_depth - tolerance, min=0.0) if subtract_tolerance else penetration_depth
    points_vel = volume_sensor.data.points_vel_w.flatten(1, 2)
    points_vel_norm = torch.norm(points_vel, dim=-1)
    velocity_times_penetration = in_obstacle * (points_vel_norm + static_vel_floor + 1e-6) * eff_depth

    return torch.sum(velocity_times_penetration, dim=-1)


def volume_points_penetration_feet(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    tolerance: float = 0.0,
    enable_terrain_foot_weights: bool = False,
    stairs_weight_min: float = 0.2,
    stairs_weight_max: float = 1.0,
    static_vel_floor: float = 0.0,
    subtract_tolerance: bool = False,
) -> torch.Tensor:
    """Penalize volume-point penetration into virtual edge obstacles.

    With ``enable_terrain_foot_weights``, sole points use a unified mid-heavy
    profile (heel/toe at ``stairs_weight_min``, mid-foot at ``stairs_weight_max``).
    Setting ``static_vel_floor > 0`` prevents zero-velocity stance feet perched on
    stair edges from evading the penalty.
    """
    volume_sensor: VolumePoints = env.scene.sensors[sensor_cfg.name]
    penetration = volume_sensor.data.penetration_offset  # (N, B_, P_, 3)
    num_envs, num_bodies, num_points, _ = penetration.shape
    penetration = penetration.flatten(1, 2)
    penetration_depth = torch.norm(penetration, dim=-1)
    in_obstacle = (penetration_depth > tolerance).float()
    eff_depth = torch.clamp(penetration_depth - tolerance, min=0.0) if subtract_tolerance else penetration_depth
    points_vel = volume_sensor.data.points_vel_w.flatten(1, 2)
    points_vel_norm = torch.norm(points_vel, dim=-1)
    velocity_times_penetration = in_obstacle * (points_vel_norm + static_vel_floor + 1e-6) * eff_depth

    if enable_terrain_foot_weights:
        local_x = grid3d_points_generator(volume_sensor.cfg.points_generator).to(env.device)[:, 0]
        x_min, x_max = local_x.min(), local_x.max()
        x_frac = ((local_x - x_min) / (x_max - x_min + 1e-8)).clamp(0.0, 1.0)
        w = stairs_weight_min + (stairs_weight_max - stairs_weight_min) * (
            1.0 - 2.0 * torch.abs(x_frac - 0.5)
        )
        velocity_times_penetration = (
            velocity_times_penetration.view(num_envs, num_bodies, num_points)
            * w.view(1, 1, -1)
        ).flatten(1, 2)

    return torch.sum(velocity_times_penetration, dim=-1)


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize world-frame foot XY linear speed + yaw angular speed while in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, :].norm(dim=-1) > threshold
    )
    v_lin_xy = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    omega_yaw = asset.data.body_ang_vel_w.torch[:, asset_cfg.body_ids, 2]
    penalty = v_lin_xy.norm(dim=-1) + omega_yaw.abs()
    return torch.sum(penalty * contacts, dim=1)


def motors_power_square(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,
    normalize_by_num_joints: bool = False,
):
    asset: Articulation = env.scene[asset_cfg.name]
    power_j = asset.data.applied_torque.torch * asset.data.joint_vel.torch
    if normalize_by_stiffness:
        for _, actuator in asset.actuators.items():
            power_j[:, actuator.joint_indices] /= actuator.stiffness
    power_j = power_j[:, asset_cfg.joint_ids]
    power = torch.sum(torch.square(power_j), dim=-1)
    if normalize_by_num_joints:
        power /= power_j.shape[-1]
    return power


def applied_torque_limits_by_ratio(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_ratio: float = 0.8,
):
    """Penalize when the applied torque exceeds a certain ratio of the joint torque limit."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_effort_limits = asset.data.joint_effort_limits.torch[:, asset_cfg.joint_ids]
    applied_torque = torch.abs(asset.data.applied_torque.torch[:, asset_cfg.joint_ids])
    out_of_limits = (applied_torque - joint_effort_limits * limit_ratio).clip(min=0)
    return torch.sum(torch.square(out_of_limits), dim=-1)


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds."""
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    forces = contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    in_contact = forces.norm(dim=-1).amax(dim=1) > 1.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, min=0.0, max=threshold)
    command = env.command_manager.get_command(command_name)
    moving = command[:, :2].norm(dim=1) + command[:, 2].abs() > 0.01
    upright = (-asset.data.projected_gravity_b.torch[:, 2]).clamp(0.0, 0.7) / 0.7
    return reward * moving * upright
