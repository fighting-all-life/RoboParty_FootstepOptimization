# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 EDU (29-DoF) + Orbbec Gemini 335 (35 deg head bracket) Parkour configuration."""

import copy
import os

from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.sensors.ray_caster.patterns import PinholeCameraPatternCfg
from isaaclab.utils import configclass

from robolab import ROBOLAB_ROOT_DIR
from robolab.assets.robots.unitree_g1 import (
    G1_29DOF_BODY_ORDER,
    G1_29DOF_CFG,
    G1_29DOF_JOINT_ORDER,
)
from robolab.sensors import Grid3dPointsGeneratorCfg, get_link_prim_targets
from robolab.tasks.direct.base import mdp as locomotion_mdp
from robolab.tasks.manager_based.parkour.parkour_env_cfg import ParkourEnvCfg
from robolab.tasks.manager_based.parkour.terrain_generator_cfg import ROUGH_TERRAINS_CFG

# ==============================================================================
# 相机模式开关（训练 / Sim2Sim / 实机必须保持严格一致！）
# - "raw_depth": 原始深度流 848x480 (推荐：FOV 91.72°x60.51°，近场盲区最小 0.67m，无 D2C 黑边)
# - "d2c_depth": 机载 D2C 对齐深度流 848x480 (复用已有视觉服务时选用：FOV 85.36°x55.10°)
# ==============================================================================
GEMINI335_MODE = "raw_depth"

GEMINI335_PROFILES = {
    "raw_depth": {
        # T_torso_depth = T_torso_color @ T_color_depth（来自本机标定文档）
        "pos": (0.100088, 0.014053, 0.403949),
        "rot_xyzw": (0.000168, 0.300111, 0.001929, 0.953902),
        # focal_length=1.0 -> aperture = width/fx, height/fy (848/411.457367, 480/411.457367)
        "h_aperture": 848.0 / 411.457367,  # 2.060967 -> fovx = 91.72°
        "v_aperture": 480.0 / 411.457367,  # 1.166585 -> fovy = 60.51°
    },
    "d2c_depth": {
        # 直接采用 T_torso_color（光心 (101.633, 0, 402.900) mm，下倾 35.0°）
        "pos": (0.101633, 0.0, 0.402900),
        "rot_xyzw": (0.0, 0.300706, 0.0, 0.953717),
        # 848/459.826782, 480/460.041077
        "h_aperture": 848.0 / 459.826782,  # 1.844173 -> fovx = 85.36°
        "v_aperture": 480.0 / 460.041077,  # 1.043385 -> fovy = 55.10°
    },
}

# 35° 下倾角适配：跳 10 帧 (0.20s/帧) × 8 帧 = 1.40s 记忆，完整跨越 0.67m 近场盲区
DEPTH_HISTORY_SKIP_FRAMES = 10
DEPTH_NUM_OUTPUT_FRAMES = 8
DEPTH_RING_CAPACITY = (DEPTH_NUM_OUTPUT_FRAMES - 1) * DEPTH_HISTORY_SKIP_FRAMES + 2  # 72 (含 max_delay=1)
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 3.0

KEY_BODY_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]

AMP_NUM_STEPS = 3

FEET_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.055,
    x_max=0.125,
    x_num=19,
    y_min=-0.035,
    y_max=0.035,
    y_num=8,
    z_min=-0.035,
    z_max=-0.015,
    z_num=3,
)

FOOT_HEIGHT_SCAN_RESOLUTION = 0.01
FOOT_HEIGHT_SCAN_RAY_START_HEIGHT = 20.0
FOOT_HEIGHT_SCAN_CENTER = (
    0.5 * (FEET_VOLUME_POINTS_GRID.x_min + FEET_VOLUME_POINTS_GRID.x_max),
    0.5 * (FEET_VOLUME_POINTS_GRID.y_min + FEET_VOLUME_POINTS_GRID.y_max),
)
FOOT_HEIGHT_SCAN_SIZE = (
    FEET_VOLUME_POINTS_GRID.x_max - FEET_VOLUME_POINTS_GRID.x_min,
    0.04,
)

KNEE_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.03,
    x_max=0.08,
    x_num=12,
    y_min=-0.04,
    y_max=0.04,
    y_num=9,
    z_min=-0.28,
    z_max=0.0,
    z_num=29,
)

ROUGH_TERRAINS_CFG_PLAY = copy.deepcopy(ROUGH_TERRAINS_CFG)
for _name, _sub_cfg in ROUGH_TERRAINS_CFG_PLAY.sub_terrains.items():
    _sub_cfg.wall_prob = [0.0, 0.0, 0.0, 0.0]


@configclass
class G1ParkourEnvCfg(ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        cam_profile = GEMINI335_PROFILES[GEMINI335_MODE]

        self.scene.num_envs = 2048  # 24GB 显存推荐 2048；48GB+ 可用 CLI --num_envs=4096
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG
        self.scene.robot = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.82)

        # 锁定 29-DoF 动作顺序与 unitree_sdk2 一致
        self.actions.joint_pos.joint_names = list(G1_29DOF_JOINT_ORDER)
        self.actions.joint_pos.preserve_order = True

        # 覆盖基类硬编码的 base_link -> pelvis
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"

        # 足部/膝部虚拟防撞点阵 + 足底高度扫描仪
        self.scene.leg_volume_points.points_generator = FEET_VOLUME_POINTS_GRID
        self.scene.knee_volume_points.points_generator = KNEE_VOLUME_POINTS_GRID
        for scanner_cfg in (self.scene.left_height_scanner, self.scene.right_height_scanner):
            scanner_cfg.offset.pos = (*FOOT_HEIGHT_SCAN_CENTER, FOOT_HEIGHT_SCAN_RAY_START_HEIGHT)
            scanner_cfg.pattern_cfg.size = FOOT_HEIGHT_SCAN_SIZE
            scanner_cfg.pattern_cfg.resolution = FOOT_HEIGHT_SCAN_RESOLUTION

        # ======================================================================
        # Orbbec Gemini 335 头部 35° 支架相机配置（完全替代被遮挡的原 D435i）
        # ======================================================================
        self.scene.camera.prim_path = (
            "{ENV_REGEX_NS}/Robot/Geometry/pelvis/waist_yaw_link/waist_roll_link/torso_link"
        )
        self.scene.camera.pattern_cfg = PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=cam_profile["h_aperture"],
            vertical_aperture=cam_profile["v_aperture"],
            width=64,
            height=36,
        )
        self.scene.camera.offset.pos = cam_profile["pos"]
        self.scene.camera.offset.rot = cam_profile["rot_xyzw"]
        self.scene.camera.min_distance = DEPTH_MIN_M
        self.scene.camera.max_distance = DEPTH_MAX_M
        self.scene.camera.noise_pipeline["gaussian_noise"].min_value = DEPTH_MIN_M
        self.scene.camera.noise_pipeline["gaussian_noise"].max_value = DEPTH_MAX_M
        self.scene.camera.noise_pipeline["depth_normalization"].depth_range = (DEPTH_MIN_M, DEPTH_MAX_M)
        self.scene.camera.data_histories = {"distance_to_image_plane_noised": DEPTH_RING_CAPACITY}
        self.scene.camera.mesh_prim_paths.extend(get_link_prim_targets(list(G1_29DOF_BODY_ORDER)))

        # 同步调整深度历史采样步距为 10 帧（0.20 s 间隔 × 8 帧 = 1.40 s）
        self.observations.depth.depth_image.params["history_skip_frames"] = DEPTH_HISTORY_SKIP_FRAMES
        self.observations.depth.depth_image.params["num_output_frames"] = DEPTH_NUM_OUTPUT_FRAMES

        # 16 条 G1 AMP 参考动作（平地行走 + 8 条上下楼梯/跑楼梯）
        self.motion_data.motion_dataset.motion_data_dir = os.path.join(
            ROBOLAB_ROOT_DIR, "data", "motions", "g1_amp"
        )
        self.motion_data.motion_dataset.key_body_names = KEY_BODY_NAMES
        self.motion_data.motion_dataset.quaternion_order = "xyzw"
        self.motion_data.motion_dataset.target_fps = 120
        self.motion_data.motion_dataset.motion_data_weights = {
            "neutral_walk_ff_180_R_002__A534": 1,
            "neutral_walk_ff_180_R_002__A534_M": 1,
            "move_l": 1,
            "move_r": 1,
            "stand_still": 1,
            "turn_l": 1,
            "turn_r": 1,
            "move_back": 1,
            "stairs_climbing_down_loop_R_102__A301_M": 1,
            "stairs_climbing_down_stop_R_103__A301": 1,
            "stairs_climbing_up_start_R_001__A300": 1,
            "stairs_climbing_down_loop_R_001__A300": 1,
            "stairs_climbing_down_stop_R_001__A300": 1,
            "stairs_climbing_jog_down_loop_R_001__A300": 1,
            "stairs_climbing_jog_down_stop_R_001__A300": 1,
            "stairs_climbing_jog_up_start_R_001__A300": 1,
        }
        self.animation.animation.num_steps_to_use = AMP_NUM_STEPS
        self.observations.disc.history_length = AMP_NUM_STEPS
        self.observations.disc.key_body_pos_b.params = {
            "asset_cfg": SceneEntityCfg(
                name="robot",
                body_names=KEY_BODY_NAMES,
                preserve_order=True,
            )
        }

        # 奖励项对齐 G1 29-DoF 关节与连杆名
        self.rewards.rewards.leg_yaw_deviation.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=[".*_hip_yaw_joint"]
        )
        self.rewards.rewards.pelvis_orientation_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names="torso_link"
        )
        self.rewards.rewards.pelvis_ang_vel_xy_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names="torso_link"
        )
        self.rewards.rewards.feet_at_plane.params["height_offset"] = 0.035
        self.rewards.rewards.feet_at_plane.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )
        self.rewards.rewards.joint_deviation_upper_body.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            joint_names=[".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        )

        # 终止条件与域随机化对齐 G1（含头部支架额外负载裕度）
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=["torso_link"]
        )
        self.terminations.root_height.params["minimum_height"] = 0.45
        self.events.foot_torsional_friction = EventTerm(
            func=locomotion_mdp.randomize_foot_torsional_friction,
            mode="startup",
            params={"foot_body_names": ("left_ankle_roll_link", "right_ankle_roll_link")},
        )
        if getattr(self.events, "add_base_mass", None) is not None:
            self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names="torso_link")
            self.events.add_base_mass.params["mass_distribution_params"] = (-0.8, 1.5)
        if getattr(self.events, "randomize_rigid_body_com", None) is not None:
            self.events.randomize_rigid_body_com.params["asset_cfg"] = SceneEntityCfg(
                "robot", body_names=["pelvis", "torso_link"]
            )
            self.events.randomize_rigid_body_com.params["com_range"] = {a: (-0.03, 0.03) for a in ("x", "y", "z")}


@configclass
class G1ParkourEnvCfg_PLAY(G1ParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = ROUGH_TERRAINS_CFG_PLAY
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.episode_length_s = 15.0
        self.terminations.root_height = None
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 1
            self.scene.terrain.terrain_generator.num_cols = 1
        self.scene.leg_volume_points.debug_vis = True
        self.scene.knee_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }
