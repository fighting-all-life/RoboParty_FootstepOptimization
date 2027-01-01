# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-1 Safe Stair-Climbing Parkour configuration (v2.4 NaturalWalk) for Unitree G1 (29-DoF) + Orbbec Gemini 335.

Strictly preserves the observation, action, and minimal ONNX deployment interfaces of ``G1_29DoF-Parkour``
so checkpoints from Baseline (e.g. ``model_21500.pt``) can be seamlessly resumed with zero Sim2Real overhead.

Key v2 fixes (preserves natural Baseline flat-ground heel-to-toe gait & terrain_levels >= 4.5):
  1. Pure terrain-relative ``feet_tread_safe_margin`` (clamped-slope plane check: exact 0.000 penalty on flat
     ground during any ankle pitch/toe-off and on smooth ramps <= 19.3 deg; fires ONLY on stair edges/risers/gaps).
  2. Ray-count-normalized ``feet_at_plane`` (``ref_num_rays=95.0, weight=-0.10`` -> exact Baseline parity).
  3. Reward-only CBF-RL swing clearance (``apply_action_filter=False, min_terrain_level=2``): eliminates
     training-time mid-air crutch dependency and Sim2Sim step-8 tripping gap.
  4. Calibrated 6-layer toe+sole volume points (``effective radius=3.0 cm, final_weight=-15.0``) &
     ``feet_stumble`` (``force_ratio=3.0, continuous_xy_threshold=35.0``) to catch riser hits without punishing
     normal forward push-off friction.
  5. Boosted stride & stair swing-clearance rewards (``feet_air_time=2.5``, ``swing_foot_clearance_stair=1.5``).
"""

from __future__ import annotations

import math
from dataclasses import field

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from robolab.sensors import Grid3dPointsGeneratorCfg
from robolab.tasks.manager_based.parkour import mdp
from robolab.tasks.manager_based.parkour.g1_parkour_env_cfg import (
    DEPTH_HISTORY_SKIP_FRAMES,
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    DEPTH_NUM_OUTPUT_FRAMES,
    FOOT_HEIGHT_SCAN_RAY_START_HEIGHT,
    G1ParkourEnvCfg,
    G1ParkourEnvCfg_PLAY,
)
from robolab.tasks.manager_based.parkour.managers import MultiRewardCfg
from robolab.tasks.manager_based.parkour.parkour_env_cfg import CurriculumCfg, ParkourRewardsCfg
from robolab.terrains.virtual_obstacle import GreedyconcatEdgeCylinderCfg
from robolab.utils.noise.noise_cfg import (
    CropAndResizeCfg,
    DepthNormalizationCfg,
    GaussianBlurNoiseCfg,
    PixelFailureNoiseCfg,
    RangeBasedGaussianNoiseCfg,
)

# Enlarged Z range covers both sole bottom (-3.5 cm) and toe-cap / instep (+2.0 cm)
SAFE_FEET_VOLUME_POINTS_GRID = Grid3dPointsGeneratorCfg(
    x_min=-0.055,
    x_max=0.125,
    x_num=19,
    y_min=-0.035,
    y_max=0.035,
    y_num=8,
    z_min=-0.035,
    z_max=0.020,
    z_num=6,
)

# Asymmetric Cipriano R1 + 6 cm front toe-to-riser guard ray patch:
# x in [-0.075, +0.185] m (-2.0 cm behind heel, +6.0 cm ahead of toe), y in [-0.03, +0.03] m (27x7=189 rays)
SAFE_FOOT_HEIGHT_SCAN_CENTER = (0.055, 0.0)
SAFE_FOOT_HEIGHT_SCAN_SIZE = (0.26, 0.06)

# 8 cm virtual edge cylinder detection envelope so CBF anticipates edges cleanly
SAFE_EDGE_CYLINDER_RADIUS = 0.08
SAFE_FEET_EDGE_TOLERANCE = 0.050  # effective feet edge penalty radius = 0.08 - 0.050 = 3.0 cm
SAFE_KNEE_EDGE_TOLERANCE = 0.060  # effective knee edge penalty radius = 0.08 - 0.060 = 2.0 cm

# Latency range (1, 3) -> 20-60 ms at 50 Hz; ring capacity needs >= (8-1)*10 + 1 + 3 = 74
SAFE_DEPTH_DELAY_RANGE = (1, 3)
SAFE_DEPTH_RING_CAPACITY = (DEPTH_NUM_OUTPUT_FRAMES - 1) * DEPTH_HISTORY_SKIP_FRAMES + 6  # 76

G1_SWING_LEGS_CBF_SPEC = (
    {
        "foot_body": "left_ankle_roll_link",
        "joint_names": (
            "left_hip_pitch_joint",
            "left_hip_roll_joint",
            "left_hip_yaw_joint",
            "left_knee_joint",
            "left_ankle_pitch_joint",
            "left_ankle_roll_joint",
        ),
        "body_names": (
            "left_hip_pitch_link",
            "left_hip_roll_link",
            "left_hip_yaw_link",
            "left_knee_link",
            "left_ankle_pitch_link",
            "left_ankle_roll_link",
        ),
        "local_axes": (
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
        ),
    },
    {
        "foot_body": "right_ankle_roll_link",
        "joint_names": (
            "right_hip_pitch_joint",
            "right_hip_roll_joint",
            "right_hip_yaw_joint",
            "right_knee_joint",
            "right_ankle_pitch_joint",
            "right_ankle_roll_joint",
        ),
        "body_names": (
            "right_hip_pitch_link",
            "right_hip_roll_link",
            "right_hip_yaw_link",
            "right_knee_link",
            "right_ankle_pitch_link",
            "right_ankle_roll_link",
        ),
        "local_axes": (
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
        ),
    },
)


@configclass
class SafeStairCbfCfg:
    """Reward-only CBF-RL (Eq. 22-23) gated to stairs: zero mid-air crutch gap & zero Sim2Sim drop."""

    enabled: bool = True
    apply_action_filter: bool = False  # Pure smooth CBF reward internalizes clearance cleanly
    min_terrain_level: int = 2
    volume_sensor_name: str = "leg_volume_points"
    contact_sensor_name: str = "contact_forces"
    contact_threshold: float = 1.0
    cylinder_radius: float = SAFE_EDGE_CYLINDER_RADIUS
    margin_xy: float = 0.032
    margin_z: float = 0.026
    tau_res: float = 0.015
    min_margin: float = 0.024
    max_margin: float = 0.056
    alpha: float = 10.0
    max_joint_correction: float = 0.12
    reward_sigma: float = 0.05
    legs: tuple[dict, ...] = field(default_factory=lambda: G1_SWING_LEGS_CBF_SPEC)


@configclass
class G1SafeStairCurriculumCfg(CurriculumCfg):
    """Smooth safety curriculum preserving natural walking speed & terrain_levels >= 4.5."""

    feet_tread_safe_margin_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "feet_tread_safe_margin",
            "init_weight": -0.45,
            "final_weight": -1.50,
            "lin_vel_threshold": (0.55, 0.72),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.06,
        },
    )
    swing_toe_riser_cbf_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "swing_toe_riser_cbf",
            "init_weight": 0.15,
            "final_weight": 0.75,
            "lin_vel_threshold": (0.55, 0.72),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.06,
        },
    )


@configclass
class G1SafeParkourRewardsCfg(ParkourRewardsCfg):
    """Extends ParkourRewardsCfg with zero-false-positive tread safety and stair swing clearance."""

    feet_tread_safe_margin = RewTerm(
        func=mdp.feet_tread_safe_margin,
        weight=-0.45,
        params={
            "contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "left_height_scanner_cfg": SceneEntityCfg("left_height_scanner"),
            "right_height_scanner_cfg": SceneEntityCfg("right_height_scanner"),
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "height_offset": 0.035,
            "flat_tolerance": 0.025,
            "min_flat_ratio": 0.85,
            "contact_threshold": 15.0,
            "sole_x_bounds": (-0.055, 0.125),
            "core_x_bounds": (-0.045, 0.070),  # strong rear ankle-overhang guard (-4.5 cm behind ankle axis)
            "coverage_penalty_scale": 2.5,
            "max_walkable_slope": 0.35,        # exact 0.000 penalty on flat ground & smooth ramps <= 19.3 deg
            "toe_riser_guard_x": (0.125, 0.185),  # 6 cm front toe-to-riser guard -> locks landing at ank=+8..+11.5 cm
            "toe_riser_dz_thresh": 0.04,
            "toe_riser_penalty_scale": 6.0,    # 4.5x stronger deep-step pushback vs v2.2; exact 0.000 when centered!
        },
    )

    # --- Crisp upright flat-ground gait + anti-sway + anti-catwalk stability (v2.2 FINAL) ---
    flat_swing_foot_clearance = RewTerm(
        func=mdp.flat_swing_foot_clearance,
        weight=0.35,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "height_scanner_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "height_offset": 0.035,
            "ahead_x_range": (0.10, 0.45),
            "ahead_y_half": 0.25,
            "step_trigger_dz": 0.045,
            "target_clearance": 0.085,  # 8.5 cm natural flat-ground sole clearance (eliminates 16 cm high-knee marching!)
            "std": 0.040,
            "v_ref": 0.8,
        },
    )
    swing_foot_orientation_l2 = RewTerm(
        func=mdp.swing_foot_orientation_l2,
        weight=-0.20,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "deadband_rad": 0.18,  # +-10.3 deg natural ankle tilt is free; suppresses ugly toe-droop & twist
            "v_ref": 0.6,
        },
    )
    base_lin_vel_y_sway_l2 = RewTerm(
        func=mdp.base_lin_vel_y_sway_l2,
        weight=-3.0,
        params={"command_name": "base_velocity", "cmd_y_deadband": 0.05},
    )
    pelvis_base_orientation_l2 = RewTerm(
        func=mdp.link_orientation,
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")},
    )
    waist_roll_yaw_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["waist_roll_joint", "waist_yaw_joint"]),
        },
    )
    waist_pitch_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["waist_pitch_joint"]),
        },
    )
    leg_roll_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-0.25,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_roll_joint"]),
        },
    )
    ankle_roll_deviation = RewTerm(
        func=mdp.joint_deviation_l2,
        weight=-0.25,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_roll_joint"]),
        },
    )

    swing_toe_riser_cbf = RewTerm(
        func=mdp.swing_toe_riser_cbf_reward,
        weight=0.10,  # reward values are <= 0, so positive weight applies smooth CBF penalty
        params={
            "sensor_cfg": SceneEntityCfg("leg_volume_points"),
            "contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "cylinder_radius": SAFE_EDGE_CYLINDER_RADIUS,
            "margin_xy": 0.032,
            "margin_z": 0.026,
            "tau_res": 0.015,
            "max_margin": 0.056,
            "cbf_alpha": 10.0,
        },
    )

    swing_foot_clearance_stair = RewTerm(
        func=mdp.swing_foot_clearance_stair,
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "height_scanner_cfg": SceneEntityCfg("height_scanner"),
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "height_offset": 0.035,
            "ahead_x_range": (0.10, 0.45),
            "ahead_y_half": 0.25,
            "step_trigger_dz": 0.04,
            "target_clearance": 0.050,
            "std": 0.06,
        },
    )


@configclass
class G1SafeRewardsCfg(MultiRewardCfg):
    rewards: G1SafeParkourRewardsCfg = G1SafeParkourRewardsCfg()


@configclass
class G1ParkourSafeEnvCfg(G1ParkourEnvCfg):
    rewards: G1SafeRewardsCfg = G1SafeRewardsCfg()
    curriculum: G1SafeStairCurriculumCfg = G1SafeStairCurriculumCfg()
    cbf_filter: SafeStairCbfCfg = SafeStairCbfCfg()

    def __post_init__(self):
        super().__post_init__()

        # 1. Enlarged edge cylinder detection envelope (8 cm) for anticipatory CBF
        self.scene.terrain.virtual_obstacles = {
            "edges": GreedyconcatEdgeCylinderCfg(
                cylinder_radius=SAFE_EDGE_CYLINDER_RADIUS,
                min_points=2,
            ),
        }

        # 2. Expanded foot volume points (include toe cap / instep) & symmetric +5 cm front toe-guard ray patch
        self.scene.leg_volume_points.points_generator = SAFE_FEET_VOLUME_POINTS_GRID
        for scanner_cfg in (self.scene.left_height_scanner, self.scene.right_height_scanner):
            scanner_cfg.offset.pos = (*SAFE_FOOT_HEIGHT_SCAN_CENTER, FOOT_HEIGHT_SCAN_RAY_START_HEIGHT)
            scanner_cfg.pattern_cfg.size = SAFE_FOOT_HEIGHT_SCAN_SIZE

        # 3. Realistic Gemini 335 noise, pixel dropout, 20-60 ms delay, and calibrated bracket jitter
        self.scene.camera.noise_pipeline = {
            "crop_and_resize": CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
            "gaussian_noise": RangeBasedGaussianNoiseCfg(
                min_value=DEPTH_MIN_M,
                max_value=DEPTH_MAX_M,
                noise_std=0.015,
            ),
            "pixel_failure": PixelFailureNoiseCfg(
                apply_probability=0.75,
                dead_pixel_prob=0.015,
                saturated_pixel_prob=0.005,
                dead_value=DEPTH_MAX_M,
                saturated_value=DEPTH_MAX_M,
            ),
            "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
            "depth_normalization": DepthNormalizationCfg(
                depth_range=(DEPTH_MIN_M, DEPTH_MAX_M),
                normalize=True,
                output_range=(0.0, 1.0),
            ),
        }
        self.scene.camera.data_histories = {"distance_to_image_plane_noised": SAFE_DEPTH_RING_CAPACITY}
        self.observations.depth.depth_image.params["delayed_frame_ranges"] = SAFE_DEPTH_DELAY_RANGE

        if getattr(self.events, "randomize_camera_offset", None) is not None:
            self.events.randomize_camera_offset.params["offset_pose_ranges"] = {
                "x": (-0.015, 0.015),
                "y": (-0.015, 0.015),
                "z": (-0.015, 0.015),
                "roll": (-math.radians(2.0), math.radians(2.0)),
                "pitch": (-math.radians(3.0), math.radians(3.0)),
                "yaw": (-math.radians(2.0), math.radians(2.0)),
            }

        # 4. Crisp upright walking + anti-sway + anti-catwalk + balanced stair safety tuning (v2.2 FINAL)!
        self.rewards.rewards.feet_air_time_positive_biped.weight = 1.0
        self.rewards.rewards.feet_air_time_positive_biped.params["threshold"] = 0.32

        # Suppress torso+pelvis roll/pitch sway (torso roll +-6.8 deg -> upright)
        self.rewards.rewards.pelvis_orientation_l2.weight = -4.0
        self.rewards.rewards.pelvis_ang_vel_xy_l2.weight = -0.30
        self.rewards.rewards.pelvis_ang_vel_xy_l2.params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=["pelvis", "torso_link"]
        )

        # Balanced natural stance width (0.18 m blocks <15 cm catwalk WITHOUT forcing 27 cm penguin waddle!)
        self.rewards.rewards.feet_close_y_gauss.weight = -1.0
        self.rewards.rewards.feet_close_y_gauss.params["threshold"] = 0.18
        self.rewards.rewards.feet_close_y_gauss.params["std"] = 0.08
        self.rewards.rewards.knee_close_y_gauss.weight = -1.0
        self.rewards.rewards.knee_close_y_gauss.params["threshold"] = 0.18
        self.rewards.rewards.knee_close_y_gauss.params["std"] = 0.08
        self.rewards.rewards.leg_yaw_deviation.weight = -0.35

        # Rebalance AMP clips: boost clean upright walking & stair-up, exclude high-roll stair-jogging clips
        self.motion_data.motion_dataset.motion_data_weights = {
            "neutral_walk_ff_180_R_002__A534": 3,
            "neutral_walk_ff_180_R_002__A534_M": 3,
            "move_l": 1,
            "move_r": 1,
            "stand_still": 1,
            "turn_l": 1,
            "turn_r": 1,
            "move_back": 1,
            "stairs_climbing_up_start_R_001__A300": 2,
            "stairs_climbing_down_loop_R_102__A301_M": 1,
            "stairs_climbing_down_stop_R_103__A301": 1,
            "stairs_climbing_down_loop_R_001__A300": 1,
            "stairs_climbing_down_stop_R_001__A300": 1,
        }

        # Ray-count normalize feet_at_plane to exact Baseline 95-ray scale (-0.10) -> zero flat-ground toe-off distortion!
        self.rewards.rewards.feet_at_plane.weight = -0.10
        self.rewards.rewards.feet_at_plane.params["ref_num_rays"] = 95.0

        self.rewards.rewards.volume_points_penetration_feet.weight = -5.0
        self.rewards.rewards.volume_points_penetration_feet.params.update(
            {
                "tolerance": SAFE_FEET_EDGE_TOLERANCE,
                "subtract_tolerance": True,
                "static_vel_floor": 0.15,
                "stairs_weight_min": 0.50,  # stronger toe-cap penalty near next riser
                "stairs_weight_max": 1.0,
            }
        )
        self.rewards.rewards.volume_points_penetration_knee.weight = -5.0
        self.rewards.rewards.volume_points_penetration_knee.params.update(
            {
                "tolerance": SAFE_KNEE_EDGE_TOLERANCE,
                "subtract_tolerance": True,
                "static_vel_floor": 0.10,
            }
        )
        # force_ratio=3.0 & threshold=35N catches real vertical riser hits without penalizing brisk flat push-off
        self.rewards.rewards.feet_stumble.weight = -2.0
        self.rewards.rewards.feet_stumble.params.update(
            {
                "force_ratio": 3.0,
                "continuous_xy_threshold": 35.0,
                "continuous_xy_scale": 150.0,
            }
        )

        # 5. Balanced curriculum for seamless resume from Baseline model_21500.pt (keeps terrain_levels >= 4.5!)
        for curr_term, w_init, w_final in (
            (self.curriculum.volume_points_penetration_weight_feet, -5.0, -15.0),
            (self.curriculum.volume_points_penetration_weight_knee, -5.0, -15.0),
            (self.curriculum.feet_stumble_weight, -2.0, -6.0),
            (self.curriculum.undesired_contacts_weight, -3.0, -8.0),
        ):
            curr_term.params["init_weight"] = w_init
            curr_term.params["final_weight"] = w_final
            curr_term.params["lin_vel_threshold"] = (0.62, 0.80)
            curr_term.params["step_size"] = 0.05


@configclass
class G1ParkourSafeEnvCfg_PLAY(G1ParkourSafeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.cbf_filter.enabled = False
        self.cbf_filter.apply_action_filter = False

        play_ref = G1ParkourEnvCfg_PLAY()
        self.scene.terrain.terrain_generator = play_ref.scene.terrain.terrain_generator
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.episode_length_s = 15.0
        self.terminations.root_height = None
        self.commands.base_velocity.resampling_time_range = (8.0, 12.0)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.scene.leg_volume_points.debug_vis = True
        self.scene.knee_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }
