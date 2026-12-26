# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-1 Safe Stair-Climbing Parkour configuration for Unitree G1 (29-DoF) + Orbbec Gemini 335.

Strictly preserves the observation and action interfaces of ``G1_29DoF-Parkour`` so checkpoints
from the baseline run can be seamlessly resumed with ``--checkpoint=/path/to/model_XXXXX.pt``.

Adds:
  1. Enlarged-footprint safe tread margin reward (Cipriano R1 + PolygMap eroded tread core).
  2. Static-velocity floor on ``volume_points_penetration_feet`` + expanded upper-toe volume grid.
  3. Training-time dual CBF-RL swing-leg riser clearance filter + bounded CBF reward (arXiv:2510.14959v6),
     using RSS-corrected dynamic margins for the 35-deg Orbbec Gemini 335 sensor (zero filter at play/deploy).
  4. Stair-adaptive swing clearance shaping and tightened oblique riser-stumble penalty.
  5. Realistic Gemini 335 depth noise, pixel dropout, 20-60 ms latency, and calibrated bracket jitter.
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
    G1ParkourEnvCfg,
    G1ParkourEnvCfg_PLAY,
)
from robolab.tasks.manager_based.parkour.managers import MultiRewardCfg
from robolab.tasks.manager_based.parkour.parkour_env_cfg import ParkourRewardsCfg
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

# Cipriano R1 enlarged footprint ray patch: +2 cm beyond toe/heel, +1 cm laterally
SAFE_FOOT_HEIGHT_SCAN_SIZE = (0.22, 0.06)

# 8 cm virtual edge cylinder detection envelope so CBF anticipates edges before breaching 3.5-4.5 cm margin
SAFE_EDGE_CYLINDER_RADIUS = 0.08
SAFE_FEET_EDGE_TOLERANCE = 0.045  # effective feet edge penalty radius = 0.08 - 0.045 = 3.5 cm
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
    """Training-time closed-form CBF-RL safety filter settings for swing legs."""

    enabled: bool = True
    apply_action_filter: bool = True
    volume_sensor_name: str = "leg_volume_points"
    contact_sensor_name: str = "contact_forces"
    contact_threshold: float = 1.0
    cylinder_radius: float = SAFE_EDGE_CYLINDER_RADIUS
    # RSS-corrected Gemini 335 dynamic margins (35-deg projection + residual latency)
    margin_xy: float = 0.032  # static/noise/tracking RSS horizontal base (3.2 cm)
    margin_z: float = 0.026   # static/noise/tracking RSS vertical base (2.6 cm)
    tau_res: float = 0.015    # residual latency after 500 Hz proprioceptive prediction (15 ms)
    min_margin: float = 0.024
    max_margin: float = 0.056
    alpha: float = 10.0       # 1 - dt*alpha = 0.8 in [0, 1) (CBF-RL Theorem 1)
    max_joint_correction: float = 0.12  # rad cap per control step on swing leg only
    reward_sigma: float = 0.05          # rad scale in exp(-||dq||^2 / sigma^2) - 1
    legs: tuple[dict, ...] = field(default_factory=lambda: G1_SWING_LEGS_CBF_SPEC)


@configclass
class G1SafeParkourRewardsCfg(ParkourRewardsCfg):
    """Extends ParkourRewardsCfg with safe tread margin and CBF-RL swing clearance terms."""

    feet_tread_safe_margin = RewTerm(
        func=mdp.feet_tread_safe_margin,
        weight=-1.5,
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
            "flat_tolerance": 0.018,
            "min_flat_ratio": 0.85,
            "contact_threshold": 5.0,
            # Unitree G1 foot geometry (ankle_roll_link origin x=0): heel=-5.5cm, ankle=0cm (anti-tip redline),
            # sole_center=+3.5cm, toe=+12.5cm. Standard 28-30cm stairs use core_x_bounds=(-0.055, 0.065) &
            # min_flat_ratio=0.85; for narrow 22-24cm outdoor stairs, narrow to (-0.02, 0.08) & 0.78.
            "sole_x_bounds": (-0.055, 0.125),
            "core_x_bounds": (-0.055, 0.065),
            "coverage_penalty_scale": 1.5,
        },
    )

    swing_toe_riser_cbf = RewTerm(
        func=mdp.swing_toe_riser_cbf_reward,
        weight=1.5,  # reward values are <= 0, so positive weight applies CBF penalty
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
        weight=0.8,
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
            "target_clearance": 0.045,
            "std": 0.05,
        },
    )


@configclass
class G1SafeRewardsCfg(MultiRewardCfg):
    rewards: G1SafeParkourRewardsCfg = G1SafeParkourRewardsCfg()


@configclass
class G1ParkourSafeEnvCfg(G1ParkourEnvCfg):
    rewards: G1SafeRewardsCfg = G1SafeRewardsCfg()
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

        # 2. Expanded foot volume points (include toe cap / instep) & Cipriano R1 enlarged ray patch
        self.scene.leg_volume_points.points_generator = SAFE_FEET_VOLUME_POINTS_GRID
        for scanner_cfg in (self.scene.left_height_scanner, self.scene.right_height_scanner):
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

        # 4. SafeStair reward tuning (fixes static zero-vel bug & tightens stumble)
        self.rewards.rewards.feet_at_plane.weight = -0.5
        self.rewards.rewards.volume_points_penetration_feet.weight = -20.0
        self.rewards.rewards.volume_points_penetration_feet.params.update(
            {
                "tolerance": SAFE_FEET_EDGE_TOLERANCE,
                "subtract_tolerance": True,
                "static_vel_floor": 0.35,
                "stairs_weight_min": 0.25,
                "stairs_weight_max": 1.0,
            }
        )
        self.rewards.rewards.volume_points_penetration_knee.weight = -15.0
        self.rewards.rewards.volume_points_penetration_knee.params.update(
            {
                "tolerance": SAFE_KNEE_EDGE_TOLERANCE,
                "subtract_tolerance": True,
                "static_vel_floor": 0.15,
            }
        )
        self.rewards.rewards.feet_stumble.weight = -5.0
        self.rewards.rewards.feet_stumble.params.update(
            {
                "force_ratio": 1.5,
                "continuous_xy_threshold": 12.0,
                "continuous_xy_scale": 80.0,
            }
        )

        # 5. Keep curriculum weights high for fine-tuning resume (do not collapse back to -1.0)
        self.curriculum.volume_points_penetration_weight_feet.params["init_weight"] = -12.0
        self.curriculum.volume_points_penetration_weight_feet.params["final_weight"] = -35.0
        self.curriculum.volume_points_penetration_weight_knee.params["init_weight"] = -10.0
        self.curriculum.volume_points_penetration_weight_knee.params["final_weight"] = -35.0
        self.curriculum.feet_stumble_weight.params["init_weight"] = -3.0
        self.curriculum.feet_stumble_weight.params["final_weight"] = -10.0
        self.curriculum.undesired_contacts_weight.params["init_weight"] = -5.0
        self.curriculum.undesired_contacts_weight.params["final_weight"] = -10.0


@configclass
class G1ParkourSafeEnvCfg_PLAY(G1ParkourSafeEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Zero runtime filter at play/deployment (policy internalizes CBF safety)
        self.cbf_filter.enabled = False
        self.cbf_filter.apply_action_filter = False

        # Mirror G1ParkourEnvCfg_PLAY evaluation setup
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
