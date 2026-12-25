# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-2 Explicit Stair Geometry + Gravity-Aligned 2.5D BEV Parkour configuration for Unitree G1 + Gemini 335.

Builds directly on top of Stage-1 ``G1ParkourSafeEnvCfg`` (retaining all Cipriano R1 safe-tread
margin rewards, CBF-RL swing-leg closed-form filtering, and RSS dynamic safety margins), while
upgrading exteroception from single-frame cropped 18x32 raw depth to:
  1. Gravity-aligned robot-centric 2.5D BEV (6 x 50 x 25) with 0.8 s sliding-window memory and
     PolygMap morphological safe-tread erosion channel (fills the 0.67 m near-field blind spot).
  2. Automatic privileged 6-D stair geometry ground truth (arXiv:2605.09944 + phase & confidence)
     for joint PPO + supervised explicit-geometry training.
  3. Wider stair-height curriculum (0.05-0.22 m) for outdoor / OOD generalization.
"""

from __future__ import annotations

import copy

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from robolab.tasks.manager_based.parkour import mdp
from robolab.tasks.manager_based.parkour.g1_parkour_env_cfg import (
    DEPTH_MAX_M,
    DEPTH_MIN_M,
    GEMINI335_MODE,
    G1ParkourEnvCfg_PLAY,
)
from robolab.tasks.manager_based.parkour.g1_parkour_safe_env_cfg import (
    G1ParkourSafeEnvCfg,
    SAFE_DEPTH_DELAY_RANGE,
)
from robolab.tasks.manager_based.parkour.parkour_env_cfg import ObservationsCfg
from robolab.tasks.manager_based.parkour.terrain_generator_cfg import ROUGH_TERRAINS_CFG
from robolab.utils.noise.noise_cfg import (
    GaussianBlurNoiseCfg,
    PixelFailureNoiseCfg,
    RangeBasedGaussianNoiseCfg,
)

# Stage-2 terrain generator with wider stair height generalization (0.05-0.22 m)
STAGE2_TERRAINS_CFG = copy.deepcopy(ROUGH_TERRAINS_CFG)
for _st_name in ("pyramid_stairs", "pyramid_stairs_inv"):
    if _st_name in STAGE2_TERRAINS_CFG.sub_terrains:
        STAGE2_TERRAINS_CFG.sub_terrains[_st_name].step_height_range = (0.05, 0.22)

# Only need a small ring buffer (max_delay=3 -> capacity 6) since BEV integrates history internally
BEV_DEPTH_RING_CAPACITY = 6


@configclass
class G1ExplicitBEVObservationsCfg(ObservationsCfg):
    """Replaces raw 18x32 depth stack with 6-channel 2.5D BEV and privileged stair_gt supervision."""

    # Disable unused raw depth group so RSL-RL rollout storage stays lean
    depth = None

    @configclass
    class BEVCfg(ObsGroup):
        """Robot-centric gravity-aligned 2.5D BEV (6 x 50 x 25 float32)."""

        local_bev = ObsTerm(
            func=mdp.gemini335_local_bev,
            params={
                "sensor_cfg": SceneEntityCfg("camera"),
                "asset_cfg": SceneEntityCfg("robot"),
                "data_type": "distance_to_image_plane_noised_history",
                "camera_mode": GEMINI335_MODE,
                "depth_min": DEPTH_MIN_M,
                "depth_max": DEPTH_MAX_M,
                "delayed_frame_ranges": SAFE_DEPTH_DELAY_RANGE,
                "x_min": -0.30,
                "x_max": 1.70,
                "y_min": -0.50,
                "y_max": 0.50,
                "resolution": 0.04,
                "z_clip": 0.80,
                "foot_height_offset": 0.035,
                "memory_decay": 0.94,
                "odom_noise_std_xy": 0.002,
                "odom_noise_std_yaw": 0.003,
                "flat_range_thresh": 0.025,
                "flat_grad_thresh": 0.025,
            },
            noise=None,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    bev: BEVCfg = BEVCfg()

    @configclass
    class TerrainGTCfg(ObsGroup):
        """Privileged 6-D explicit stair geometry ground truth (supervision only, never fed to Actor)."""

        stair_gt = ObsTerm(
            func=mdp.explicit_stair_geometry_gt,
            params={
                "sensor_cfg": SceneEntityCfg("stair_gt_scanner"),
                "step_dz_threshold": 0.038,
                "default_tread_depth": 0.30,
            },
            noise=None,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    terrain_gt: TerrainGTCfg = TerrainGTCfg()


@configclass
class G1ParkourExplicitBEVEnvCfg(G1ParkourSafeEnvCfg):
    observations: G1ExplicitBEVObservationsCfg = G1ExplicitBEVObservationsCfg()

    def __post_init__(self):
        # Temporarily guard parent __post_init__ lines that touch self.observations.depth
        # by initializing G1ParkourSafeEnvCfg with a dummy depth term, then removing it cleanly.
        self.observations.depth = ObservationsCfg.DepthCfg()
        super().__post_init__()
        self.observations.depth = None

        # 1. Wider stair curriculum for Stage-2 from-scratch training
        self.scene.terrain.terrain_generator = STAGE2_TERRAINS_CFG

        # 2. Privileged forward corridor scanner for automatic stair geometry ground truth
        self.scene.stair_gt_scanner = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/pelvis",
            offset=RayCasterCfg.OffsetCfg(pos=(0.75, 0.0, 5.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=[1.50, 0.60]),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            global_world_only=True,
            update_period=0.02,
        )

        # 3. Metric noisy depth pipeline (keep full 64x36 FOV in meters for accurate 3D back-projection)
        self.scene.camera.noise_pipeline = {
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
        }
        self.scene.camera.data_histories = {"distance_to_image_plane_noised": BEV_DEPTH_RING_CAPACITY}

        # 4. From-scratch curriculum ramp (gentle initial safety weights that scale up once walking forms)
        self.rewards.rewards.volume_points_penetration_feet.weight = -2.0
        self.rewards.rewards.volume_points_penetration_knee.weight = -2.0
        self.rewards.rewards.feet_stumble.weight = -1.5
        self.curriculum.volume_points_penetration_weight_feet.params["init_weight"] = -2.0
        self.curriculum.volume_points_penetration_weight_feet.params["final_weight"] = -35.0
        self.curriculum.volume_points_penetration_weight_knee.params["init_weight"] = -2.0
        self.curriculum.volume_points_penetration_weight_knee.params["final_weight"] = -35.0
        self.curriculum.feet_stumble_weight.params["init_weight"] = -1.5
        self.curriculum.feet_stumble_weight.params["final_weight"] = -10.0
        self.curriculum.undesired_contacts_weight.params["init_weight"] = -1.5
        self.curriculum.undesired_contacts_weight.params["final_weight"] = -10.0


@configclass
class G1ParkourExplicitBEVEnvCfg_PLAY(G1ParkourExplicitBEVEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.cbf_filter.enabled = False
        self.cbf_filter.apply_action_filter = False
        self.observations.bev.local_bev.params["odom_noise_std_xy"] = 0.0
        self.observations.bev.local_bev.params["odom_noise_std_yaw"] = 0.0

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
