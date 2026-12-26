# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-2 Explicit Stair Geometry + Spatially Rolling 2.5D BEV Parkour configuration for Unitree G1 + Gemini 335.

Builds directly on top of Stage-1 ``G1ParkourSafeEnvCfg``, with:
  1. Spatially rolling gravity-aligned 2.5D local elevation map (3 caches: bev_z_mem, bev_conf, prev_odom),
     stationary freeze gate (ds < 2 mm), nearest-neighbor warp, distance-based blind-spot decay
     (exp(-ds / 1.5)), 3x3 median denoising, and 1.8 cm flatness + 3x3 morphological erosion.
  2. Automatic privileged 6-D stair geometry ground truth (arXiv:2605.09944 + phase & confidence).
  3. Proper from-scratch safety curriculum: starts at baseline-matched gentle penalties so standing & walking
     take off cleanly by ~1500-2500 iters, then ramps all Stage-1 SafeStair protections and activates the
     6-DoF swing-leg CBF filter per-env once ``terrain_levels >= 1``.
"""

from __future__ import annotations

import copy

from isaaclab.managers import CurriculumTermCfg as CurrTerm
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
    SafeStairCbfCfg,
)
from robolab.tasks.manager_based.parkour.parkour_env_cfg import CurriculumCfg, ObservationsCfg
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

# Only need a small ring buffer (max_delay=3 -> capacity 6) since rolling map maintains spatial history
BEV_DEPTH_RING_CAPACITY = 6


@configclass
class Stage2SafeStairCbfCfg(SafeStairCbfCfg):
    """Only engage swing-leg CBF action filter once an env promotes onto stairs (terrain_levels >= 1)."""

    min_terrain_level: int = 1


@configclass
class G1ExplicitBEVCurriculumCfg(CurriculumCfg):
    """Extends base curriculum to smoothly ramp Stage-1 SafeStair rewards once walking stabilizes."""

    feet_at_plane_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "feet_at_plane",
            "init_weight": -0.08,
            "final_weight": -0.45,
            "lin_vel_threshold": (0.55, 0.75),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.08,
        },
    )
    feet_tread_safe_margin_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "feet_tread_safe_margin",
            "init_weight": -0.05,
            "final_weight": -1.5,
            "lin_vel_threshold": (0.55, 0.75),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.08,
        },
    )
    swing_toe_riser_cbf_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "swing_toe_riser_cbf",
            "init_weight": 0.0,
            "final_weight": 1.5,
            "lin_vel_threshold": (0.55, 0.75),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.08,
        },
    )


@configclass
class G1ExplicitBEVObservationsCfg(ObservationsCfg):
    """Replaces raw 18x32 depth stack with 6-channel spatially rolling BEV and privileged stair_gt."""

    depth = None

    @configclass
    class BEVCfg(ObsGroup):
        """Robot-centric gravity-aligned spatially rolling 2.5D BEV (6 x 50 x 25 float32)."""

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
                "freeze_ds_thresh": 0.002,       # 2 mm stationary freeze gate
                "yaw_ds_weight": 0.3,            # ds = |dp| + 0.3 * |dyaw|
                "conf_decay_dist": 1.5,          # exp(-ds / 1.5) -> ~0.61 after 0.75 m
                "fuse_diff_thresh": 0.03,        # < 3 cm: 0.7*new+0.3*old; >= 3 cm: overwrite
                "fuse_alpha_new": 0.7,
                "odom_trans_drift_ratio": 0.015, # 1.5% proportional leg-odometry drift
                "odom_yaw_noise_deg": 0.2,       # +/-0.2 deg IMU yaw noise
                "flat_grad_thresh": 0.018,       # |dz| <= 1.8 cm flatness mask
                "flat_conf_thresh": 0.15,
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
    curriculum: G1ExplicitBEVCurriculumCfg = G1ExplicitBEVCurriculumCfg()
    cbf_filter: Stage2SafeStairCbfCfg = Stage2SafeStairCbfCfg()

    def __post_init__(self):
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

        # 4. Baseline-matched gentle initial safety weights -> curriculum ramps to full SafeStair strictness!
        self.rewards.rewards.feet_at_plane.weight = -0.08
        self.rewards.rewards.feet_tread_safe_margin.weight = -0.05
        self.rewards.rewards.swing_toe_riser_cbf.weight = 0.0
        self.rewards.rewards.volume_points_penetration_feet.weight = -1.0
        self.rewards.rewards.volume_points_penetration_knee.weight = -1.0
        self.rewards.rewards.feet_stumble.weight = -1.0
        self.rewards.rewards.feet_stumble.params.update(
            {
                "force_ratio": 2.2,
                "continuous_xy_threshold": 25.0,
                "continuous_xy_scale": 120.0,
            }
        )
        self.rewards.rewards.undesired_contacts.weight = -1.0

        self.curriculum.volume_points_penetration_weight_feet.params["init_weight"] = -1.0
        self.curriculum.volume_points_penetration_weight_feet.params["final_weight"] = -35.0
        self.curriculum.volume_points_penetration_weight_knee.params["init_weight"] = -1.0
        self.curriculum.volume_points_penetration_weight_knee.params["final_weight"] = -35.0
        self.curriculum.feet_stumble_weight.params["init_weight"] = -1.0
        self.curriculum.feet_stumble_weight.params["final_weight"] = -10.0
        self.curriculum.undesired_contacts_weight.params["init_weight"] = -1.0
        self.curriculum.undesired_contacts_weight.params["final_weight"] = -10.0


@configclass
class G1ParkourExplicitBEVEnvCfg_PLAY(G1ParkourExplicitBEVEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.cbf_filter.enabled = False
        self.cbf_filter.apply_action_filter = False
        self.observations.bev.local_bev.params["odom_trans_drift_ratio"] = 0.0
        self.observations.bev.local_bev.params["odom_yaw_noise_deg"] = 0.0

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
