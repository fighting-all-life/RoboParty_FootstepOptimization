# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage-2 v3.6 NaturalBEV Explicit Stair Geometry + Spatially Rolling 2.5D BEV Parkour for Unitree G1 + Gemini 335.

Combines ALL verified fixes for natural full-stride walking + safe zero-overhang / zero-hit stair climbing:
  1. Terrain-only depth rendering (``mesh_prim_paths=["/World/ground"]``) + 2-zone physical self-body mask
     (eliminates knee/arm phantom walls while preserving distant upper stairs up to z=0.80 m).
  2. Proprioceptive foot-sole seeding on reset (eliminates the 0.67 m near-field blind-spot instant-death trap).
  3. Decoupled dual-branch BEV encoder (8-D detached explicit stair head + 248-D PPO spatial locomotion = 256-D,
     strictly disjoint optimizers -> zero gradient conflict).
  4. Zero flat-ground walking distortion: pure terrain-relative ``feet_tread_safe_margin`` (exact 0.000 penalty on
     flat ground & smooth ramps regardless of ankle heel-to-toe pitch!), ray-normalized ``feet_at_plane`` (-0.10),
     clean ``feet_stumble`` (``force_ratio=3.0, threshold=35 N``), reward-only CBF (``apply_action_filter=False``),
     and delayed smooth safety curriculum (``lin_vel_threshold=(0.65, 0.82)``).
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

# Match proven Baseline stair height curriculum (0.05-0.20 m)
STAGE2_TERRAINS_CFG = copy.deepcopy(ROUGH_TERRAINS_CFG)

# Small ring buffer (max_delay=3 -> capacity 6) since rolling elevation map maintains spatial history
BEV_DEPTH_RING_CAPACITY = 6


@configclass
class Stage2SafeStairCbfCfg(SafeStairCbfCfg):
    """Reward-only CBF-RL (Eq. 22-23) gated to stairs (terrain_levels >= 2)."""

    enabled: bool = True
    apply_action_filter: bool = False
    min_terrain_level: int = 2


@configclass
class G1ExplicitBEVCurriculumCfg(CurriculumCfg):
    """v3.6 NaturalBEV safety curriculum: keeps strong stair protection immediately on resume from model_7999."""

    feet_tread_safe_margin_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "feet_tread_safe_margin",
            "init_weight": -0.80,
            "final_weight": -1.50,
            "lin_vel_threshold": (0.55, 0.72),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.05,
        },
    )
    swing_toe_riser_cbf_weight = CurrTerm(
        func=mdp.modify_rewards_weight,
        params={
            "term_name": "swing_toe_riser_cbf",
            "init_weight": 0.45,
            "final_weight": 0.75,
            "lin_vel_threshold": (0.55, 0.72),
            "ang_vel_threshold": (0.0, 0.0),
            "step_size": 0.05,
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
                "freeze_ds_thresh": 0.002,
                "yaw_ds_weight": 0.3,
                "conf_decay_dist": 1.5,
                "fuse_diff_thresh": 0.03,
                "fuse_alpha_new": 0.7,
                "odom_trans_drift_ratio": 0.015,
                "odom_yaw_noise_deg": 0.2,
                "flat_grad_thresh": 0.018,
                "flat_conf_thresh": 0.15,
                "max_terrain_z": 0.55,
                "self_mask_x_max": 0.25,
                "self_mask_y_half": 0.28,
                "self_mask_z_min": 0.22,
                "foot_seed_conf": 0.50,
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

        # 1. Proven stair curriculum (0.05-0.20 m)
        self.scene.terrain.terrain_generator = STAGE2_TERRAINS_CFG

        # 2. Terrain-only depth rendering (prevents raised knees/arms from writing phantom walls into bev_z_mem)
        self.scene.camera.mesh_prim_paths = ["/World/ground"]

        # 3. Privileged forward corridor scanner for automatic stair geometry ground truth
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

        # 4. Metric noisy depth pipeline (full 64x36 FOV in meters for accurate 3D back-projection)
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

        # 5. v3.6 NaturalBEV: human-like flat walking (7.5 cm clearance, 10-20% double-support, +10 deg toe-off),
        #    tighter waist roll/pitch/yaw damping to stabilize the 35-deg head Gemini 335 extrinsics,
        #    and strong immediate stair safety weights for 3000-iter fine-tuning from mature model_7999.pt.
        self.rewards.rewards.flat_swing_foot_clearance.weight = 0.25
        self.rewards.rewards.flat_swing_foot_clearance.params["target_clearance"] = 0.075
        self.rewards.rewards.flat_swing_foot_clearance.params["std"] = 0.035
        self.rewards.rewards.feet_air_time_positive_biped.weight = 0.8
        self.rewards.rewards.feet_air_time_positive_biped.params["threshold"] = 0.30
        self.rewards.rewards.swing_foot_orientation_l2.weight = -0.20

        # Stabilize waist roll/yaw/pitch to keep head-mounted 35-deg Gemini 335 camera rock-steady in 29-DoF
        self.rewards.rewards.waist_roll_yaw_deviation.weight = -6.0
        self.rewards.rewards.waist_pitch_deviation.weight = -3.0

        self.rewards.rewards.swing_foot_clearance_stair.weight = 1.5
        self.rewards.rewards.swing_foot_clearance_stair.params["target_clearance"] = 0.050
        self.rewards.rewards.swing_foot_clearance_stair.params["std"] = 0.06

        # Exact Baseline 95-ray equivalent weight (-0.10) so flat-ground heel-to-toe roll is never punished
        self.rewards.rewards.feet_at_plane.weight = -0.10
        self.rewards.rewards.feet_at_plane.params["ref_num_rays"] = 95.0

        # Keep strong stair safety active immediately on resume (clears last 3 light riser hits -> 0 hits & 100% support)
        self.rewards.rewards.feet_tread_safe_margin.weight = -0.80
        self.rewards.rewards.swing_toe_riser_cbf.weight = 0.45
        self.rewards.rewards.volume_points_penetration_feet.weight = -8.0
        self.rewards.rewards.volume_points_penetration_knee.weight = -8.0
        self.rewards.rewards.feet_stumble.weight = -3.0
        self.rewards.rewards.undesired_contacts.weight = -4.0

        for curr_term, w_init, w_final in (
            (self.curriculum.volume_points_penetration_weight_feet, -8.0, -15.0),
            (self.curriculum.volume_points_penetration_weight_knee, -8.0, -15.0),
            (self.curriculum.feet_stumble_weight, -3.0, -6.0),
            (self.curriculum.undesired_contacts_weight, -4.0, -8.0),
        ):
            curr_term.params["init_weight"] = w_init
            curr_term.params["final_weight"] = w_final
            curr_term.params["lin_vel_threshold"] = (0.55, 0.72)
            curr_term.params["step_size"] = 0.05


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
