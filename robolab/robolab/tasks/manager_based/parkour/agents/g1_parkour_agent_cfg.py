# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlSymmetryCfg

from robolab.tasks.manager_based.parkour.agents.rp1_parkour_agent_cfg import (
    RP1ParkourAmpRunnerCfg,
    RslRlAmpCfg,
    RslRlEncoderMoEModelCfg,
    RslRlPpoAmpAlgorithmCfg,
)
from robolab.tasks.manager_based.parkour.mdp.symmetry import g1


@configclass
class RslRlExplicitBEVEncoderMoEModelCfg(RslRlEncoderMoEModelCfg):
    class_name: str = "rsl_rl.models.encoder_model:ExplicitBEVEncoderMoEModel"
    encoder_obs_groups: list[str] = ["bev"]
    encoder_cfg: dict = {
        "channels": [32, 64, 128],
        "kernel_sizes": [3, 3, 3],
        "strides": [2, 2, 2],
        "paddings": [1, 1, 1],
        "hidden_sizes": [256],
        "explicit_channels": [16, 32, 64],
        "explicit_hidden_dim": 128,
        "num_classes": 3,
        "num_reg_params": 4,
        "residual_dim": 248,  # 8 explicit + 248 PPO spatial = 256 (1:1 match with Baseline CNN latent!)
        "nonlinearity": "elu",
        "norm_type": "group",
        "num_groups": 8,
        "detach_explicit": True,
    }


@configclass
class RslRlTerrainAuxCfg:
    """Decoupled post-PPO explicit stair geometry supervised loss (updates explicit_branch only)."""

    enabled: bool = True
    bev_obs_group: str = "bev"
    gt_obs_group: str = "terrain_gt"
    alpha: float = 1.0
    lambda_cls: float = 0.6
    lambda_h: float = 1.0
    lambda_d: float = 1.0
    lambda_riser: float = 1.0
    lambda_yaw: float = 0.5
    lambda_conf: float = 0.5
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-5
    max_grad_norm: float = 1.0
    num_epochs: int = 1


@configclass
class RslRlPpoAmpExplicitTerrainAlgorithmCfg(RslRlPpoAmpAlgorithmCfg):
    terrain_aux_cfg: RslRlTerrainAuxCfg = RslRlTerrainAuxCfg()


@configclass
class G1ParkourAmpRunnerCfg(RP1ParkourAmpRunnerCfg):
    experiment_name = "g1_29dof_parkour_gemini335"
    wandb_project = "g1_29dof_parkour_gemini335"
    # 与 g1_parkour_env_cfg.py 中 DEPTH_HISTORY_SKIP_FRAMES=10, NUM_OUTPUT_FRAMES=8 严格对齐
    depth_history_offsets = (70, 60, 50, 40, 30, 20, 10, 0)

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=g1.compute_symmetric_states,
        )


@configclass
class G1ParkourSafeAmpRunnerCfg(G1ParkourAmpRunnerCfg):
    experiment_name = "g1_29dof_parkour_gemini335_safestair"
    wandb_project = "g1_29dof_parkour_gemini335_safestair"

    def __post_init__(self):
        super().__post_init__()
        # Soften AMP discriminator & boost style scale so clean upright human gait guides flat + stair walking
        self.algorithm.amp_cfg.disc_learning_rate = 2.5e-5
        self.algorithm.amp_cfg.grad_penalty_scale = 10.0
        self.algorithm.amp_cfg.amp_discriminator.style_reward_scale = 3.2


@configclass
class G1ParkourExplicitBEVAmpRunnerCfg(G1ParkourAmpRunnerCfg):
    experiment_name = "g1_29dof_parkour_gemini335_explicit_bev"
    wandb_project = "g1_29dof_parkour_gemini335_explicit_bev"
    compact_depth_history = False
    depth_history_offsets = ()
    max_iterations = 15000
    obs_groups = {
        "actor": ["policy", "bev"],
        "critic": ["critic"],
        "discriminator": ["disc"],
        "discriminator_demonstration": ["disc_demo"],
        "terrain_gt": ["terrain_gt"],
    }
    actor = RslRlExplicitBEVEncoderMoEModelCfg(
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
    )
    algorithm = RslRlPpoAmpExplicitTerrainAlgorithmCfg(
        class_name="rsl_rl.algorithms.ppo_amp:PPOAMP",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=g1.compute_symmetric_states_bev,
        ),
        amp_cfg=RslRlAmpCfg(
            disc_obs_buffer_size=100,
            grad_penalty_scale=10.0,
            disc_trunk_weight_decay=1.0e-4,
            disc_linear_weight_decay=1.0e-2,
            disc_learning_rate=2.5e-5,
            disc_max_grad_norm=1.0,
            amp_discriminator=RslRlAmpCfg.AMPDiscriminatorCfg(
                hidden_dims=[512, 256],
                activation="ReLU",
                style_reward_scale=3.2,
                task_style_lerp=0.3,
            ),
            loss_type="LSGAN",
        ),
        terrain_aux_cfg=RslRlTerrainAuxCfg(),
    )

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=g1.compute_symmetric_states_bev,
        )
