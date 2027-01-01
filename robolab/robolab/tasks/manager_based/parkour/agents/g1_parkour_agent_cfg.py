# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from robolab.tasks.manager_based.parkour.agents.rp1_parkour_agent_cfg import RP1ParkourAmpRunnerCfg
from robolab.tasks.manager_based.parkour.mdp.symmetry import g1


@configclass
class G1ParkourAmpRunnerCfg(RP1ParkourAmpRunnerCfg):
    experiment_name = "g1_29dof_parkour_gemini335"
    wandb_project = "g1_29dof_parkour_gemini335"
    # Aligned with g1_parkour_env_cfg.py DEPTH_HISTORY_SKIP_FRAMES=10, NUM_OUTPUT_FRAMES=8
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
        # Soften AMP discriminator & boost style scale (3.2 in v2.4) so natural human gait leads flat + stair walking
        self.algorithm.amp_cfg.disc_learning_rate = 2.5e-5
        self.algorithm.amp_cfg.grad_penalty_scale = 10.0
        self.algorithm.amp_cfg.amp_discriminator.style_reward_scale = 3.2
