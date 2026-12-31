import gymnasium as gym

from . import agents

gym.register(
    id="RPO-Parkour",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rpo_parkour_env_cfg:RPOParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rpo_parkour_agent_cfg:RPOParkourAmpRunnerCfg",
    },
)

gym.register(
    id="RPO-Parkour-Play",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rpo_parkour_env_cfg:RPOParkourEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rpo_parkour_agent_cfg:RPOParkourAmpRunnerCfg",
    },
)

gym.register(
    id="RP1_24DoF-Parkour",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rp1_parkour_env_cfg:RP1ParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rp1_parkour_agent_cfg:RP1ParkourAmpRunnerCfg",
    },
)

gym.register(
    id="RP1_24DoF-Parkour-Play",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rp1_parkour_env_cfg:RP1ParkourEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rp1_parkour_agent_cfg:RP1ParkourAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_env_cfg:G1ParkourEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour-Play",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_env_cfg:G1ParkourEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour-SafeStair",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_safe_env_cfg:G1ParkourSafeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourSafeAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour-SafeStair-Play",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_safe_env_cfg:G1ParkourSafeEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourSafeAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour-ExplicitBEV",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_explicit_bev_env_cfg:G1ParkourExplicitBEVEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourExplicitBEVAmpRunnerCfg",
    },
)

gym.register(
    id="G1_29DoF-Parkour-ExplicitBEV-Play",
    entry_point="robolab.tasks.manager_based.parkour.parkour_env:ParkourEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.g1_parkour_explicit_bev_env_cfg:G1ParkourExplicitBEVEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.g1_parkour_agent_cfg:G1ParkourExplicitBEVAmpRunnerCfg",
    },
)
